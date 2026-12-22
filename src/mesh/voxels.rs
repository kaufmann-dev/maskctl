//! Voxel mask of one mesh, made safe to wrap in a closed surface.
//!
//! Where solid voxels meet only along an edge or at a corner, a surface would touch itself. The
//! fewest voxels are flipped so that this happens nowhere.

use std::collections::HashSet;
use std::sync::LazyLock;

use rayon::prelude::*;

/// Empty layers around the solid voxels.
pub const PAD: usize = 4;
/// Largest air pocket, in voxels, that is filled when closing something has cut it off.
const POCKET: usize = 64;

pub struct Grid {
    pub dims: [usize; 3],
    pub solid: Vec<bool>,
    /// Voxels of other labels and their face neighbours: these may not become solid.
    pub blocked: Vec<bool>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flips {
    pub added: usize,
    pub removed: usize,
}

/// Bit `i` stands for the voxel at `(i & 1, i >> 1 & 1, i >> 2 & 1)` of a 2x2x2 cell. True where the
/// solid or the open voxels of the cell do not all connect through faces.
static PINCHED: LazyLock<[bool; 256]> = LazyLock::new(|| {
    let connected = |set: u8| {
        let mut seen = set.isolate_lowest_one();
        for _ in 0..8 {
            for i in 0..8 {
                if seen >> i & 1 == 1 {
                    seen |= (1 << (i ^ 1) | 1 << (i ^ 2) | 1 << (i ^ 4)) & set;
                }
            }
        }
        seen == set
    };
    std::array::from_fn(|c| !connected(c as u8) || !connected(!(c as u8)))
});

impl Grid {
    pub fn stride(&self) -> [usize; 3] {
        [1, self.dims[0], self.dims[0] * self.dims[1]]
    }

    /// Solid pattern of the cell whose lowest voxel is `i`.
    pub fn cell(&self, i: usize) -> u8 {
        let [_, sy, sz] = self.stride();
        (0..8).fold(0, |code, k| {
            let at = i + (k & 1) + sy * (k >> 1 & 1) + sz * (k >> 2 & 1);
            code | u8::from(self.solid[at]) << k
        })
    }

    fn pinched(&self, i: usize) -> bool {
        PINCHED[self.cell(i) as usize]
    }

    /// The lowest voxels of the eight cells that contain voxel `i`.
    fn cells_at(&self, i: usize) -> [usize; 8] {
        let [_, sy, sz] = self.stride();
        std::array::from_fn(|k| i - (k & 1) - sy * (k >> 1 & 1) - sz * (k >> 2 & 1))
    }

    fn faces_of(&self, i: usize) -> [usize; 6] {
        let [_, sy, sz] = self.stride();
        [i - 1, i + 1, i - sy, i + sy, i - sz, i + sz]
    }

    /// Every voxel at least `margin` layers away from the border of the grid.
    fn inner(&self, margin: usize) -> impl ParallelIterator<Item = usize> + '_ {
        let [nx, ny, nz] = self.dims;
        (margin..nz - margin)
            .into_par_iter()
            .flat_map_iter(move |z| {
                (margin..ny - margin)
                    .flat_map(move |y| (margin..nx - margin).map(move |x| x + nx * (y + ny * z)))
            })
    }

    /// Flip the fewest voxels so that the surface touches itself nowhere.
    pub fn remove_pinches(&mut self) -> Flips {
        let mut flips = Flips::default();
        let mut spots: Vec<usize> = self.inner(1).filter(|&i| self.pinched(i)).collect();
        let [_, sy, sz] = self.stride();
        let mut round = 0;
        while !spots.is_empty() {
            round += 1;
            let mut touched = Vec::new();
            for &spot in &spots {
                if !self.pinched(spot) {
                    continue;
                }
                let corners: [usize; 8] =
                    std::array::from_fn(|k| spot + (k & 1) + sy * (k >> 1 & 1) + sz * (k >> 2 & 1));
                let flip: Vec<usize> = if round > 20 {
                    // Only removing from here on, so this always ends.
                    corners.into_iter().filter(|&i| self.solid[i]).collect()
                } else if let Some(i) = self.best_flip(&corners) {
                    vec![i]
                } else {
                    // A crack that crosses itself: close it here.
                    let open = |&i: &usize| !self.solid[i] && !self.blocked[i];
                    corners.into_iter().filter(open).collect()
                };
                for &i in &flip {
                    self.solid[i] ^= true;
                    if self.solid[i] {
                        flips.added += 1;
                    } else {
                        flips.removed += 1;
                    }
                    touched.extend(self.cells_at(i));
                }
                touched.push(spot);
            }
            touched.sort_unstable();
            touched.dedup();
            touched.retain(|&i| self.pinched(i));
            spots = touched;
        }
        flips
    }

    /// The voxel whose flip leaves the fewest pinches, and then blends in best with its surroundings.
    fn best_flip(&mut self, corners: &[usize; 8]) -> Option<usize> {
        let [_, sy, sz] = self.stride();
        let mut best = None;
        for &i in corners {
            if self.blocked[i] && !self.solid[i] {
                continue;
            }
            let cells = self.cells_at(i);
            let count = |g: &Self| cells.iter().filter(|&&c| g.pinched(c)).count() as i32;
            let before = count(self);
            self.solid[i] ^= true;
            let change = count(self) - before;
            let low = i - 1 - sy - sz;
            let alike = (0..27)
                .filter(|n| {
                    self.solid[low + n % 3 + sy * (n / 3 % 3) + sz * (n / 9)] == self.solid[i]
                })
                .count() as i32;
            self.solid[i] ^= true;
            if change <= 0 && best.is_none_or(|(b, _)| (change, -alike) < b) {
                best = Some(((change, -alike), i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// Fill pinholes and slits up to about one by two voxels that run right through, and nothing
    /// else: dents, grooves, and larger gaps stay as they are. Returns the number of filled voxels.
    pub fn close_slits(&mut self) -> usize {
        const REACH: usize = 3;
        const SIGMA: f32 = 0.7;
        let [_, sy, sz] = self.stride();
        let weights: [f32; 2 * REACH + 1] = {
            let w: [f32; 2 * REACH + 1] =
                std::array::from_fn(|i| (-0.5 * ((i as f32 - 3.0) / SIGMA).powi(2)).exp());
            w.map(|v| v / w.iter().sum::<f32>())
        };
        let g = &*self;
        let narrow: HashSet<usize> = g
            .inner(REACH)
            .filter(|&i| {
                if g.solid[i] || g.blocked[i] || !g.faces_of(i).iter().any(|&n| g.solid[n]) {
                    return false;
                }
                let low = i - REACH * (1 + sy + sz);
                let mut share = 0.0;
                for (z, wz) in weights.iter().enumerate() {
                    for (y, wy) in weights.iter().enumerate() {
                        let row = low + sy * y + sz * z;
                        for (x, wx) in weights.iter().enumerate() {
                            if g.solid[row + x] {
                                share += wx * wy * wz;
                            }
                        }
                    }
                }
                share > 0.5
            })
            .collect();

        let mut order: Vec<usize> = narrow.iter().copied().collect();
        order.sort_unstable();
        let mut seen = HashSet::new();
        let mut filled = Vec::new();
        for start in order {
            if !seen.insert(start) {
                continue;
            }
            let mut spot = vec![start];
            let mut next = 0;
            while next < spot.len() {
                let low = spot[next] - 1 - sy - sz;
                next += 1;
                for n in 0..27 {
                    let i = low + n % 3 + sy * (n / 3 % 3) + sz * (n / 9);
                    if narrow.contains(&i) && seen.insert(i) {
                        spot.push(i);
                    }
                }
            }
            let before = self.euler(&spot);
            spot.iter().for_each(|&i| self.solid[i] = true);
            if self.euler(&spot) > before {
                filled.extend(spot);
            } else {
                spot.iter().for_each(|&i| self.solid[i] = false);
            }
        }
        let pockets = self.fill_pockets(&filled);
        filled.len() + pockets
    }

    /// Euler number of the solid voxels around `spot`, connected through faces: closing a hole that
    /// runs right through raises it by one.
    fn euler(&self, spot: &[usize]) -> i64 {
        let [nx, ny, _] = self.dims;
        let at = |i: usize| [i % nx, i / nx % ny, i / (nx * ny)];
        let mut lo = [usize::MAX; 3];
        let mut hi = [0; 3];
        for p in spot.iter().map(|&i| at(i)) {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a] - 2);
                hi[a] = hi[a].max(p[a] + 2);
            }
        }
        let stride = self.stride();
        let mut sum = 0;
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    let p = [x, y, z];
                    // Voxel, its pairs, squares, and cube towards higher indices, within the box.
                    for k in 0..8usize {
                        let inside = (0..3).all(|a| k >> a & 1 == 0 || p[a] < hi[a]);
                        let full = inside
                            && (0..8).filter(|c| c & !k == 0).all(|c: usize| {
                                let step: usize = (0..3).map(|a| stride[a] * (c >> a & 1)).sum();
                                self.solid[x + stride[1] * y + stride[2] * z + step]
                            });
                        if full {
                            sum += if k.count_ones() % 2 == 0 { 1 } else { -1 };
                        }
                    }
                }
            }
        }
        sum
    }

    /// Fill the small air pockets that the newly solid voxels `added` have cut off.
    fn fill_pockets(&mut self, added: &[usize]) -> usize {
        let mut filled = 0;
        let starts: Vec<usize> = added.iter().flat_map(|&i| self.faces_of(i)).collect();
        for start in starts {
            if self.solid[start] {
                continue;
            }
            let mut pocket = vec![start];
            let mut seen = HashSet::from([start]);
            let mut next = 0;
            while next < pocket.len() && pocket.len() <= POCKET {
                for n in self.faces_of(pocket[next]) {
                    if !self.solid[n] && seen.insert(n) {
                        pocket.push(n);
                    }
                }
                next += 1;
            }
            if pocket.len() <= POCKET && !pocket.iter().any(|&i| self.blocked[i]) {
                pocket.iter().for_each(|&i| self.solid[i] = true);
                filled += pocket.len();
            }
        }
        filled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_pinch_is_left_even_in_noise_and_blocked_voxels_stay_open() {
        let dims = [24; 3];
        let mut seed = 7u32;
        let mut noise = |i: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let inside = [i % 24, i / 24 % 24, i / 576]
                .iter()
                .all(|v| (4..20).contains(v));
            inside && seed >> 31 == 1
        };
        let solid: Vec<bool> = (0..24usize.pow(3)).map(&mut noise).collect();
        let blocked: Vec<bool> = (0..solid.len()).map(|i| !solid[i] && i % 5 == 0).collect();
        let mut g = Grid {
            dims,
            solid,
            blocked,
        };
        let flips = g.remove_pinches();
        assert!(flips.removed > 0);
        assert_eq!(g.inner(1).filter(|&i| g.pinched(i)).count(), 0);
        assert!(!(0..g.solid.len()).any(|i| g.solid[i] && g.blocked[i]));
    }
}
