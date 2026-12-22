//! Edits that cannot open or close a hole, split a piece, or join two.
//!
//! A voxel may change only if that alters no connection around it. "Around it" is strict: the test
//! must hold both when solid voxels touch by corners and when background voxels do, so not even a
//! hole that meets at a corner can appear or vanish.

use std::sync::LazyLock;

use crate::store::manifest::RoiVolume;

const CENTER: usize = 13;

struct Neighborhood {
    /// Neighbors of each of the 27 positions by faces, and by faces, edges, and corners.
    faces: [u32; 27],
    all: [u32; 27],
    /// Positions sharing a face, and sharing a face or edge, with the center.
    face6: u32,
    edge18: u32,
}

static HOOD: LazyLock<Neighborhood> = LazyLock::new(|| {
    let pos = |i: usize| [(i % 3) as i32, (i / 3 % 3) as i32, (i / 9) as i32];
    let steps =
        |i: usize, j: usize| -> [i32; 3] { std::array::from_fn(|a| (pos(i)[a] - pos(j)[a]).abs()) };
    let mask = |i: usize, ok: &dyn Fn([i32; 3]) -> bool| -> u32 {
        (0..27)
            .filter(|&j| j != i && j != CENTER && ok(steps(i, j)))
            .map(|j| 1 << j)
            .sum()
    };
    let by_face = |d: [i32; 3]| d.iter().sum::<i32>() == 1;
    let by_edge = |d: [i32; 3]| d.iter().all(|&v| v <= 1) && d.iter().sum::<i32>() <= 2;
    let by_corner = |d: [i32; 3]| d.iter().all(|&v| v <= 1);
    Neighborhood {
        faces: std::array::from_fn(|i| mask(i, &by_face)),
        all: std::array::from_fn(|i| mask(i, &by_corner)),
        face6: mask(CENTER, &by_face),
        edge18: mask(CENTER, &by_edge),
    }
});

fn flood(start: u32, within: u32, adjacent: &[u32; 27]) -> u32 {
    let (mut seen, mut front) = (start, start);
    while front != 0 {
        let i = front.trailing_zeros() as usize;
        front &= front - 1;
        let new = adjacent[i] & within & !seen;
        seen |= new;
        front |= new;
    }
    seen
}

/// `true` if flipping the center changes no connection, given which of its 26 neighbors are set.
fn is_simple(set: u32) -> bool {
    let hood = &*HOOD;
    let set = set & !(1 << CENTER);
    let unset = !set & ((1 << 27) - 1) & !(1 << CENTER);
    let one = |wide: u32, tight: u32| {
        let near = tight & hood.face6;
        let tight = tight & hood.edge18;
        wide != 0
            && near != 0
            && flood(wide.isolate_lowest_one(), wide, &hood.all) == wide
            && flood(near.isolate_lowest_one(), tight, &hood.faces) & near == near
    };
    one(set, unset) && one(unset, set)
}

/// Undo every change from `old` to `new` that would alter how labels or background connect.
/// `around` is the unedited volume over `old`'s box and one voxel beyond it, except at the volume's
/// edge, where background is assumed. Returns the box-local indices that were undone.
pub fn keep_topology(around: &RoiVolume, old: &RoiVolume, new: &mut RoiVolume) -> Vec<usize> {
    let inner = old.size();
    let size = inner.map(|s| s + 2);
    let stride = [1, size[0], size[0] * size[1]];
    let mut now = vec![0u16; size.iter().product()];
    let src = around.size();
    // On sides at the volume's edge, `around` has no layer beyond `old`.
    let lead: [usize; 3] =
        std::array::from_fn(|a| usize::from(around.bbox.min[a] == old.bbox.min[a]));
    for z in 0..src[2] {
        for y in 0..src[1] {
            let from = around.idx(0, y, z);
            let to = lead[0] + stride[1] * (y + lead[1]) + stride[2] * (z + lead[2]);
            now[to..to + src[0]].copy_from_slice(&around.data[from..from + src[0]]);
        }
    }
    let outer = |i: usize| {
        let p = [
            i % inner[0],
            i / inner[0] % inner[1],
            i / (inner[0] * inner[1]),
        ];
        (p[0] + 1) + stride[1] * (p[1] + 1) + stride[2] * (p[2] + 1)
    };
    let around27: [isize; 27] = std::array::from_fn(|i| {
        (i % 3) as isize - 1
            + ((i / 3 % 3) as isize - 1) * stride[1] as isize
            + ((i / 9) as isize - 1) * stride[2] as isize
    });
    let harmless = |now: &[u16], at: usize, to: u16| {
        let from = now[at];
        let near: [u16; 27] = around27.map(|d| now[at.wrapping_add_signed(d)]);
        let simple = |is: &dyn Fn(u16) -> bool| {
            is_simple((0..27).filter(|&i| is(near[i])).map(|i| 1 << i).sum())
        };
        (from == 0 || simple(&|v| v == from))
            && (to == 0 || simple(&|v| v == to))
            && ((from == 0) == (to == 0) || simple(&|v| v != 0))
    };

    // Grow the change inward layer by layer, so that what must stay ends up in the middle.
    let mut pending: Vec<usize> = (0..old.data.len())
        .filter(|&i| old.data[i] != new.data[i])
        .collect();
    loop {
        let layer: Vec<bool> = pending
            .iter()
            .map(|&i| {
                let at = outer(i);
                stride
                    .iter()
                    .any(|&s| now[at - s] == new.data[i] || now[at + s] == new.data[i])
            })
            .collect();
        let before = pending.len();
        let mut turn = layer.into_iter();
        pending.retain(|&i| {
            let at = outer(i);
            if turn.next() == Some(true) && harmless(&now, at, new.data[i]) {
                now[at] = new.data[i];
                return false;
            }
            true
        });
        if pending.len() == before {
            break;
        }
    }
    for &i in &pending {
        new.data[i] = old.data[i];
    }
    pending
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::VoxelBox;
    use crate::math::topology::connected_components_3d;

    #[test]
    fn simple_matches_hand_picked_neighborhoods() {
        let at = |x: usize, y: usize, z: usize| 1u32 << (x + 3 * (y + 3 * z));
        let layer = |z: usize| (0..9).map(|i| 1 << (i + 9 * z)).sum::<u32>();
        assert!(is_simple(layer(0)), "a bump on a flat surface");
        assert!(is_simple(layer(0) | layer(1)), "a dent in a flat surface");
        assert!(!is_simple(0), "a new island");
        assert!(!is_simple((1 << 27) - 1), "a new cavity");
        assert!(!is_simple(layer(1)), "a hole in a one-voxel plate");
        assert!(
            !is_simple(layer(0) | layer(2)),
            "a bridge between two plates"
        );
        assert!(!is_simple(at(0, 1, 1) | at(2, 1, 1)), "a link in a wire");
        assert!(!is_simple(at(0, 0, 0)), "contact by a corner only");
        assert!(is_simple(at(0, 1, 1)), "the end of a wire");
    }

    /// Pieces, enclosed spaces, and Euler number (which counts holes) of a solid, for solid voxels
    /// touching by corners (`true`) or by faces only.
    fn shape(solid: &[bool], n: usize, corners: bool) -> (usize, usize, i64) {
        let background: Vec<bool> = solid.iter().map(|s| !s).collect();
        let pieces = connected_components_3d(solid, [n; 3], corners).1.len();
        let spaces = connected_components_3d(&background, [n; 3], !corners)
            .1
            .len();
        // Closed voxels: a grid cell of any dimension belongs to the solid if any voxel around it
        // does (corners) or if all of them do (faces).
        let has = |p: [usize; 3]| solid[p[0] + n * (p[1] + n * p[2])];
        let mut euler = 0i64;
        for c in 0..(2 * n - 1).pow(3) {
            let m = 2 * n - 1;
            let q = [c % m, c / m % m, c / (m * m)];
            let odd = q.iter().filter(|&&v| v % 2 == 1).count();
            let mut around = (0..8usize)
                .filter(|k| (0..3).all(|a| k >> a & 1 == 0 || q[a] % 2 == 1))
                .map(|k| has(std::array::from_fn(|a| q[a] / 2 + (k >> a & 1))));
            let inside = if corners {
                around.any(|v| v)
            } else {
                around.all(|v| v)
            };
            if inside {
                // Even coordinates are voxel centers, odd ones the faces between them.
                let sign = if corners { 3 - odd } else { odd };
                euler += if sign % 2 == 0 { 1 } else { -1 };
            }
        }
        (pieces, spaces, euler)
    }

    #[test]
    fn random_edits_never_change_the_shape() {
        const N: usize = 14;
        let mut seed = 7u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % 1000
        };
        let bbox = VoxelBox {
            min: [0; 3],
            max: [N as u32 - 1; 3],
        };
        for round in 0..60u64 {
            // Smoothed noise gives lumpy solids; an empty rim keeps the Euler count simple.
            let mut noise = || -> Vec<bool> {
                let raw: Vec<u64> = (0..N * N * N).map(|_| random()).collect();
                (0..N * N * N)
                    .map(|i| {
                        let p = [i % N, i / N % N, i / (N * N)];
                        if p.iter().any(|v| !(2..=N - 3).contains(v)) {
                            return false;
                        }
                        let sum = raw[i] * 2
                            + [1, N, N * N]
                                .iter()
                                .map(|s| raw[i - s] + raw[i + s])
                                .sum::<u64>();
                        sum > 3600 + 20 * round
                    })
                    .collect()
            };
            let (before, wish) = (noise(), noise());
            let roi = |m: &[bool]| RoiVolume {
                bbox,
                data: m.iter().map(|&v| u16::from(v)).collect(),
            };
            let old = roi(&before);
            let mut new = roi(&wish);
            let held = keep_topology(&old, &old, &mut new);
            let after: Vec<bool> = new.data.iter().map(|&v| v != 0).collect();
            assert!(
                before != after && !held.is_empty(),
                "the edit must do something"
            );
            for corners in [false, true] {
                assert_eq!(
                    shape(&before, N, corners),
                    shape(&after, N, corners),
                    "round {round}"
                );
            }
        }
    }
}
