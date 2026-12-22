//! Tree of triangle boxes for crossing tests and distances.

use glam::DVec3;
use rayon::prelude::*;

/// Children per node and triangles per leaf.
const FAN: usize = 4;

#[derive(Clone, Copy)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    pub fn around(points: impl IntoIterator<Item = [f32; 3]>) -> Self {
        points.into_iter().fold(Self::EMPTY, |b, p| Self {
            min: std::array::from_fn(|a| b.min[a].min(p[a])),
            max: std::array::from_fn(|a| b.max[a].max(p[a])),
        })
    }

    pub fn grown(self, by: f32) -> Self {
        Self {
            min: self.min.map(|v| v - by),
            max: self.max.map(|v| v + by),
        }
    }

    fn overlaps(&self, o: &Self) -> bool {
        (0..3).all(|a| self.min[a] <= o.max[a] && o.min[a] <= self.max[a])
    }

    fn distance_sq(&self, p: DVec3) -> f64 {
        (0..3)
            .map(|a| {
                let (lo, hi) = (f64::from(self.min[a]), f64::from(self.max[a]));
                (lo - p[a]).max(p[a] - hi).max(0.0).powi(2)
            })
            .sum()
    }
}

/// Triangles in space-filling order; `levels[0]` holds the leaf boxes, the last level one box.
pub struct Bvh<'a> {
    points: &'a [[f32; 3]],
    faces: &'a [[u32; 3]],
    order: Vec<u32>,
    levels: Vec<Vec<Aabb>>,
}

impl<'a> Bvh<'a> {
    pub fn new(points: &'a [[f32; 3]], faces: &'a [[u32; 3]]) -> Self {
        let all = Aabb::around(points.iter().copied());
        let size = (0..3)
            .map(|a| all.max[a] - all.min[a])
            .fold(f32::MIN_POSITIVE, f32::max);
        let mut keyed: Vec<(u64, u32)> = faces
            .par_iter()
            .enumerate()
            .map(|(i, f)| {
                let c: [u64; 3] = std::array::from_fn(|a| {
                    let mid = f.iter().map(|&v| points[v as usize][a]).sum::<f32>() / 3.0;
                    ((mid - all.min[a]) / size * 2_097_151.0) as u64
                });
                (
                    interleave(c[0]) | interleave(c[1]) << 1 | interleave(c[2]) << 2,
                    i as u32,
                )
            })
            .collect();
        keyed.par_sort_unstable();
        let order: Vec<u32> = keyed.into_iter().map(|(_, i)| i).collect();
        let mut levels = vec![
            order
                .par_chunks(FAN)
                .map(|leaf| {
                    let corners = leaf.iter().flat_map(|&f| faces[f as usize]);
                    Aabb::around(corners.map(|v| points[v as usize]))
                })
                .collect::<Vec<_>>(),
        ];
        while levels[levels.len() - 1].len() > 1 {
            let up = levels[levels.len() - 1]
                .chunks(FAN)
                .map(|c| Aabb::around(c.iter().flat_map(|b| [b.min, b.max])))
                .collect();
            levels.push(up);
        }
        Self {
            points,
            faces,
            order,
            levels,
        }
    }

    fn leaf(&self, node: usize) -> &[u32] {
        &self.order[node * FAN..self.order.len().min((node + 1) * FAN)]
    }

    fn children(&self, level: usize, node: usize) -> std::ops::Range<usize> {
        node * FAN..self.levels[level - 1].len().min((node + 1) * FAN)
    }

    /// Visit every triangle whose leaf box overlaps `b`, until `visit` returns true.
    pub fn any_near(&self, b: &Aabb, mut visit: impl FnMut(u32) -> bool) -> bool {
        if self.order.is_empty() {
            return false;
        }
        let mut stack = vec![(self.levels.len() - 1, 0)];
        while let Some((level, node)) = stack.pop() {
            if !self.levels[level][node].overlaps(b) {
                continue;
            }
            if level > 0 {
                stack.extend(self.children(level, node).map(|c| (level - 1, c)));
            } else if self.leaf(node).iter().any(|&f| visit(f)) {
                return true;
            }
        }
        false
    }

    /// Distance from `p` to the surface; anything beyond `limit` is reported as infinite.
    pub fn distance(&self, p: DVec3, limit: f64) -> f64 {
        let mut best = limit * limit;
        let mut found = false;
        let mut stack = vec![(self.levels.len() - 1, 0, 0.0)];
        while let Some((level, node, d)) = stack.pop() {
            if d > best {
                continue;
            }
            if level > 0 {
                let from = stack.len();
                for c in self.children(level, node) {
                    let d = self.levels[level - 1][c].distance_sq(p);
                    if d <= best {
                        stack.push((level - 1, c, d));
                    }
                }
                stack[from..].sort_by(|a, b| b.2.total_cmp(&a.2));
            } else {
                for &f in self.leaf(node) {
                    let d = triangle_distance_sq(p, corners(self.points, self.faces[f as usize]));
                    if d <= best {
                        best = d;
                        found = true;
                    }
                }
            }
        }
        if found { best.sqrt() } else { f64::INFINITY }
    }

    /// Faces that cut through or touch another face they are not joined to, in ascending order.
    pub fn crossing(&self) -> Vec<u32> {
        let mut found: Vec<u32> = (0..self.faces.len() as u32)
            .into_par_iter()
            .filter(|&f| {
                let face = self.faces[f as usize];
                let b = Aabb::around(face.map(|v| self.points[v as usize]));
                self.any_near(&b, |g| {
                    g != f && faces_cross(self.points, face, self.faces[g as usize])
                })
            })
            .collect();
        found.sort_unstable();
        found
    }
}

/// Spread the lowest 21 bits to every third place.
fn interleave(v: u64) -> u64 {
    let mut v = v & 0x1f_ffff;
    for (shift, mask) in [
        (32, 0x001f_0000_0000_ffff),
        (16, 0x001f_0000_ff00_00ff),
        (8, 0x100f_00f0_0f00_f00f),
        (4, 0x10c3_0c30_c30c_30c3),
        (2, 0x1249_2492_4924_9249),
    ] {
        v = (v | v << shift) & mask;
    }
    v
}

pub fn corners(points: &[[f32; 3]], face: [u32; 3]) -> [DVec3; 3] {
    face.map(|v| DVec3::from_array(points[v as usize].map(f64::from)))
}

fn faces_cross(points: &[[f32; 3]], a: [u32; 3], b: [u32; 3]) -> bool {
    let shared = a.iter().filter(|v| b.contains(v)).count();
    if shared == 2 {
        return false; // joined along an edge
    }
    if shared == 3 {
        return true;
    }
    let (ca, cb) = (corners(points, a), corners(points, b));
    // An edge that ends in a shared corner touches the other face there by design.
    let hits = |from: [u32; 3], at: [DVec3; 3], other: [u32; 3], to: [DVec3; 3]| {
        (0..3).any(|i| {
            let j = (i + 1) % 3;
            !other.contains(&from[i]) && !other.contains(&from[j]) && segment_hits(at[i], at[j], to)
        })
    };
    hits(a, ca, b, cb) || hits(b, cb, a, ca)
}

/// Six times the signed volume of the tetrahedron.
fn side(a: DVec3, b: DVec3, c: DVec3, p: DVec3) -> f64 {
    (b - a).cross(c - a).dot(p - a)
}

fn segment_hits(p: DVec3, q: DVec3, [a, b, c]: [DVec3; 3]) -> bool {
    let (sp, sq) = (side(a, b, c, p), side(a, b, c, q));
    if sp * sq > 0.0 || (sp == 0.0 && sq == 0.0) {
        return false;
    }
    let s = [side(p, q, a, b), side(p, q, b, c), side(p, q, c, a)];
    s.iter().all(|&v| v >= 0.0) || s.iter().all(|&v| v <= 0.0)
}

fn triangle_distance_sq(p: DVec3, [a, b, c]: [DVec3; 3]) -> f64 {
    let to_segment = |a: DVec3, b: DVec3| {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared().max(1e-300)).clamp(0.0, 1.0);
        (p - a - ab * t).length_squared()
    };
    let n = (b - a).cross(c - a);
    let inside = [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(u, v)| (v - u).cross(p - u).dot(n) >= 0.0);
    if inside && n.length_squared() > 0.0 {
        (p - a).dot(n).powi(2) / n.length_squared()
    } else {
        to_segment(a, b).min(to_segment(b, c)).min(to_segment(c, a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_cuts_but_not_neighbours() {
        let points = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [4.0, 4.0, 0.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.5, 1.0],
            [1.5, 1.0, 1.0],
            [9.0, -20.0, 9.0],
        ];
        let flat = [[0, 1, 2], [1, 3, 2]];
        assert!(Bvh::new(&points, &flat).crossing().is_empty());
        let cut = [[0, 1, 2], [1, 3, 2], [4, 5, 6]];
        assert_eq!(Bvh::new(&points, &cut).crossing(), [0, 2]);
        // Joined at one corner, once passing beside the other face and once through it.
        let beside = [[0, 1, 2], [0, 7, 4]];
        assert!(Bvh::new(&points, &beside).crossing().is_empty());
        let through = [[0, 1, 2], [0, 4, 5]];
        assert_eq!(Bvh::new(&points, &through).crossing(), [0, 1]);
    }

    #[test]
    fn measures_distance_to_face_edge_and_corner() {
        let points = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
        let faces = [[0, 1, 2]];
        let tree = Bvh::new(&points, &faces);
        let d = |x, y, z| tree.distance(DVec3::new(x, y, z), 10.0);
        assert_eq!(d(1.0, 1.0, 2.0), 2.0);
        assert_eq!(d(2.0, -3.0, 0.0), 3.0);
        assert_eq!(d(-3.0, -4.0, 0.0), 5.0);
        assert_eq!(d(0.0, 0.0, 11.0), f64::INFINITY);
    }
}
