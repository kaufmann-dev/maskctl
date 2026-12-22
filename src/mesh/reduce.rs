//! Removing triangles by joining the two ends of an edge, cheapest first (quadric error metric).
//!
//! A step is refused if it would break the closed surface, turn a face over, leave a sliver, or
//! move the surface too far.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use glam::{DMat3, DVec3};
use rayon::prelude::*;

use super::Triangles;
use super::bvh::corners;

/// Sum of squared distances to a set of planes.
#[derive(Clone, Copy, Default)]
struct Quadric {
    a: DMat3Sym,
    b: DVec3,
    c: f64,
}

#[derive(Clone, Copy, Default)]
struct DMat3Sym([f64; 6]);

impl Quadric {
    fn plane(n: DVec3, p: DVec3) -> Self {
        let d = -n.dot(p);
        Self {
            a: DMat3Sym([
                n.x * n.x,
                n.x * n.y,
                n.x * n.z,
                n.y * n.y,
                n.y * n.z,
                n.z * n.z,
            ]),
            b: n * d,
            c: d * d,
        }
    }

    fn plus(&self, o: &Self) -> Self {
        Self {
            a: DMat3Sym(std::array::from_fn(|i| self.a.0[i] + o.a.0[i])),
            b: self.b + o.b,
            c: self.c + o.c,
        }
    }

    fn matrix(&self) -> DMat3 {
        let [xx, xy, xz, yy, yz, zz] = self.a.0;
        DMat3::from_cols(
            DVec3::new(xx, xy, xz),
            DVec3::new(xy, yy, yz),
            DVec3::new(xz, yz, zz),
        )
    }

    fn at(&self, p: DVec3) -> f64 {
        (p.dot(self.matrix() * p) + 2.0 * self.b.dot(p) + self.c).max(0.0)
    }

    /// The point closest to all planes, held near `mid` in directions that do not matter.
    fn best(&self, mid: DVec3) -> DVec3 {
        let hold = 1e-3 * (self.a.0[0] + self.a.0[3] + self.a.0[5]).max(1e-9);
        let m = self.matrix() + DMat3::from_diagonal(DVec3::splat(hold));
        m.inverse() * (mid * hold - self.b)
    }
}

struct Step {
    key: f32,
    ends: [u32; 2],
    versions: [u32; 2],
}

impl Ord for Step {
    fn cmp(&self, o: &Self) -> Ordering {
        // The heap returns the largest entry, so the cheapest step has to compare as greatest.
        o.key.total_cmp(&self.key).then(o.ends.cmp(&self.ends))
    }
}
impl PartialOrd for Step {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl PartialEq for Step {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for Step {}

struct Reducer {
    /// Positions as they will be written, relative to `origin` only inside the quadrics.
    points: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
    alive: Vec<bool>,
    around: Vec<Vec<u32>>,
    quadrics: Vec<Quadric>,
    versions: Vec<u32>,
    origin: DVec3,
    max_sq: f64,
    /// Edge length, squared, that costs as much as 1/500 of the allowed error.
    long_sq: f64,
}

/// Reduce the closed surface so that it stays within `max_error` of every original plane.
/// `locked` points do not move. `edge` is the usual edge length of the input.
pub fn reduce(
    points: &[[f32; 3]],
    faces: &[[u32; 3]],
    locked: &[bool],
    max_error: f64,
    edge: f64,
) -> Triangles {
    let origin = DVec3::from_array(points[0].map(f64::from));
    let mut around = vec![Vec::with_capacity(8); points.len()];
    let mut quadrics = vec![Quadric::default(); points.len()];
    for (i, &f) in faces.iter().enumerate() {
        let [a, b, c] = corners(points, f);
        let q = Quadric::plane((b - a).cross(c - a).normalize_or_zero(), a - origin);
        for v in f {
            around[v as usize].push(i as u32);
            quadrics[v as usize] = quadrics[v as usize].plus(&q);
        }
    }
    let mut r = Reducer {
        points: points.to_vec(),
        faces: faces.to_vec(),
        alive: vec![true; faces.len()],
        around,
        quadrics,
        versions: vec![0; points.len()],
        origin,
        max_sq: max_error * max_error,
        long_sq: 500.0 * edge * edge,
    };
    let first: Vec<Step> = faces
        .par_iter()
        .flat_map_iter(|f| (0..3).map(move |i| [f[i], f[(i + 1) % 3]]))
        .filter(|&[a, b]| a < b && !locked[a as usize] && !locked[b as usize])
        .filter_map(|ends| r.step(ends))
        .collect();
    let mut heap = BinaryHeap::from(first);
    while let Some(s) = heap.pop() {
        if s.versions != s.ends.map(|v| r.versions[v as usize]) {
            continue;
        }
        let Some(kept) = r.join(s.ends) else {
            continue;
        };
        let mut neighbours = r.neighbours(kept);
        neighbours.retain(|&n| !locked[n as usize]);
        heap.extend(neighbours.iter().filter_map(|&n| r.step([kept, n])));
    }
    r.finish()
}

impl Reducer {
    fn at(&self, v: u32) -> DVec3 {
        DVec3::from_array(self.points[v as usize].map(f64::from))
    }

    fn target(&self, [a, b]: [u32; 2]) -> (DVec3, Quadric) {
        let q = self.quadrics[a as usize].plus(&self.quadrics[b as usize]);
        let mid = (self.at(a) + self.at(b)) / 2.0 - self.origin;
        // Rounded as it will be stored, so that the error is that of the written point.
        let p = q.best(mid) + self.origin;
        (
            DVec3::from_array(p.to_array().map(|v| f64::from(v as f32))),
            q,
        )
    }

    fn step(&self, ends: [u32; 2]) -> Option<Step> {
        let (p, q) = self.target(ends);
        let error = q.at(p - self.origin);
        let length = self.at(ends[0]).distance_squared(self.at(ends[1]));
        (error <= self.max_sq).then(|| Step {
            key: (error / self.max_sq + length / self.long_sq) as f32,
            ends,
            versions: ends.map(|v| self.versions[v as usize]),
        })
    }

    fn neighbours(&self, v: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self.around[v as usize]
            .iter()
            .flat_map(|&f| self.faces[f as usize])
            .filter(|&n| n != v)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Join `b` into `a`; returns `a`, or `None` if the step would damage the surface.
    fn join(&mut self, ends: [u32; 2]) -> Option<u32> {
        let [a, b] = ends;
        let (p, q) = self.target(ends);
        // Closed surfaces stay closed only if the two ends share exactly the two opposite corners.
        let of_b = self.neighbours(b);
        let shared = self
            .neighbours(a)
            .iter()
            .filter(|n| of_b.contains(n))
            .count();
        if shared != 2 {
            return None;
        }
        let both = |f: &u32| {
            let face = self.faces[*f as usize];
            face.contains(&a) && face.contains(&b)
        };
        let mut worst_before = 1f64;
        let mut worst_after = 1f64;
        for &f in self.around[a as usize]
            .iter()
            .chain(&self.around[b as usize])
        {
            let old = corners(&self.points, self.faces[f as usize]);
            let (n_old, shape) = shape(old);
            worst_before = worst_before.min(shape);
            if both(&f) {
                continue;
            }
            let mut new = old;
            for (corner, v) in new.iter_mut().zip(self.faces[f as usize]) {
                if ends.contains(&v) {
                    *corner = p;
                }
            }
            let (n_new, shape) = self::shape(new);
            worst_after = worst_after.min(shape);
            if n_new.dot(n_old) < 0.5 {
                return None;
            }
        }
        if worst_after < worst_before.min(0.25) {
            return None;
        }
        let from_b = std::mem::take(&mut self.around[b as usize]);
        for f in from_b {
            let face = &mut self.faces[f as usize];
            if face.contains(&a) {
                self.alive[f as usize] = false;
                for v in *face {
                    if v != b {
                        self.around[v as usize].retain(|&g| g != f);
                    }
                }
            } else {
                for v in face.iter_mut().filter(|v| **v == b) {
                    *v = a;
                }
                self.around[a as usize].push(f);
            }
        }
        self.points[a as usize] = p.to_array().map(|v| v as f32);
        self.quadrics[a as usize] = q;
        self.versions[a as usize] += 1;
        self.versions[b as usize] = u32::MAX;
        Some(a)
    }

    fn finish(self) -> Triangles {
        let mut number = vec![u32::MAX; self.points.len()];
        let mut points = Vec::new();
        let mut faces = Vec::new();
        for (f, _) in self
            .faces
            .iter()
            .zip(&self.alive)
            .filter(|(_, alive)| **alive)
        {
            faces.push(f.map(|v| {
                if number[v as usize] == u32::MAX {
                    number[v as usize] = points.len() as u32;
                    points.push(self.points[v as usize]);
                }
                number[v as usize]
            }));
        }
        (points, faces)
    }
}

/// Unit normal, and how close the triangle is to equilateral (1) or to a sliver (0).
fn shape([a, b, c]: [DVec3; 3]) -> (DVec3, f64) {
    let n = (b - a).cross(c - a);
    let sides = (b - a).length_squared() + (c - b).length_squared() + (a - c).length_squared();
    let quality = 2.0 * 3f64.sqrt() * n.length() / sides.max(1e-300);
    (n.normalize_or_zero(), quality)
}
