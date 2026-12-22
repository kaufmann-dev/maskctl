//! Smooth surface for close-up renders: a level set interpolated between voxel centers.
//!
//! Occupancy is blurred, then bounded so that every solid voxel stays above the level and every
//! open one below it. One-voxel walls therefore cannot vanish, nor can one-voxel holes close.

use std::sync::OnceLock;

use glam::DVec3;

use super::raycast::{RayHit, RayScene, step_out_of_cell};
use crate::store::chunk::CHUNK_SIZE;

const LEVEL: f32 = 0.5;
/// Blur reach in voxels; the weights are binomial.
const REACH: usize = 2;
const WEIGHTS: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
/// Least distance from the level for ordinary voxels, and for walls and gaps one voxel wide.
const MARGIN: f32 = 0.03;
const THIN_MARGIN: f32 = 0.35;

pub struct Surface {
    /// Blurred occupancy per chunk, computed when a ray first needs it.
    chunks: Vec<OnceLock<Vec<u8>>>,
    /// Like `RayScene::submasks`, grown by one brick: elsewhere there is no surface.
    near: Vec<u64>,
}

impl RayScene {
    fn surface(&self) -> &Surface {
        self.surface.get_or_init(|| {
            let mut near = vec![0u64; self.submasks.len()];
            for (c, mask) in self.submasks.iter().enumerate() {
                let at = self.manifest.chunk_coords(c);
                for bit in (0..64).filter(|b| mask >> b & 1 == 1) {
                    let b = [bit % 4, bit / 4 % 4, bit / 16];
                    for n in 0..27 {
                        let step = [n % 3, n / 3 % 3, n / 9];
                        // One brick beyond, counted from one to stay unsigned.
                        let q: [u32; 3] = std::array::from_fn(|a| 4 * at[a] + b[a] + step[a]);
                        let grid = self.manifest.geometry.dimensions.map(|d| d.div_ceil(8));
                        if (0..3).all(|a| q[a] > 0 && q[a] <= grid[a]) {
                            let [x, y, z] = q.map(|v| v - 1);
                            near[self.manifest.chunk_index(x / 4, y / 4, z / 4)] |=
                                1 << (x % 4 + 4 * (y % 4 + 4 * (z % 4)));
                        }
                    }
                }
            }
            Surface {
                chunks: (0..self.chunks.len()).map(|_| OnceLock::new()).collect(),
                near,
            }
        })
    }

    fn blurred_chunk(&self, c: usize) -> Vec<u8> {
        const W: usize = CHUNK_SIZE + 2 * REACH;
        let base = self
            .manifest
            .chunk_coords(c)
            .map(|v| (v as usize * CHUNK_SIZE) as i32);
        let solid: Vec<bool> = (0..W * W * W)
            .map(|i| {
                let p = [i % W, i / W % W, i / (W * W)];
                let [x, y, z] = std::array::from_fn(|a| base[a] + p[a] as i32 - REACH as i32);
                self.is_opaque_at(x, y, z)
            })
            .collect();
        let mut blurred: Vec<f32> = solid.iter().map(|&s| f32::from(u8::from(s))).collect();
        for stride in [1, W, W * W] {
            let src = blurred.clone();
            for (i, out) in blurred.iter_mut().enumerate() {
                let p = i / stride % W;
                if (REACH..W - REACH).contains(&p) {
                    *out = (0..5)
                        .map(|k| WEIGHTS[k] * src[i + k * stride - REACH * stride])
                        .sum();
                }
            }
        }
        // Half of the 26 directions; the other half are their opposites.
        let half: Vec<usize> = (14..27usize)
            .map(|n| n % 3 + n / 3 % 3 * W + n / 9 * W * W)
            .collect();
        let center = 1 + W + W * W;
        let mut out = Vec::with_capacity(CHUNK_SIZE.pow(3));
        for z in 0..CHUNK_SIZE {
            for y in 0..CHUNK_SIZE {
                for x in 0..CHUNK_SIZE {
                    let i = (x + REACH) + W * ((y + REACH) + W * (z + REACH));
                    let here = solid[i];
                    let thin = half
                        .iter()
                        .any(|&n| solid[i + n - center] != here && solid[i + center - n] != here);
                    let margin = if thin { THIN_MARGIN } else { MARGIN };
                    let v = if here {
                        blurred[i].max(LEVEL + margin)
                    } else {
                        blurred[i].min(LEVEL - margin)
                    };
                    out.push((v * 255.0).round() as u8);
                }
            }
        }
        out
    }

    fn occupancy(&self, s: &Surface, p: [i32; 3]) -> f32 {
        let d = self.manifest.geometry.dimensions;
        if (0..3).any(|a| p[a] < 0 || p[a] >= d[a] as i32) {
            return 0.0;
        }
        let [x, y, z] = p.map(|v| v as usize);
        let c = self
            .manifest
            .chunk_index((x >> 5) as u32, (y >> 5) as u32, (z >> 5) as u32);
        if s.near[c] == 0 {
            return 0.0;
        }
        let chunk = s.chunks[c].get_or_init(|| self.blurred_chunk(c));
        f32::from(chunk[(x & 31) + CHUNK_SIZE * ((y & 31) + CHUNK_SIZE * (z & 31))]) / 255.0
    }

    fn corners(&self, s: &Surface, cell: [i32; 3]) -> [f32; 8] {
        std::array::from_fn(|k| {
            self.occupancy(s, std::array::from_fn(|a| cell[a] + (k >> a & 1) as i32))
        })
    }

    fn occupancy_at(&self, s: &Surface, p: DVec3) -> f32 {
        let cell = p.floor();
        interpolate(&self.corners(s, cell.as_ivec3().to_array()), p - cell)
    }

    /// Outward direction of the smooth surface at `p`, in voxel space.
    pub fn surface_normal(&self, p: DVec3, fallback: DVec3) -> DVec3 {
        let s = self.surface();
        let slope = |step: DVec3| {
            f64::from(self.occupancy_at(s, p - step) - self.occupancy_at(s, p + step))
        };
        let g = DVec3::new(slope(DVec3::X), slope(DVec3::Y), slope(DVec3::Z));
        if g.length_squared() > 1e-6 {
            g.normalize()
        } else {
            fallback
        }
    }

    /// Ambient occlusion that varies smoothly along the surface.
    pub fn surface_occlusion(&self, p: DVec3, n: DVec3) -> f32 {
        let s = self.surface();
        let mut occluded = 0.0;
        let mut total = 0.0;
        for k in 0..27 {
            let d = DVec3::new(
                f64::from(k % 3 - 1),
                f64::from(k / 3 % 3 - 1),
                f64::from(k / 9 - 1),
            );
            let Some(d) = d.try_normalize() else { continue };
            let facing = d.dot(n) as f32;
            if facing <= 0.0 {
                continue;
            }
            total += facing;
            occluded += facing
                * [(1.5, 1.0), (3.0, 0.6), (5.0, 0.3)]
                    .map(|(r, w)| {
                        w * ((self.occupancy_at(s, p + d * r) - 0.25) * 2.0).clamp(0.0, 1.0)
                    })
                    .into_iter()
                    .fold(0.0, f32::max);
        }
        (1.0 - 0.65 * occluded / total.max(1e-3)).clamp(0.32, 1.0)
    }

    /// First hit of a ray on the smooth surface. The reported voxel is the solid one nearest to it.
    pub fn trace_surface(&self, origin_world: DVec3, dir_world: DVec3) -> Option<RayHit> {
        // Ghosted labels stay blocky: they only tint what is behind them.
        let ghost = (!self.filter.ghost_labels.is_empty())
            .then(|| self.trace_ray(origin_world, dir_world))
            .flatten();
        let Some(mut hit) = self.surface_hit(origin_world, dir_world) else {
            return ghost.filter(|g| g.label == 0);
        };
        if let Some(g) = ghost {
            hit.ghost_acc = g.ghost_acc;
            hit.ghost_rgb = g.ghost_rgb;
        }
        Some(hit)
    }

    fn surface_hit(&self, origin_world: DVec3, dir_world: DVec3) -> Option<RayHit> {
        let s = self.surface();
        let geom = &self.manifest.geometry;
        let ro = geom.world_to_voxel_vec(origin_world);
        let rd = geom.world_dir_to_voxel(dir_world).try_normalize()?;
        let dims = geom.dimensions.map(|v| v as i32);
        let high = DVec3::from_array(dims.map(f64::from));
        let (enter, exit) = super::raycast::intersect_aabb(ro, rd, DVec3::NEG_ONE, high)?;
        let inv = DVec3::from_array(rd.to_array().map(|v| {
            if v.abs() > 1e-12 {
                1.0 / v
            } else {
                f64::INFINITY
            }
        }));
        let sign = rd.to_array().map(|v| if v >= 0.0 { 1 } else { -1 });
        let mut t = enter.max(0.0) + 1e-6;
        while t < exit {
            // The cell between voxel centers `cell` and `cell + 1`.
            let cell = (ro + rd * t).floor().as_ivec3().to_array();
            let mut skip = 1;
            if (0..3).all(|a| (0..dims[a]).contains(&cell[a])) {
                let [x, y, z] = cell.map(|v| v as u32);
                let c = self.manifest.chunk_index(x >> 5, y >> 5, z >> 5);
                if s.near[c] == 0 {
                    skip = 32;
                } else if s.near[c] >> ((x >> 3 & 3) + 4 * ((y >> 3 & 3) + 4 * (z >> 3 & 3))) & 1
                    == 0
                {
                    skip = 8;
                }
            }
            let low = cell.map(|v| f64::from(v.div_euclid(skip) * skip));
            let (next, _) = step_out_of_cell(
                ro,
                inv,
                sign[0],
                sign[1],
                sign[2],
                low[0],
                low[1],
                low[2],
                f64::from(skip),
            );
            if skip == 1 {
                let corners = self.corners(s, cell);
                if corners.iter().any(|&v| v >= LEVEL)
                    && let Some(at) = crossing(&corners, ro - DVec3::from_array(low), rd, t, next)
                {
                    return Some(self.hit_at(s, ro, rd, at, cell, &corners));
                }
            }
            t = next.max(t) + 1e-6;
        }
        None
    }

    fn hit_at(
        &self,
        s: &Surface,
        ro: DVec3,
        rd: DVec3,
        t: f64,
        cell: [i32; 3],
        corners: &[f32; 8],
    ) -> RayHit {
        let p = ro + rd * t;
        let corner = |k: usize| std::array::from_fn::<i32, 3, _>(|a| cell[a] + (k >> a & 1) as i32);
        let center = |v: [i32; 3]| DVec3::from_array(v.map(f64::from));
        let v = (0..8)
            .filter(|&k| corners[k] >= LEVEL)
            .map(corner)
            .min_by(|&a, &b| {
                p.distance_squared(center(a))
                    .total_cmp(&p.distance_squared(center(b)))
            })
            .unwrap_or(cell);
        let n = self.surface_normal(p, -rd);
        let open = |d: DVec3| self.occupancy(s, (center(v) + d).as_ivec3().to_array()) < LEVEL;
        let face = [DVec3::X, DVec3::Y, DVec3::Z]
            .into_iter()
            .flat_map(|d| [d, -d])
            .max_by(|&a, &b| {
                (open(a), a.dot(n))
                    .partial_cmp(&(open(b), b.dot(n)))
                    .expect("finite")
            })
            .unwrap_or(-rd);
        let dims = self.manifest.geometry.dimensions;
        let beside = center(v) + face;
        RayHit {
            voxel: v.map(|c| c as u32),
            adjacent_air: std::array::from_fn(|a| {
                beside[a].clamp(0.0, f64::from(dims[a] - 1)) as u32
            }),
            hit_voxel_f: p,
            hit_world: self.manifest.geometry.voxel_to_world_vec(p),
            label: self.sample_raw(v[0], v[1], v[2]),
            face_normal_voxel: face,
            t_vox: t,
            ghost_acc: 0.0,
            ghost_rgb: [0.0; 3],
        }
    }
}

fn interpolate(c: &[f32; 8], f: DVec3) -> f32 {
    let [x, y, z] = f.as_vec3().to_array();
    let mix = |a: f32, b: f32, w: f32| a + (b - a) * w;
    let row = |k: usize| mix(c[k], c[k + 1], x);
    mix(mix(row(0), row(2), y), mix(row(4), row(6), y), z)
}

/// Where a ray first reaches the level between `t0` and `t1` in one cell; `ro` is relative to it.
fn crossing(corners: &[f32; 8], ro: DVec3, rd: DVec3, t0: f64, t1: f64) -> Option<f64> {
    const SAMPLES: u32 = 6;
    let solid = |t: f64| interpolate(corners, ro + rd * t) >= LEVEL;
    let mut outside = t0;
    if solid(t0) {
        return Some(t0);
    }
    for k in 1..=SAMPLES {
        let t = t0 + (t1 - t0) * f64::from(k) / f64::from(SAMPLES);
        if solid(t) {
            let mut inside = t;
            for _ in 0..12 {
                let mid = 0.5 * (outside + inside);
                if solid(mid) {
                    inside = mid
                } else {
                    outside = mid
                }
            }
            return Some(inside);
        }
        outside = t;
    }
    None
}
