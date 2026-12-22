//! Precision geometric sculpting & carving primitives (`sphere`, `box`, `capsule`/`bridge`,
//! `chisel` V-groove blade, `plane-cut`, `slab`, `flood-fill`, `voxels`).

use std::collections::{BTreeMap, VecDeque};

use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::ops::harness::WritePolicy;
use crate::store::manifest::RoiVolume;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SculptAction {
    Paint,
    Erase,
    Relabel,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case")]
pub enum SculptPrim {
    Sphere {
        action: SculptAction,
        center: [f64; 3],
        radius: f64,
        #[serde(default)]
        label: Option<u16>,
    },
    Ellipsoid {
        action: SculptAction,
        center: [f64; 3],
        radii: [f64; 3],
        #[serde(default)]
        label: Option<u16>,
    },
    Box {
        action: SculptAction,
        min: [u32; 3],
        max: [u32; 3],
        #[serde(default)]
        label: Option<u16>,
    },
    Capsule {
        action: SculptAction,
        points: Vec<[f64; 3]>,
        radius: f64,
        /// Optional per-point radii along `points` for tapered capsules/cones (overrides `radius`).
        #[serde(default)]
        radii: Option<Vec<f64>>,
        #[serde(default)]
        label: Option<u16>,
    },
    /// V-shaped wedge chisel swept along a 3D polyline: carves crisp grooves & ridges!
    Chisel {
        #[serde(default = "default_erase")]
        action: SculptAction,
        points: Vec<[f64; 3]>,
        /// Direction into the material that the V-blade cuts along.
        normal: [f64; 3],
        /// Depth of the V-groove in voxels.
        depth: f64,
        /// Opening angle of the V-groove in degrees (e.g. `45.0`).
        #[serde(default = "default_angle")]
        angle_deg: f64,
        #[serde(default)]
        label: Option<u16>,
    },
    /// Thin planar slot/kerf cut (great for separating two fused parts).
    PlaneCut {
        #[serde(default = "default_erase")]
        action: SculptAction,
        origin: [f64; 3],
        normal: [f64; 3],
        width: f64,
        #[serde(default)]
        bbox: Option<([u32; 3], [u32; 3])>,
        #[serde(default)]
        label: Option<u16>,
    },
    /// Finite-thickness planar wall/slab (e.g. rebuilding a missing wall).
    Slab {
        #[serde(default = "default_paint")]
        action: SculptAction,
        origin: [f64; 3],
        normal: [f64; 3],
        thickness: f64,
        bbox: ([u32; 3], [u32; 3]),
        #[serde(default)]
        label: Option<u16>,
    },
    FloodFill {
        action: SculptAction,
        seed: [u32; 3],
        #[serde(default)]
        max_voxels: Option<usize>,
        #[serde(default)]
        label: Option<u16>,
    },
    Voxels {
        action: SculptAction,
        coords: Vec<[u32; 3]>,
        #[serde(default)]
        label: Option<u16>,
    },
}

fn default_erase() -> SculptAction {
    SculptAction::Erase
}
fn default_paint() -> SculptAction {
    SculptAction::Paint
}
fn default_angle() -> f64 {
    45.0
}

/// Exact voxels to paint and erase, as given by the caller (coordinates not yet validated).
#[derive(Clone, Debug, Default)]
pub struct VoxelLists {
    pub paint: Vec<[i64; 3]>,
    pub erase: Vec<[i64; 3]>,
}

impl VoxelLists {
    /// Tight box around every listed voxel that lies inside the volume.
    pub fn bbox(&self, dims: [u32; 3]) -> Option<VoxelBox> {
        self.paint
            .iter()
            .chain(&self.erase)
            .filter_map(|p| in_volume(*p, dims))
            .map(|p| VoxelBox { min: p, max: p })
            .reduce(|a, b| a.union(b))
    }
}

fn in_volume(p: [i64; 3], dims: [u32; 3]) -> Option<[u32; 3]> {
    (0..3)
        .all(|a| (0..i64::from(dims[a])).contains(&p[a]))
        .then(|| p.map(|v| v as u32))
}

/// Apply exact voxel lists to `roi`: every voxel is written, or nothing is and the error says why.
/// Returns how many listed voxels already had the wanted value.
pub fn apply_voxel_lists(
    roi: &mut RoiVolume,
    dims: [u32; 3],
    allowed_box: Option<VoxelBox>,
    active: Option<&[bool]>,
    label: u16,
    policy: &WritePolicy,
    lists: &VoxelLists,
) -> Result<u64> {
    let sz = roi.size();
    let old = roi.data.clone();
    let mut wanted: Vec<Option<u16>> = vec![None; old.len()];
    let mut refused: BTreeMap<&str, (u64, [i64; 3])> = BTreeMap::new();
    let mut already = 0u64;
    for (coords, value) in [(&lists.paint, label), (&lists.erase, 0)] {
        for &p in coords {
            let reason = match in_volume(p, dims) {
                None => "outside_volume",
                Some(v) if allowed_box.is_some_and(|b| !b.contains(v)) => "outside_box",
                Some(v) => {
                    let l: [usize; 3] = std::array::from_fn(|a| (v[a] - roi.bbox.min[a]) as usize);
                    let i = l[0] + sz[0] * (l[1] + sz[1] * l[2]);
                    let may_write = old[i] == 0
                        || old[i] == label
                        || match policy {
                            WritePolicy::TargetOnly => false,
                            WritePolicy::OverwriteLabels(ls) => ls.contains(&old[i]),
                            WritePolicy::OverwriteAll => true,
                        };
                    if active.is_some_and(|m| !m[i]) {
                        "outside_selection"
                    } else if wanted[i].is_some_and(|w| w != value) {
                        "in_both_lists"
                    } else if !may_write {
                        "holds_other_label"
                    } else {
                        if wanted[i].is_none() && old[i] == value {
                            already += 1;
                        }
                        wanted[i] = Some(value);
                        roi.data[i] = value;
                        continue;
                    }
                }
            };
            refused.entry(reason).or_insert((0, p)).0 += 1;
        }
    }
    if refused.is_empty() {
        return Ok(already);
    }
    let total: u64 = refused.values().map(|r| r.0).sum();
    let why: Vec<String> = refused
        .iter()
        .map(|(k, r)| format!("{} {k}", r.0))
        .collect();
    let refused: serde_json::Map<String, Value> = refused
        .into_iter()
        .map(|(k, (n, p))| (k.to_string(), json!({ "count": n, "example": p })))
        .collect();
    Err(MaskctlError::rejected(
        "voxels_refused",
        format!(
            "{total} listed voxels cannot be written ({}); nothing modified",
            why.join(", ")
        ),
        json!({ "refused": refused }),
    ))
}

/// Compute tight bounding box covering all primitives in a sculpt batch (clamped to `dims`).
pub fn batch_bbox(
    prims: &[SculptPrim],
    fallback: Option<VoxelBox>,
    dims: [u32; 3],
) -> Result<VoxelBox> {
    let mut out: Option<VoxelBox> = None;
    let expand = |cur: &mut Option<VoxelBox>, bb: VoxelBox| {
        if let Some(c) = bb.clamped(dims) {
            *cur = Some(match *cur {
                None => c,
                Some(prev) => prev.union(c),
            });
        }
    };
    let pt_box = |c: [f64; 3], r: [f64; 3]| -> VoxelBox {
        let lo = [
            (c[0] - r[0]).floor().max(0.0) as u32,
            (c[1] - r[1]).floor().max(0.0) as u32,
            (c[2] - r[2]).floor().max(0.0) as u32,
        ];
        let hi = [
            (c[0] + r[0]).ceil().min((dims[0] - 1) as f64) as u32,
            (c[1] + r[1]).ceil().min((dims[1] - 1) as f64) as u32,
            (c[2] + r[2]).ceil().min((dims[2] - 1) as f64) as u32,
        ];
        VoxelBox {
            min: [lo[0].min(hi[0]), lo[1].min(hi[1]), lo[2].min(hi[2])],
            max: [lo[0].max(hi[0]), lo[1].max(hi[1]), lo[2].max(hi[2])],
        }
    };

    for p in prims {
        match p {
            SculptPrim::Sphere { center, radius, .. } => {
                expand(&mut out, pt_box(*center, [*radius + 1.0; 3]));
            }
            SculptPrim::Ellipsoid { center, radii, .. } => {
                expand(
                    &mut out,
                    pt_box(*center, [radii[0] + 1.0, radii[1] + 1.0, radii[2] + 1.0]),
                );
            }
            SculptPrim::Box { min, max, .. } => {
                expand(&mut out, VoxelBox::new(*min, *max)?);
            }
            SculptPrim::Capsule {
                points,
                radius,
                radii,
                ..
            } => {
                for (idx, pt) in points.iter().enumerate() {
                    let r = radii
                        .as_ref()
                        .and_then(|rs| rs.get(idx).copied())
                        .unwrap_or(*radius);
                    expand(&mut out, pt_box(*pt, [r + 1.0; 3]));
                }
            }
            SculptPrim::Chisel {
                points,
                depth,
                angle_deg,
                ..
            } => {
                let half_w = depth * (angle_deg.to_radians() * 0.5).tan().max(0.5);
                let pad = depth.max(half_w) + 2.0;
                for pt in points {
                    expand(&mut out, pt_box(*pt, [pad; 3]));
                }
            }
            SculptPrim::PlaneCut { bbox, .. } => {
                if let Some((lo, hi)) = bbox {
                    expand(&mut out, VoxelBox::new(*lo, *hi)?);
                } else if let Some(fb) = fallback {
                    expand(&mut out, fb);
                } else {
                    return Err(MaskctlError::usage(
                        "plane-cut requires --selection or an explicit bbox in the JSON item",
                    ));
                }
            }
            SculptPrim::Slab { bbox, .. } => {
                expand(&mut out, VoxelBox::new(bbox.0, bbox.1)?);
            }
            SculptPrim::FloodFill { seed, .. } => {
                if let Some(fb) = fallback {
                    expand(&mut out, fb);
                } else {
                    expand(&mut out, VoxelBox::new(*seed, *seed)?.padded(32, dims));
                }
            }
            SculptPrim::Voxels { coords, .. } => {
                for c in coords {
                    expand(&mut out, VoxelBox { min: *c, max: *c });
                }
            }
        }
    }
    out.ok_or_else(|| MaskctlError::usage("sculpt batch contains no valid primitives"))
}

/// Apply all primitives in order onto `roi`, honoring `active` mask and `WritePolicy`.
pub fn apply_sculpt_batch(
    roi: &mut RoiVolume,
    active: Option<&[bool]>,
    default_label: u16,
    policy: &WritePolicy,
    prims: &[SculptPrim],
) -> Result<usize> {
    let sz = roi.size();
    let bb = roi.bbox;
    let mut applied = 0usize;

    let apply_voxel =
        |roi: &mut RoiVolume, i: usize, action: SculptAction, lbl: u16, pol: &WritePolicy| {
            if let Some(act) = active
                && !act[i]
            {
                return;
            }
            let old = roi.data[i];
            let allowed = match pol {
                WritePolicy::TargetOnly => old == 0 || old == lbl,
                WritePolicy::OverwriteLabels(ls) => old == 0 || old == lbl || ls.contains(&old),
                WritePolicy::OverwriteAll => true,
            };
            if !allowed {
                return;
            }
            match action {
                SculptAction::Paint => roi.data[i] = lbl,
                SculptAction::Erase => {
                    if old == lbl
                        || matches!(pol, WritePolicy::OverwriteAll)
                        || matches!(pol, WritePolicy::OverwriteLabels(ls) if ls.contains(&old))
                    {
                        roi.data[i] = 0;
                    }
                }
                SculptAction::Relabel => {
                    if old != 0 {
                        roi.data[i] = lbl;
                    }
                }
            }
        };

    for prim in prims {
        applied += 1;
        match prim {
            SculptPrim::Sphere {
                action,
                center,
                radius,
                label,
            } => {
                let lbl = label.unwrap_or(default_label);
                let r2 = radius * radius;
                for z in 0..sz[2] {
                    let dz = f64::from(bb.min[2] + z as u32) - center[2];
                    if dz * dz > r2 {
                        continue;
                    }
                    for y in 0..sz[1] {
                        let dy = f64::from(bb.min[1] + y as u32) - center[1];
                        if dy * dy + dz * dz > r2 {
                            continue;
                        }
                        for x in 0..sz[0] {
                            let dx = f64::from(bb.min[0] + x as u32) - center[0];
                            if dx * dx + dy * dy + dz * dz <= r2 {
                                let i = roi.idx(x, y, z);
                                apply_voxel(roi, i, *action, lbl, policy);
                            }
                        }
                    }
                }
            }
            SculptPrim::Ellipsoid {
                action,
                center,
                radii,
                label,
            } => {
                let lbl = label.unwrap_or(default_label);
                let rx = radii[0].max(1e-4);
                let ry = radii[1].max(1e-4);
                let rz = radii[2].max(1e-4);
                for z in 0..sz[2] {
                    let dz = (f64::from(bb.min[2] + z as u32) - center[2]) / rz;
                    for y in 0..sz[1] {
                        let dy = (f64::from(bb.min[1] + y as u32) - center[1]) / ry;
                        for x in 0..sz[0] {
                            let dx = (f64::from(bb.min[0] + x as u32) - center[0]) / rx;
                            if dx * dx + dy * dy + dz * dz <= 1.0 {
                                let i = roi.idx(x, y, z);
                                apply_voxel(roi, i, *action, lbl, policy);
                            }
                        }
                    }
                }
            }
            SculptPrim::Box {
                action,
                min,
                max,
                label,
            } => {
                let lbl = label.unwrap_or(default_label);
                let bx = VoxelBox::new(*min, *max)?;
                if let Some(inter) = bx.intersect(bb) {
                    for gz in inter.min[2]..=inter.max[2] {
                        for gy in inter.min[1]..=inter.max[1] {
                            for gx in inter.min[0]..=inter.max[0] {
                                let i = roi.idx(
                                    (gx - bb.min[0]) as usize,
                                    (gy - bb.min[1]) as usize,
                                    (gz - bb.min[2]) as usize,
                                );
                                apply_voxel(roi, i, *action, lbl, policy);
                            }
                        }
                    }
                }
            }
            SculptPrim::Capsule {
                action,
                points,
                radius,
                radii,
                label,
            } => {
                if points.is_empty() {
                    continue;
                }
                let lbl = label.unwrap_or(default_label);
                let pt_r = |idx: usize| -> f64 {
                    radii
                        .as_ref()
                        .and_then(|rs| rs.get(idx).copied())
                        .unwrap_or(*radius)
                };
                let segs: Vec<(DVec3, DVec3, f64, f64)> = if points.len() == 1 {
                    let r0 = pt_r(0);
                    vec![(
                        DVec3::from_array(points[0]),
                        DVec3::from_array(points[0]),
                        r0,
                        r0,
                    )]
                } else {
                    (0..points.len() - 1)
                        .map(|k| {
                            (
                                DVec3::from_array(points[k]),
                                DVec3::from_array(points[k + 1]),
                                pt_r(k),
                                pt_r(k + 1),
                            )
                        })
                        .collect()
                };
                for z in 0..sz[2] {
                    let gz = f64::from(bb.min[2] + z as u32);
                    for y in 0..sz[1] {
                        let gy = f64::from(bb.min[1] + y as u32);
                        for x in 0..sz[0] {
                            let gx = f64::from(bb.min[0] + x as u32);
                            let p = DVec3::new(gx, gy, gz);
                            let hit = segs.iter().any(|&(a, b, r0, r1)| {
                                let ab = b - a;
                                let l2 = ab.length_squared();
                                let t = if l2 < 1e-12 {
                                    0.0
                                } else {
                                    ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
                                };
                                let r = r0 + t * (r1 - r0);
                                let q = a + ab * t;
                                (p - q).length_squared() <= r * r
                            });
                            if hit {
                                let i = roi.idx(x, y, z);
                                apply_voxel(roi, i, *action, lbl, policy);
                            }
                        }
                    }
                }
            }
            SculptPrim::Chisel {
                action,
                points,
                normal,
                depth,
                angle_deg,
                label,
            } => {
                if points.len() < 2 {
                    return Err(MaskctlError::usage(
                        "chisel primitive needs at least 2 points along the groove polyline",
                    ));
                }
                let lbl = label.unwrap_or(default_label);
                let n = DVec3::from_array(*normal).normalize_or_zero();
                if n.length_squared() < 0.5 {
                    return Err(MaskctlError::usage("chisel normal must be nonzero"));
                }
                let tan_half = (angle_deg.clamp(5.0, 160.0).to_radians() * 0.5).tan();
                let segs: Vec<(DVec3, DVec3)> = points
                    .windows(2)
                    .map(|w| (DVec3::from_array(w[0]), DVec3::from_array(w[1])))
                    .collect();

                for z in 0..sz[2] {
                    let gz = f64::from(bb.min[2] + z as u32);
                    for y in 0..sz[1] {
                        let gy = f64::from(bb.min[1] + y as u32);
                        for x in 0..sz[0] {
                            let gx = f64::from(bb.min[0] + x as u32);
                            let p = DVec3::new(gx, gy, gz);
                            let inside = segs.iter().any(|&(a, b)| {
                                let ab = b - a;
                                let t = (p - a).dot(ab) / ab.length_squared().max(1e-12);
                                if !(0.0..=1.0).contains(&t) {
                                    return false;
                                }
                                let q = a + ab * t;
                                let rel = p - q;
                                // Distance along cut direction `n` (0 at surface edge -> depth at tip).
                                let d_in = rel.dot(n);
                                if d_in < -1.0 || d_in > *depth {
                                    return false;
                                }
                                // Lateral distance perpendicular to both segment and cut direction.
                                let side = (rel - n * d_in).length();
                                let allowed_half_w =
                                    ((*depth - d_in).max(0.0) * tan_half).max(0.45);
                                side <= allowed_half_w
                            });
                            if inside {
                                let i = roi.idx(x, y, z);
                                apply_voxel(roi, i, *action, lbl, policy);
                            }
                        }
                    }
                }
            }
            SculptPrim::PlaneCut {
                action,
                origin,
                normal,
                width,
                bbox,
                label,
            } => {
                let lbl = label.unwrap_or(default_label);
                let o = DVec3::from_array(*origin);
                let n = DVec3::from_array(*normal).normalize_or_zero();
                if n.length_squared() < 0.5 {
                    return Err(MaskctlError::usage("plane-cut normal must be nonzero"));
                }
                let half_w = 0.5 * width.max(0.5);
                let lim = bbox.map(|(a, b)| VoxelBox { min: a, max: b });
                for z in 0..sz[2] {
                    let gz = bb.min[2] + z as u32;
                    for y in 0..sz[1] {
                        let gy = bb.min[1] + y as u32;
                        for x in 0..sz[0] {
                            let gx = bb.min[0] + x as u32;
                            if let Some(lb) = lim
                                && !lb.contains([gx, gy, gz])
                            {
                                continue;
                            }
                            let p = DVec3::new(f64::from(gx), f64::from(gy), f64::from(gz));
                            if (p - o).dot(n).abs() <= half_w {
                                let i = roi.idx(x, y, z);
                                apply_voxel(roi, i, *action, lbl, policy);
                            }
                        }
                    }
                }
            }
            SculptPrim::Slab {
                action,
                origin,
                normal,
                thickness,
                bbox,
                label,
            } => {
                let lbl = label.unwrap_or(default_label);
                let o = DVec3::from_array(*origin);
                let n = DVec3::from_array(*normal).normalize_or_zero();
                let half_t = 0.5 * thickness.max(0.5);
                let lim = VoxelBox::new(bbox.0, bbox.1)?;
                if let Some(inter) = lim.intersect(bb) {
                    for gz in inter.min[2]..=inter.max[2] {
                        for gy in inter.min[1]..=inter.max[1] {
                            for gx in inter.min[0]..=inter.max[0] {
                                let p = DVec3::new(f64::from(gx), f64::from(gy), f64::from(gz));
                                if (p - o).dot(n).abs() <= half_t {
                                    let i = roi.idx(
                                        (gx - bb.min[0]) as usize,
                                        (gy - bb.min[1]) as usize,
                                        (gz - bb.min[2]) as usize,
                                    );
                                    apply_voxel(roi, i, *action, lbl, policy);
                                }
                            }
                        }
                    }
                }
            }
            SculptPrim::FloodFill {
                action,
                seed,
                max_voxels,
                label,
            } => {
                if !bb.contains(*seed) {
                    continue;
                }
                let lbl = label.unwrap_or(default_label);
                let sx = (seed[0] - bb.min[0]) as usize;
                let sy = (seed[1] - bb.min[1]) as usize;
                let sz0 = (seed[2] - bb.min[2]) as usize;
                let seed_val = roi.get_local(sx, sy, sz0);
                let cap = max_voxels.unwrap_or(500_000);
                let mut visited = vec![false; roi.data.len()];
                let mut q = VecDeque::new();
                let start = roi.idx(sx, sy, sz0);
                visited[start] = true;
                q.push_back((sx, sy, sz0));
                let mut filled = 0usize;
                while let Some((x, y, z)) = q.pop_front() {
                    if filled >= cap {
                        break;
                    }
                    let i = roi.idx(x, y, z);
                    apply_voxel(roi, i, *action, lbl, policy);
                    filled += 1;
                    for (nx1, ny1, nz1) in [
                        (x.wrapping_sub(1), y, z),
                        (x + 1, y, z),
                        (x, y.wrapping_sub(1), z),
                        (x, y + 1, z),
                        (x, y, z.wrapping_sub(1)),
                        (x, y, z + 1),
                    ] {
                        if nx1 < sz[0] && ny1 < sz[1] && nz1 < sz[2] {
                            let ni = roi.idx(nx1, ny1, nz1);
                            if !visited[ni] && roi.data[ni] == seed_val {
                                if let Some(act) = active
                                    && !act[ni]
                                {
                                    continue;
                                }
                                visited[ni] = true;
                                q.push_back((nx1, ny1, nz1));
                            }
                        }
                    }
                }
            }
            SculptPrim::Voxels {
                action,
                coords,
                label,
            } => {
                let lbl = label.unwrap_or(default_label);
                for &c in coords {
                    if bb.contains(c) {
                        let i = roi.idx(
                            (c[0] - bb.min[0]) as usize,
                            (c[1] - bb.min[1]) as usize,
                            (c[2] - bb.min[2]) as usize,
                        );
                        apply_voxel(roi, i, *action, lbl, policy);
                    }
                }
            }
        }
    }
    Ok(applied)
}
