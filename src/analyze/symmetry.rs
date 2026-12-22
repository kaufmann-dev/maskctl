//! Bilateral mid-sagittal symmetry plane estimation and asymmetry scan.

use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::analyze::{ScanItem, ScanResult, coords_stats, save_scan_selection};
use crate::error::Result;
use crate::geometry::VoxelBox;
use crate::selection::label_bbox;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SymmetryPlane {
    /// Plane origin in continuous voxel coordinates.
    pub origin_voxel: [f64; 3],
    /// Unit plane normal in voxel space (points along the left-right axis).
    pub normal_voxel: [f64; 3],
    /// Plane origin in physical RAS+ world coordinates (mm).
    pub origin_world: [f64; 3],
    /// Unit plane normal in physical RAS+ world coordinates.
    pub normal_world: [f64; 3],
    /// Dominant voxel axis (`0=x, 1=y, 2=z`).
    pub lr_axis: usize,
    /// Bilateral Dice overlap across the estimated plane (0..=1).
    pub symmetry_dice: f64,
}

/// Estimate the bilateral mid-sagittal symmetry plane via coarse-to-fine reflection Dice optimization.
pub fn estimate_symmetry_plane(
    ws: &Workspace,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
) -> Result<SymmetryPlane> {
    let (lr_axis, _) = manifest.geometry.voxel_axis_for_world(0);
    let bb = match labels {
        Some(ls) => label_bbox(manifest, ls),
        None => manifest.foreground_bbox(),
    }
    .unwrap_or_else(|| VoxelBox::full(manifest.geometry.dimensions));

    let roi = manifest.load_roi(&ws.objects_dir(), bb)?;
    let sz = roi.size();

    // Downsample by stride = 4 (or 2 for small volumes) for rapid global search.
    let stride = if sz[0].max(sz[1]).max(sz[2]) >= 160 {
        4usize
    } else if sz[0].max(sz[1]).max(sz[2]) >= 64 {
        2usize
    } else {
        1usize
    };
    let ds = [
        sz[0].div_ceil(stride),
        sz[1].div_ceil(stride),
        sz[2].div_ceil(stride),
    ];
    let mut sub = vec![false; ds[0] * ds[1] * ds[2]];
    let mut sum = DVec3::ZERO;
    let mut cnt = 0.0f64;

    for dz in 0..ds[2] {
        let lz = (dz * stride).min(sz[2] - 1);
        for dy in 0..ds[1] {
            let ly = (dy * stride).min(sz[1] - 1);
            for dx in 0..ds[0] {
                let lx = (dx * stride).min(sz[0] - 1);
                let v = roi.get_local(lx, ly, lz);
                let is_fg = match labels {
                    Some(ls) => ls.contains(&v),
                    None => v != 0,
                };
                if is_fg {
                    sub[dx + ds[0] * (dy + ds[1] * dz)] = true;
                    sum += DVec3::new(dx as f64, dy as f64, dz as f64);
                    cnt += 1.0;
                }
            }
        }
    }

    let centroid_sub = if cnt > 0.0 {
        sum / cnt
    } else {
        DVec3::new(ds[0] as f64 * 0.5, ds[1] as f64 * 0.5, ds[2] as f64 * 0.5)
    };

    let (t1, t2) = match lr_axis {
        0 => (1usize, 2usize),
        1 => (0usize, 2usize),
        _ => (0usize, 1usize),
    };

    let score_plane = |offset: f64, tilt1: f64, tilt2: f64| -> f64 {
        let mut n = [0.0f64; 3];
        n[lr_axis] = 1.0;
        n[t1] = tilt1;
        n[t2] = tilt2;
        let nv = DVec3::from_array(n).normalize();
        let mut orig = centroid_sub;
        orig[lr_axis] += offset;
        let mut inter = 0u64;
        let mut total = 0u64;
        for dz in 0..ds[2] {
            for dy in 0..ds[1] {
                for dx in 0..ds[0] {
                    if !sub[dx + ds[0] * (dy + ds[1] * dz)] {
                        continue;
                    }
                    total += 1;
                    let p = DVec3::new(dx as f64, dy as f64, dz as f64);
                    let d = (p - orig).dot(nv);
                    let r = p - 2.0 * d * nv;
                    let rx = r.x.round() as isize;
                    let ry = r.y.round() as isize;
                    let rz = r.z.round() as isize;
                    if rx >= 0
                        && ry >= 0
                        && rz >= 0
                        && (rx as usize) < ds[0]
                        && (ry as usize) < ds[1]
                        && (rz as usize) < ds[2]
                        && sub[rx as usize + ds[0] * (ry as usize + ds[1] * rz as usize)]
                    {
                        inter += 1;
                    }
                }
            }
        }
        if total == 0 {
            0.0
        } else {
            inter as f64 / total as f64
        }
    };

    // Coordinate-descent coarse-to-fine search over (offset, tilt1, tilt2).
    let mut best_off = 0.0f64;
    let mut best_t1 = 0.0f64;
    let mut best_t2 = 0.0f64;
    let mut best_score = score_plane(0.0, 0.0, 0.0);

    for (off_step, ang_step) in [(4.0, 0.08), (1.5, 0.03), (0.5, 0.01), (0.2, 0.004)] {
        for _ in 0..4 {
            let mut improved = false;
            for delta in [-off_step, off_step] {
                let s = score_plane(best_off + delta, best_t1, best_t2);
                if s > best_score + 1e-6 {
                    best_score = s;
                    best_off += delta;
                    improved = true;
                }
            }
            for delta in [-ang_step, ang_step] {
                let s = score_plane(best_off, best_t1 + delta, best_t2);
                if s > best_score + 1e-6 {
                    best_score = s;
                    best_t1 += delta;
                    improved = true;
                }
            }
            for delta in [-ang_step, ang_step] {
                let s = score_plane(best_off, best_t1, best_t2 + delta);
                if s > best_score + 1e-6 {
                    best_score = s;
                    best_t2 += delta;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }

    let mut orig_sub = centroid_sub;
    orig_sub[lr_axis] += best_off;
    let orig_vox = [
        f64::from(bb.min[0]) + orig_sub.x * stride as f64,
        f64::from(bb.min[1]) + orig_sub.y * stride as f64,
        f64::from(bb.min[2]) + orig_sub.z * stride as f64,
    ];
    let mut n_arr = [0.0f64; 3];
    n_arr[lr_axis] = 1.0;
    n_arr[t1] = best_t1;
    n_arr[t2] = best_t2;
    let nv = DVec3::from_array(n_arr).normalize();
    let origin_world = manifest.geometry.voxel_to_world(orig_vox);
    let nw = manifest.geometry.voxel_dir_to_world(nv).normalize();

    Ok(SymmetryPlane {
        origin_voxel: orig_vox,
        normal_voxel: nv.to_array(),
        origin_world,
        normal_world: nw.to_array(),
        lr_axis,
        symmetry_dice: best_score,
    })
}

/// Scan asymmetric foreground voxels within `roi_box` relative to the mid-sagittal symmetry plane.
pub fn scan_asymmetry(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    limit: usize,
) -> Result<ScanResult> {
    let plane = estimate_symmetry_plane(ws, manifest, labels)?;
    let work_box = roi_box
        .or_else(|| match labels {
            Some(ls) => label_bbox(manifest, ls),
            None => manifest.foreground_bbox(),
        })
        .unwrap_or_else(|| VoxelBox::full(manifest.geometry.dimensions));
    let roi = manifest.load_roi(&ws.objects_dir(), work_box)?;
    let sz = roi.size();
    let orig = DVec3::from_array(plane.origin_voxel);
    let nv = DVec3::from_array(plane.normal_voxel);

    let mut asym = Vec::new();
    let mut sum_off = 0.0f64;
    let mut max_off = 0.0f64;
    let sp = manifest.geometry.spacing[plane.lr_axis];

    for z in 0..sz[2] {
        for y in 0..sz[1] {
            for x in 0..sz[0] {
                let v = roi.get_local(x, y, z);
                let is_fg = match labels {
                    Some(ls) => ls.contains(&v),
                    None => v != 0,
                };
                if !is_fg {
                    continue;
                }
                let p = DVec3::new(
                    f64::from(work_box.min[0]) + x as f64,
                    f64::from(work_box.min[1]) + y as f64,
                    f64::from(work_box.min[2]) + z as f64,
                );
                let d = (p - orig).dot(nv);
                let r = p - 2.0 * d * nv;
                let rx = r.x.round() as i64 - i64::from(work_box.min[0]);
                let ry = r.y.round() as i64 - i64::from(work_box.min[1]);
                let rz = r.z.round() as i64 - i64::from(work_box.min[2]);
                let mirrored_fg = if rx >= 0
                    && ry >= 0
                    && rz >= 0
                    && (rx as usize) < sz[0]
                    && (ry as usize) < sz[1]
                    && (rz as usize) < sz[2]
                {
                    let mv = roi.get_local(rx as usize, ry as usize, rz as usize);
                    match labels {
                        Some(ls) => ls.contains(&mv),
                        None => mv != 0,
                    }
                } else {
                    false
                };
                if !mirrored_fg {
                    let off_mm = d.abs() * sp;
                    sum_off += off_mm;
                    max_off = max_off.max(off_mm);
                    asym.push([
                        work_box.min[0] + x as u32,
                        work_box.min[1] + y as u32,
                        work_box.min[2] + z as u32,
                    ]);
                }
            }
        }
    }

    let mut items = Vec::new();
    if !asym.is_empty() && limit > 0 {
        let sel_name = "scan.asymmetry.1".to_string();
        save_scan_selection(ws, branch, rev, &sel_name, &asym)?;
        let (bb, c, wc) = coords_stats(&asym, manifest);
        items.push(ScanItem {
            n: 1,
            kind: "asymmetry".into(),
            selection: Some(sel_name.clone()),
            count: asym.len() as u64,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics: json!({
                "asymmetric_voxels": asym.len(),
                "mean_offset_mm": sum_off / asym.len().max(1) as f64,
                "max_offset_mm": max_off,
                "symmetry_dice": plane.symmetry_dice,
            }),
            next: Some(format!(
                "maskctl straighten --selection {sel_name} --symmetry-plane"
            )),
        });
    }

    Ok(ScanResult {
        kind: "asymmetry".into(),
        revision: rev,
        total_found: items.len(),
        returned: items.len(),
        items,
        summary: json!({
            "plane": plane,
            "asymmetric_voxels": asym.len(),
        }),
    })
}
