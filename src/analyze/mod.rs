//! Unified `scan` diagnostics: defect detectors, symmetry plane, revision diff, and QA reports.

pub mod diff;
pub mod jumps;
pub mod necks;
pub mod openings;
pub mod path;
pub mod report;
pub mod spots;
pub mod symmetry;
pub mod unwalled;

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::{Value, json};

use crate::error::Result;
use crate::geometry::VoxelBox;
use crate::math::edt::{edt_3d_sq, sdf_3d};
use crate::math::sdf::estimate_thickness_3d;
use crate::math::topology::{
    connected_components_3d, detect_spurs_and_pinches, enclosed_cavities_3d,
};
use crate::selection::{SelectMode, SelectOp, SelectStep, Selection, label_bbox, save_selection};
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

#[derive(Clone, Debug, Serialize)]
pub struct ScanItem {
    pub n: usize,
    pub kind: String,
    pub selection: Option<String>,
    pub count: u64,
    pub centroid: [f64; 3],
    pub world_centroid: [f64; 3],
    pub bbox: VoxelBox,
    pub metrics: Value,
    pub next: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ScanResult {
    pub kind: String,
    pub revision: u64,
    pub total_found: usize,
    pub returned: usize,
    pub items: Vec<ScanItem>,
    pub summary: Value,
}

fn coords_stats(
    coords: &[[u32; 3]],
    manifest: &RevisionManifest,
) -> (VoxelBox, [f64; 3], [f64; 3]) {
    let mut lo = [u32::MAX; 3];
    let mut hi = [0u32; 3];
    let mut sum = [0.0f64; 3];
    for p in coords {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
            sum[a] += f64::from(p[a]);
        }
    }
    let n = coords.len().max(1) as f64;
    let c = [sum[0] / n, sum[1] / n, sum[2] / n];
    let wc = manifest.geometry.voxel_to_world(c);
    (VoxelBox { min: lo, max: hi }, c, wc)
}

pub fn save_scan_selection(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    name: &str,
    coords: &[[u32; 3]],
) -> Result<()> {
    let step = SelectStep {
        mode: SelectMode::Replace,
        op: SelectOp::Found,
        surface_depth: None,
        thin_max_mm: None,
        facing: None,
        dilate_vox: 0,
        erode_vox: 0,
        filter_labels: Vec::new(),
        intensity: None,
    };
    let sel = Selection::from_coords(
        name.to_string(),
        false,
        Some(branch.to_string()),
        rev,
        coords,
        vec![step],
    );
    save_selection(ws, branch, &sel)
}

/// Scan for disconnected islands per label (debris ranked first).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn scan_islands(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    min_voxels_debris: Option<u64>,
    limit: usize,
) -> Result<ScanResult> {
    let stats = manifest.label_stats(&ws.objects_dir())?;
    let target_labels: Vec<u16> = match labels {
        Some(ls) => ls.to_vec(),
        None => stats.keys().copied().collect(),
    };

    let mut raw_items: Vec<(u8, u64, u16, bool, Vec<[u32; 3]>)> = Vec::new();
    let mut total_components = 0usize;
    let mut total_debris = 0usize;

    for lbl in target_labels {
        let Some((_total_vox, lbox)) = stats.get(&lbl).copied() else {
            continue;
        };
        let work_box = match roi_box {
            Some(rb) => match rb.intersect(lbox) {
                Some(b) => b,
                None => continue,
            },
            None => lbox,
        };
        let roi = manifest.load_roi(&ws.objects_dir(), work_box)?;
        let fg: Vec<bool> = roi.data.iter().map(|&v| v == lbl).collect();
        let sz = roi.size();
        let (cc, sizes) = connected_components_3d(&fg, sz, false);
        total_components += sizes.len();
        let largest = sizes.iter().copied().max().unwrap_or(0);
        let debris_thresh = min_voxels_debris.unwrap_or_else(|| (largest / 100).max(1));

        let mut groups: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
        for z in 0..sz[2] {
            for y in 0..sz[1] {
                for x in 0..sz[0] {
                    let cid = cc[x + sz[0] * (y + sz[1] * z)];
                    if cid != 0 {
                        groups.entry(cid).or_default().push([
                            work_box.min[0] + x as u32,
                            work_box.min[1] + y as u32,
                            work_box.min[2] + z as u32,
                        ]);
                    }
                }
            }
        }
        for (cid, coords) in groups {
            let cnt = sizes[(cid - 1) as usize];
            let is_debris = sizes.len() > 1 && cnt < largest && cnt <= debris_thresh;
            if is_debris {
                total_debris += 1;
            }
            // Rank debris first (largest first so detached pieces is immediately visible),
            // then main bodies (largest first).
            let tier = if is_debris { 0 } else { 1 };
            let sort_key = u64::MAX - cnt;
            raw_items.push((tier, sort_key, lbl, is_debris, coords));
        }
    }

    raw_items.sort_by_key(|x| (x.0, x.1));
    let total_found = raw_items.len();
    let vox_vol = manifest.geometry.voxel_volume_mm3();
    let mut items = Vec::new();
    for (idx, (_, _, lbl, is_debris, coords)) in raw_items.into_iter().take(limit).enumerate() {
        let n = idx + 1;
        let sel_name = format!("scan.islands.{n}");
        save_scan_selection(ws, branch, rev, &sel_name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        let lbl_name = ws.label_name(lbl);
        let next = if is_debris {
            Some(format!(
                "maskctl clean --label {lbl_name} --drop-islands --min-voxels {}",
                coords.len() + 1
            ))
        } else {
            None
        };
        items.push(ScanItem {
            n,
            kind: "islands".into(),
            selection: Some(sel_name),
            count: coords.len() as u64,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics: json!({
                "label": lbl,
                "label_name": lbl_name,
                "volume_mm3": coords.len() as f64 * vox_vol,
                "debris": is_debris,
            }),
            next,
        });
    }

    Ok(ScanResult {
        kind: "islands".into(),
        revision: rev,
        total_found,
        returned: items.len(),
        items,
        summary: json!({
            "total_components": total_components,
            "debris_components": total_debris,
        }),
    })
}

/// Scan for enclosed background cavities inside target label(s) or all foreground.
pub fn scan_cavities(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    limit: usize,
) -> Result<ScanResult> {
    let work_box = roi_box
        .or_else(|| match labels {
            Some(ls) => label_bbox(manifest, ls),
            None => manifest.foreground_bbox(),
        })
        .unwrap_or_else(|| VoxelBox::full(manifest.geometry.dimensions));
    let padded = work_box.padded(1, manifest.geometry.dimensions);
    let roi = manifest.load_roi(&ws.objects_dir(), padded)?;
    let sz = roi.size();
    let fg: Vec<bool> = match labels {
        Some(ls) => roi.data.iter().map(|v| ls.contains(v)).collect(),
        None => roi.data.iter().map(|&v| v != 0).collect(),
    };
    let cav = enclosed_cavities_3d(&fg, sz);
    let (cc, sizes) = connected_components_3d(&cav, sz, false);

    let mut groups: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
    for z in 0..sz[2] {
        for y in 0..sz[1] {
            for x in 0..sz[0] {
                let cid = cc[x + sz[0] * (y + sz[1] * z)];
                if cid != 0 {
                    groups.entry(cid).or_default().push([
                        padded.min[0] + x as u32,
                        padded.min[1] + y as u32,
                        padded.min[2] + z as u32,
                    ]);
                }
            }
        }
    }
    let mut ranked: Vec<(u64, Vec<[u32; 3]>)> = groups
        .into_iter()
        .map(|(cid, coords)| (sizes[(cid - 1) as usize], coords))
        .collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.0));

    let total_found = ranked.len();
    let total_vox: u64 = ranked.iter().map(|(c, _)| *c).sum();
    let vox_vol = manifest.geometry.voxel_volume_mm3();
    let [sx, sy, sz_len] = sz;
    let mut items = Vec::new();
    for (idx, (cnt, coords)) in ranked.into_iter().take(limit).enumerate() {
        let n = idx + 1;
        let sel_name = format!("scan.cavities.{n}");
        save_scan_selection(ws, branch, rev, &sel_name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        // Identify surrounding label from an adjacent foreground voxel of the cavity.
        let host_label = coords
            .first()
            .and_then(|&[gx, gy, gz]| {
                let lx = (gx - padded.min[0]) as usize;
                let ly = (gy - padded.min[1]) as usize;
                let lz = (gz - padded.min[2]) as usize;
                for (nx1, ny1, nz1) in [
                    (lx.wrapping_sub(1), ly, lz),
                    (lx + 1, ly, lz),
                    (lx, ly.wrapping_sub(1), lz),
                    (lx, ly + 1, lz),
                    (lx, ly, lz.wrapping_sub(1)),
                    (lx, ly, lz + 1),
                ] {
                    if nx1 < sx && ny1 < sy && nz1 < sz_len {
                        let v = roi.get_local(nx1, ny1, nz1);
                        if v != 0 {
                            return Some(v);
                        }
                    }
                }
                None
            })
            .or_else(|| labels.and_then(|ls| ls.first().copied()))
            .unwrap_or(0);
        items.push(ScanItem {
            n,
            kind: "cavities".into(),
            selection: Some(sel_name.clone()),
            count: cnt,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics: json!({
                "label": host_label,
                "label_name": ws.label_name(host_label),
                "voxels": cnt,
                "volume_mm3": cnt as f64 * vox_vol,
            }),
            next: Some(format!(
                "maskctl clean --selection {sel_name} --fill-cavities"
            )),
        });
    }

    Ok(ScanResult {
        kind: "cavities".into(),
        revision: rev,
        total_found,
        returned: items.len(),
        items,
        summary: json!({
            "cavity_count": total_found,
            "total_cavity_voxels": total_vox,
            "total_cavity_mm3": total_vox as f64 * vox_vol,
        }),
    })
}

/// Scan for thin walls (`< min_mm`).
#[allow(clippy::too_many_arguments)]
pub fn scan_thin(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    min_mm: f64,
    limit: usize,
) -> Result<ScanResult> {
    let work_box = roi_box
        .or_else(|| match labels {
            Some(ls) => label_bbox(manifest, ls),
            None => manifest.foreground_bbox(),
        })
        .unwrap_or_else(|| VoxelBox::full(manifest.geometry.dimensions));
    let padded = work_box.padded(4, manifest.geometry.dimensions);
    let roi = manifest.load_roi(&ws.objects_dir(), padded)?;
    let sz = roi.size();
    let fg: Vec<bool> = match labels {
        Some(ls) => roi.data.iter().map(|v| ls.contains(v)).collect(),
        None => roi.data.iter().map(|&v| v != 0).collect(),
    };
    let sp = [
        manifest.geometry.spacing[0] as f32,
        manifest.geometry.spacing[1] as f32,
        manifest.geometry.spacing[2] as f32,
    ];
    let phi = sdf_3d(&fg, sz, sp);
    let thick = estimate_thickness_3d(&fg, &phi, sz, sp, min_mm as f32 + 2.0);
    let thin_mask: Vec<bool> = (0..fg.len())
        .map(|i| fg[i] && thick[i] < min_mm as f32)
        .collect();
    let (cc, _) = connected_components_3d(&thin_mask, sz, true);

    let mut groups: BTreeMap<u32, (Vec<[u32; 3]>, f32, f64)> = BTreeMap::new();
    for z in 0..sz[2] {
        let gz = padded.min[2] + z as u32;
        if gz < work_box.min[2] || gz > work_box.max[2] {
            continue;
        }
        for y in 0..sz[1] {
            let gy = padded.min[1] + y as u32;
            if gy < work_box.min[1] || gy > work_box.max[1] {
                continue;
            }
            for x in 0..sz[0] {
                let gx = padded.min[0] + x as u32;
                if gx < work_box.min[0] || gx > work_box.max[0] {
                    continue;
                }
                let i = x + sz[0] * (y + sz[1] * z);
                let cid = cc[i];
                if cid != 0 {
                    let t = thick[i];
                    groups
                        .entry(cid)
                        .and_modify(|(v, mn, sum)| {
                            v.push([gx, gy, gz]);
                            *mn = mn.min(t);
                            *sum += f64::from(t);
                        })
                        .or_insert_with(|| (vec![[gx, gy, gz]], t, f64::from(t)));
                }
            }
        }
    }

    let mut ranked: Vec<_> = groups.into_values().collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
    let total_found = ranked.len();
    let total_vox: usize = ranked.iter().map(|x| x.0.len()).sum();

    let mut items = Vec::new();
    for (idx, (coords, min_t, sum_t)) in ranked.into_iter().take(limit).enumerate() {
        let n = idx + 1;
        let sel_name = format!("scan.thin.{n}");
        save_scan_selection(ws, branch, rev, &sel_name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        let mean_t = sum_t / coords.len().max(1) as f64;
        items.push(ScanItem {
            n,
            kind: "thin".into(),
            selection: Some(sel_name.clone()),
            count: coords.len() as u64,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics: json!({
                "min_thickness_mm": min_t,
                "mean_thickness_mm": mean_t,
            }),
            next: Some(format!(
                "maskctl slice --ortho --selection {sel_name} --grid"
            )),
        });
    }

    Ok(ScanResult {
        kind: "thin".into(),
        revision: rev,
        total_found,
        returned: items.len(),
        items,
        summary: json!({
            "threshold_mm": min_mm,
            "thin_clusters": total_found,
            "thin_voxels": total_vox,
        }),
    })
}

/// Scan for 1-voxel spurs/pimples and diagonal non-manifold pinches.
pub fn scan_spikes(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    limit: usize,
) -> Result<ScanResult> {
    let work_box = roi_box
        .or_else(|| match labels {
            Some(ls) => label_bbox(manifest, ls),
            None => manifest.foreground_bbox(),
        })
        .unwrap_or_else(|| VoxelBox::full(manifest.geometry.dimensions));
    let roi = manifest.load_roi(&ws.objects_dir(), work_box)?;
    let sz = roi.size();
    let fg: Vec<bool> = match labels {
        Some(ls) => roi.data.iter().map(|v| ls.contains(v)).collect(),
        None => roi.data.iter().map(|&v| v != 0).collect(),
    };
    let (spurs, pinches) = detect_spurs_and_pinches(&fg, sz);
    let mut bad = vec![false; fg.len()];
    for &i in &spurs {
        bad[i] = true;
    }
    for &i in &pinches {
        bad[i] = true;
    }
    let (cc, _) = connected_components_3d(&bad, sz, true);
    let mut groups: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new();
    for z in 0..sz[2] {
        for y in 0..sz[1] {
            for x in 0..sz[0] {
                let cid = cc[x + sz[0] * (y + sz[1] * z)];
                if cid != 0 {
                    groups.entry(cid).or_default().push([
                        work_box.min[0] + x as u32,
                        work_box.min[1] + y as u32,
                        work_box.min[2] + z as u32,
                    ]);
                }
            }
        }
    }
    let mut ranked: Vec<Vec<[u32; 3]>> = groups.into_values().collect();
    ranked.sort_by_key(|v| std::cmp::Reverse(v.len()));
    let total_found = ranked.len();

    let mut items = Vec::new();
    for (idx, coords) in ranked.into_iter().take(limit).enumerate() {
        let n = idx + 1;
        let sel_name = format!("scan.spikes.{n}");
        save_scan_selection(ws, branch, rev, &sel_name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        items.push(ScanItem {
            n,
            kind: "spikes".into(),
            selection: Some(sel_name.clone()),
            count: coords.len() as u64,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics: json!({ "voxels": coords.len() }),
            next: Some(format!(
                "maskctl clean --selection {sel_name} --despeckle --fix-pinches"
            )),
        });
    }

    Ok(ScanResult {
        kind: "spikes".into(),
        revision: rev,
        total_found,
        returned: items.len(),
        items,
        summary: json!({
            "spur_voxels": spurs.len(),
            "pinch_voxels": pinches.len(),
            "clusters": total_found,
        }),
    })
}

/// Scan pairwise touching contacts between labels.
pub fn scan_contacts(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    roi_box: Option<VoxelBox>,
    limit: usize,
) -> Result<ScanResult> {
    let stats = manifest.label_stats(&ws.objects_dir())?;
    let lbls: Vec<u16> = stats.keys().copied().collect();
    let dims = manifest.geometry.dimensions;
    let mut pairs: Vec<(u16, u16, Vec<[u32; 3]>)> = Vec::new();

    for i in 0..lbls.len() {
        for j in (i + 1)..lbls.len() {
            let la = lbls[i];
            let lb = lbls[j];
            let ba = stats[&la].1.padded(1, dims);
            let bb = stats[&lb].1.padded(1, dims);
            let Some(mut inter) = ba.intersect(bb) else {
                continue;
            };
            if let Some(rb) = roi_box {
                let Some(cl) = inter.intersect(rb) else {
                    continue;
                };
                inter = cl;
            }
            let roi = manifest.load_roi(&ws.objects_dir(), inter)?;
            let sz = roi.size();
            let ma: Vec<bool> = roi.data.iter().map(|&v| v == la).collect();
            let mb: Vec<bool> = roi.data.iter().map(|&v| v == lb).collect();
            let db = edt_3d_sq(&mb, sz, [1.0, 1.0, 1.0]);
            let mut coords = Vec::new();
            for z in 0..sz[2] {
                for y in 0..sz[1] {
                    for x in 0..sz[0] {
                        let k = x + sz[0] * (y + sz[1] * z);
                        if ma[k] && db[k] <= 1.01 {
                            coords.push([
                                inter.min[0] + x as u32,
                                inter.min[1] + y as u32,
                                inter.min[2] + z as u32,
                            ]);
                        }
                    }
                }
            }
            if !coords.is_empty() {
                pairs.push((la, lb, coords));
            }
        }
    }
    pairs.sort_by_key(|p| std::cmp::Reverse(p.2.len()));
    let total_found = pairs.len();
    let mut items = Vec::new();
    for (idx, (la, lb, coords)) in pairs.into_iter().take(limit).enumerate() {
        let n = idx + 1;
        let sel_name = format!("scan.contacts.{n}");
        save_scan_selection(ws, branch, rev, &sel_name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        let na = ws.label_name(la);
        let nb = ws.label_name(lb);
        items.push(ScanItem {
            n,
            kind: "contacts".into(),
            selection: Some(sel_name.clone()),
            count: coords.len() as u64,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics: json!({
                "label_a": la,
                "label_a_name": na,
                "label_b": lb,
                "label_b_name": nb,
                "contact_voxels": coords.len(),
            }),
            next: Some(format!(
                "maskctl slice --ortho --selection {sel_name} --labels {na},{nb}"
            )),
        });
    }

    Ok(ScanResult {
        kind: "contacts".into(),
        revision: rev,
        total_found,
        returned: items.len(),
        items,
        summary: json!({ "touching_label_pairs": total_found }),
    })
}
