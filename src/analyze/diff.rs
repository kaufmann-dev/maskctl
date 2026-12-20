//! Revision comparison: per-label voxel deltas, Dice/IoU, and surface shift distribution (mm).

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::Serialize;

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::math::edt::edt_3d_sq;
use crate::store::chunk::CHUNK_SIZE;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

#[derive(Clone, Debug, Serialize)]
pub struct LabelDiff {
    pub label: u16,
    pub name: String,
    pub count_a: u64,
    pub count_b: u64,
    pub delta: i64,
    pub added: u64,
    pub removed: u64,
    pub dice: f64,
    pub iou: f64,
    pub volume_delta_mm3: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RevisionDiff {
    pub rev_a: u64,
    pub rev_b: u64,
    pub changed_chunks: usize,
    pub changed_voxels: u64,
    pub added: u64,
    pub removed: u64,
    pub relabeled: u64,
    pub changed_bbox: Option<VoxelBox>,
    pub max_surface_shift_mm: f64,
    pub p95_surface_shift_mm: f64,
    pub mean_surface_shift_mm: f64,
    pub per_label: Vec<LabelDiff>,
}

pub fn diff_revisions(
    ws: &Workspace,
    rev_a: u64,
    rev_b: u64,
    filter_label: Option<u16>,
) -> Result<RevisionDiff> {
    let ma = ws.manifest(rev_a)?;
    let mb = ws.manifest(rev_b)?;
    if ma.geometry.dimensions != mb.geometry.dimensions {
        return Err(MaskctlError::usage(format!(
            "revisions {rev_a} and {rev_b} have different grid dimensions ({:?} vs {:?})",
            ma.geometry.dimensions, mb.geometry.dimensions
        )));
    }
    let objects_dir = ws.objects_dir();
    let stats_a = ma.label_stats(&objects_dir)?;
    let stats_b = mb.label_stats(&objects_dir)?;

    struct ChunkDiff {
        changed: u64,
        added: u64,
        removed: u64,
        relabeled: u64,
        bbox: Option<VoxelBox>,
        per_lbl: BTreeMap<u16, (u64, u64)>, // (added, removed)
    }

    let per_chunk: Result<Vec<Option<ChunkDiff>>> = (0..ma.chunks.len())
        .into_par_iter()
        .map(|cidx| {
            if ma.chunks[cidx].eq_content(&mb.chunks[cidx]) {
                return Ok(None);
            }
            let ca = ma.load_chunk(&objects_dir, cidx)?;
            let cb = mb.load_chunk(&objects_dir, cidx)?;
            let [cx, cy, cz] = ma.chunk_coords(cidx);
            let [vx, vy, vz] = ma.valid_chunk_size(cx, cy, cz);
            let x0 = cx * CHUNK_SIZE as u32;
            let y0 = cy * CHUNK_SIZE as u32;
            let z0 = cz * CHUNK_SIZE as u32;

            let mut changed = 0u64;
            let mut added = 0u64;
            let mut removed = 0u64;
            let mut relabeled = 0u64;
            let mut lo = [u32::MAX; 3];
            let mut hi = [0u32; 3];
            let mut per_lbl: BTreeMap<u16, (u64, u64)> = BTreeMap::new();

            for lz in 0..vz {
                for ly in 0..vy {
                    for lx in 0..vx {
                        let mut va = ca.get(lx, ly, lz);
                        let mut vb = cb.get(lx, ly, lz);
                        if let Some(fl) = filter_label {
                            if va != fl {
                                va = 0;
                            }
                            if vb != fl {
                                vb = 0;
                            }
                        }
                        if va != vb {
                            changed += 1;
                            if va == 0 {
                                added += 1;
                            } else if vb == 0 {
                                removed += 1;
                            } else {
                                relabeled += 1;
                            }
                            if va != 0 {
                                per_lbl.entry(va).or_default().1 += 1;
                            }
                            if vb != 0 {
                                per_lbl.entry(vb).or_default().0 += 1;
                            }
                            let p = [x0 + lx as u32, y0 + ly as u32, z0 + lz as u32];
                            for a in 0..3 {
                                lo[a] = lo[a].min(p[a]);
                                hi[a] = hi[a].max(p[a]);
                            }
                        }
                    }
                }
            }
            if changed == 0 {
                return Ok(None);
            }
            Ok(Some(ChunkDiff {
                changed,
                added,
                removed,
                relabeled,
                bbox: Some(VoxelBox { min: lo, max: hi }),
                per_lbl,
            }))
        })
        .collect();

    let mut changed_chunks = 0usize;
    let mut changed_voxels = 0u64;
    let mut added = 0u64;
    let mut removed = 0u64;
    let mut relabeled = 0u64;
    let mut changed_bbox: Option<VoxelBox> = None;
    let mut lbl_changes: BTreeMap<u16, (u64, u64)> = BTreeMap::new();

    for c in per_chunk?.into_iter().flatten() {
        changed_chunks += 1;
        changed_voxels += c.changed;
        added += c.added;
        removed += c.removed;
        relabeled += c.relabeled;
        if let Some(bb) = c.bbox {
            changed_bbox = Some(match changed_bbox {
                None => bb,
                Some(prev) => prev.union(bb),
            });
        }
        for (l, (a, r)) in c.per_lbl {
            let e = lbl_changes.entry(l).or_default();
            e.0 += a;
            e.1 += r;
        }
    }

    let mut all_labels: Vec<u16> = stats_a.keys().chain(stats_b.keys()).copied().collect();
    all_labels.sort_unstable();
    all_labels.dedup();
    if let Some(fl) = filter_label {
        all_labels.retain(|&l| l == fl);
    }

    let vox_vol = ma.geometry.voxel_volume_mm3();
    let mut per_label = Vec::new();
    for l in all_labels {
        let ca = stats_a.get(&l).map(|x| x.0).unwrap_or(0);
        let cb = stats_b.get(&l).map(|x| x.0).unwrap_or(0);
        let (la, lr) = lbl_changes.get(&l).copied().unwrap_or((0, 0));
        let inter = ca.saturating_sub(lr);
        let union = ca + la;
        let dice = if ca + cb == 0 {
            1.0
        } else {
            (2.0 * inter as f64) / (ca + cb) as f64
        };
        let iou = if union == 0 {
            1.0
        } else {
            inter as f64 / union as f64
        };
        per_label.push(LabelDiff {
            label: l,
            name: ws.label_name(l),
            count_a: ca,
            count_b: cb,
            delta: cb as i64 - ca as i64,
            added: la,
            removed: lr,
            dice,
            iou,
            volume_delta_mm3: (cb as i64 - ca as i64) as f64 * vox_vol,
        });
    }

    let (max_shift, p95_shift, mean_shift) = if let Some(bb) = changed_bbox {
        surface_shift_stats(&ma, &mb, &objects_dir, bb, filter_label)?
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok(RevisionDiff {
        rev_a,
        rev_b,
        changed_chunks,
        changed_voxels,
        added,
        removed,
        relabeled,
        changed_bbox,
        max_surface_shift_mm: max_shift,
        p95_surface_shift_mm: p95_shift,
        mean_surface_shift_mm: mean_shift,
        per_label,
    })
}

pub fn surface_shift_stats(
    ma: &RevisionManifest,
    mb: &RevisionManifest,
    objects_dir: &std::path::Path,
    changed_bbox: VoxelBox,
    filter_label: Option<u16>,
) -> Result<(f64, f64, f64)> {
    let padded = changed_bbox.padded(8, ma.geometry.dimensions);
    let ra = ma.load_roi(objects_dir, padded)?;
    let rb = mb.load_roi(objects_dir, padded)?;
    let sz = ra.size();
    let sp = [
        ma.geometry.spacing[0] as f32,
        ma.geometry.spacing[1] as f32,
        ma.geometry.spacing[2] as f32,
    ];
    let fa: Vec<bool> = match filter_label {
        Some(l) => ra.data.iter().map(|&v| v == l).collect(),
        None => ra.data.iter().map(|&v| v != 0).collect(),
    };
    let fb: Vec<bool> = match filter_label {
        Some(l) => rb.data.iter().map(|&v| v == l).collect(),
        None => rb.data.iter().map(|&v| v != 0).collect(),
    };
    let da = edt_3d_sq(&fa, sz, sp);
    let db = edt_3d_sq(&fb, sz, sp);
    let mut dists = Vec::new();
    for i in 0..fa.len() {
        if fb[i] && !fa[i] {
            dists.push(da[i].sqrt());
        } else if fa[i] && !fb[i] {
            dists.push(db[i].sqrt());
        }
    }
    if dists.is_empty() {
        return Ok((0.0, 0.0, 0.0));
    }
    dists.sort_by(|a, b| a.total_cmp(b));
    let max_d = f64::from(*dists.last().unwrap());
    let p95 = f64::from(dists[((dists.len() - 1) as f64 * 0.95).round() as usize]);
    let mean = dists.iter().map(|&v| f64::from(v)).sum::<f64>() / dists.len() as f64;
    Ok((max_d, p95, mean))
}
