//! Smooth multi-label SDF resampling to a new isotropic voxel spacing (`maskctl resample`).

use std::collections::BTreeMap;
use std::time::Instant;

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::codecs::VoxelBuffer;
use crate::error::{MaskctlError, Result};
use crate::geometry::{Matrix4, VolumeGeometry};
use crate::math::edt::sdf_3d;
use crate::math::sdf::sample_trilinear;
use crate::store::manifest::{ChangeStats, RevisionManifest};
use crate::store::workspace::Workspace;

pub fn resample_volume(
    ws: &Workspace,
    branch: &str,
    spacing_mm: f64,
    preview: bool,
) -> Result<Value> {
    if !spacing_mm.is_finite() || spacing_mm <= 0.02 || spacing_mm > 20.0 {
        return Err(MaskctlError::usage(
            "--spacing-mm must be between 0.02 and 20.0 mm",
        ));
    }
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let old_g = &man.geometry;
    let old_d = old_g.dimensions;

    let new_d = [
        ((f64::from(old_d[0]) * old_g.spacing[0]) / spacing_mm)
            .round()
            .max(2.0) as u32,
        ((f64::from(old_d[1]) * old_g.spacing[1]) / spacing_mm)
            .round()
            .max(2.0) as u32,
        ((f64::from(old_d[2]) * old_g.spacing[2]) / spacing_mm)
            .round()
            .max(2.0) as u32,
    ];
    let total_new = u64::from(new_d[0]) * u64::from(new_d[1]) * u64::from(new_d[2]);
    if total_new > 1_200_000_000 {
        return Err(MaskctlError::rejected(
            "volume_too_large",
            format!(
                "resampling to {spacing_mm} mm would create {new_d:?} ({total_new} voxels), exceeding safety cap"
            ),
            json!({ "new_dims": new_d, "voxels": total_new }),
        ));
    }

    // Scale basis columns of index_to_world to new isotropic spacing, keeping exact corner origin.
    let mut new_m: Matrix4 = old_g.index_to_world;
    for (c, &sp_c) in old_g.spacing.iter().enumerate() {
        let scale = spacing_mm / sp_c;
        for row in new_m.iter_mut().take(3) {
            row[c] *= scale;
        }
    }
    let new_geom = VolumeGeometry::new(new_d, new_m, old_g.units.clone())?;

    if preview {
        return Ok(json!({
            "preview": true,
            "old_dims": old_d,
            "old_spacing_mm": old_g.spacing,
            "new_dims": new_d,
            "new_spacing_mm": new_geom.spacing,
            "new_voxels": total_new,
        }));
    }

    let label_stats = man.label_stats(&ws.objects_dir())?;
    let nx_new = new_d[0] as usize;
    let ny_new = new_d[1] as usize;
    let nz_new = new_d[2] as usize;
    let mut best_phi = vec![f32::INFINITY; nx_new * ny_new * nz_new];
    let mut best_lbl = vec![0u16; nx_new * ny_new * nz_new];
    let old_sp = [
        old_g.spacing[0] as f32,
        old_g.spacing[1] as f32,
        old_g.spacing[2] as f32,
    ];
    let ratio = [
        spacing_mm / old_g.spacing[0],
        spacing_mm / old_g.spacing[1],
        spacing_mm / old_g.spacing[2],
    ];

    for (&lbl, &(_, bb)) in &label_stats {
        let padded = bb.padded(3, old_d);
        let roi = man.load_roi(&ws.objects_dir(), padded)?;
        let sz = roi.size();
        let fg: Vec<bool> = roi.data.iter().map(|&v| v == lbl).collect();
        let phi = sdf_3d(&fg, sz, old_sp);

        // New-grid bounding box overlapping this label's padded ROI.
        let x0 = ((f64::from(padded.min[0]) / ratio[0]).floor().max(0.0) as usize).min(nx_new - 1);
        let y0 = ((f64::from(padded.min[1]) / ratio[1]).floor().max(0.0) as usize).min(ny_new - 1);
        let z0 = ((f64::from(padded.min[2]) / ratio[2]).floor().max(0.0) as usize).min(nz_new - 1);
        let x1 = ((f64::from(padded.max[0]) / ratio[0]).ceil() as usize).min(nx_new - 1);
        let y1 = ((f64::from(padded.max[1]) / ratio[1]).ceil() as usize).min(ny_new - 1);
        let z1 = ((f64::from(padded.max[2]) / ratio[2]).ceil() as usize).min(nz_new - 1);

        let updates: Vec<(usize, f32)> = (z0..=z1)
            .into_par_iter()
            .flat_map_iter(|nz_i| {
                let mut local = Vec::new();
                let oz = nz_i as f64 * ratio[2] - f64::from(padded.min[2]);
                if oz < 0.0 || oz > (sz[2] - 1) as f64 {
                    return local;
                }
                for ny_i in y0..=y1 {
                    let oy = ny_i as f64 * ratio[1] - f64::from(padded.min[1]);
                    if oy < 0.0 || oy > (sz[1] - 1) as f64 {
                        continue;
                    }
                    for nx_i in x0..=x1 {
                        let ox = nx_i as f64 * ratio[0] - f64::from(padded.min[0]);
                        if ox < 0.0 || ox > (sz[0] - 1) as f64 {
                            continue;
                        }
                        let val = sample_trilinear(&phi, sz, ox as f32, oy as f32, oz as f32);
                        if val <= 0.0 {
                            local.push((nx_i + nx_new * (ny_i + ny_new * nz_i), val));
                        }
                    }
                }
                local
            })
            .collect();

        for (idx, val) in updates {
            if val < best_phi[idx] {
                best_phi[idx] = val;
                best_lbl[idx] = lbl;
            }
        }
    }

    let max_l = best_lbl.iter().copied().max().unwrap_or(0);
    let buf = if max_l <= 255 {
        VoxelBuffer::U8(best_lbl.into_iter().map(|v| v as u8).collect())
    } else {
        VoxelBuffer::U16(best_lbl)
    };
    let next_man = RevisionManifest::from_voxel_buffer(&ws.objects_dir(), new_geom.clone(), &buf)?;
    let next_stats = ChangeStats {
        changed_chunks: next_man.chunks.len(),
        changed_voxels: total_new,
        added: 0,
        removed: 0,
        relabeled: 0,
        changed_bbox: next_man.foreground_bbox(),
        label_deltas: BTreeMap::new(),
        touched_labels: label_stats.keys().copied().collect(),
        held_back: None,
    };
    let meta = ws.commit_manifest(
        branch,
        head,
        &[],
        &next_man,
        &next_stats,
        "resample",
        json!({ "spacing_mm": spacing_mm }),
        format!("resample to {spacing_mm:.3}mm ({new_d:?})"),
        json!({ "old_dims": old_d, "new_dims": new_d }),
    )?;

    Ok(json!({
        "revision": meta.rev,
        "parent_rev": head,
        "old_dims": old_d,
        "old_spacing_mm": old_g.spacing,
        "new_dims": new_d,
        "new_spacing_mm": new_geom.spacing,
        "seconds": started.elapsed().as_secs_f64(),
    }))
}
