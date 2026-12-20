//! Quantization-free multi-step continuous `f32` SDF pipeline (`maskctl pipeline`).
//!
//! Chains `smooth`, `destep`, `sharpen`, `straighten`, `warp`, `offset`, and CSG primitives in
//! continuous float32 SDF space and quantizes back to discrete voxels only ONCE at the end!

use std::time::Instant;

use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::analyze::symmetry::estimate_symmetry_plane;
use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::math::edt::sdf_3d;
use crate::ops::destep::{DestepParams, destep_sdf};
use crate::ops::harness::{
    EditOptions, check_structural_guards, finalize_edit, merge_binary_edit, resolve_edit_scope,
};
use crate::ops::sharpen::{SharpenMode, SharpenParams, sharpen_sdf};
use crate::ops::smooth::{SmoothMethod, SmoothParams, smooth_sdf};
use crate::ops::straighten::{
    StraightenMode, StraightenParams, WarpHandle, fit_plane_pca, mirror_sdf_plane, straighten_sdf,
    warp_sdf_rbf,
};
use crate::store::workspace::Workspace;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case")]
pub enum PipelineStep {
    Smooth {
        #[serde(default = "d_taubin")]
        method: SmoothMethod,
        #[serde(default = "d_08")]
        sigma_mm: f32,
        #[serde(default = "d_3")]
        iterations: usize,
        #[serde(default = "d_10")]
        max_shift_mm: f32,
        #[serde(default = "d_10")]
        min_thickness_mm: f32,
    },
    Destep {
        #[serde(default = "d_z")]
        axis: usize,
        #[serde(default = "d_20")]
        sigma_axis: f32,
        #[serde(default = "d_075")]
        sigma_ortho: f32,
        #[serde(default = "d_2")]
        iterations: usize,
        #[serde(default = "d_10")]
        max_shift_mm: f32,
        #[serde(default = "d_true")]
        protect_features: bool,
        #[serde(default = "d_14")]
        min_thickness_mm: f32,
    },
    Sharpen {
        #[serde(default = "d_unsharp")]
        mode: SharpenMode,
        #[serde(default = "d_12")]
        radius_mm: f32,
        #[serde(default = "d_14")]
        strength: f32,
        #[serde(default = "d_14")]
        crevice_boost: f32,
        #[serde(default = "d_10")]
        ridge_boost: f32,
        #[serde(default = "d_08")]
        max_shift_mm: f32,
    },
    Straighten {
        #[serde(default)]
        origin: Option<[f64; 3]>,
        #[serde(default)]
        normal: Option<[f64; 3]>,
        #[serde(default)]
        symmetry_plane: bool,
        #[serde(default = "d_shift")]
        mode: StraightenMode,
        #[serde(default = "d_10")]
        strength: f32,
        #[serde(default = "d_30")]
        feather_mm: f32,
        #[serde(default = "d_12")]
        thickness_mm: f32,
    },
    Warp {
        handles: Vec<WarpHandle>,
    },
    Mirror {
        #[serde(default = "d_true")]
        copy_positive_to_negative: bool,
        #[serde(default = "d_20_f64")]
        blend_vox: f64,
    },
    /// Constant signed distance offset in mm (negative dilates, positive erodes).
    Offset {
        delta_mm: f32,
    },
    /// Subtract a sphere (mm radius, voxel center) smoothly from the SDF.
    SubtractSphere {
        center: [f64; 3],
        radius_mm: f32,
    },
}

fn d_taubin() -> SmoothMethod {
    SmoothMethod::Taubin
}
fn d_unsharp() -> SharpenMode {
    SharpenMode::Unsharp
}
fn d_shift() -> StraightenMode {
    StraightenMode::Shift
}
fn d_075() -> f32 {
    0.75
}
fn d_08() -> f32 {
    0.8
}
fn d_10() -> f32 {
    1.0
}
fn d_12() -> f32 {
    1.2
}
fn d_14() -> f32 {
    1.4
}
fn d_20() -> f32 {
    2.0
}
fn d_20_f64() -> f64 {
    2.0
}
fn d_30() -> f32 {
    3.0
}
fn d_2() -> usize {
    2
}
fn d_3() -> usize {
    3
}
fn d_z() -> usize {
    2
}
fn d_true() -> bool {
    true
}

#[allow(clippy::too_many_arguments)]
pub fn run_pipeline(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    explicit_label: Option<u16>,
    steps: &[PipelineStep],
    opts: &EditOptions,
) -> Result<Value> {
    if steps.is_empty() {
        return Err(MaskctlError::usage("pipeline requires at least one step"));
    }
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let mut need_full_box = false;
    let mut reach_vox = 4.0f32;
    for step in steps {
        match step {
            PipelineStep::Smooth { max_shift_mm, .. }
            | PipelineStep::Destep { max_shift_mm, .. }
            | PipelineStep::Sharpen { max_shift_mm, .. } => {
                reach_vox = reach_vox.max((max_shift_mm.abs() / min_sp).ceil() + 2.0);
            }
            PipelineStep::Straighten { .. } => {
                reach_vox = reach_vox.max((8.0 / min_sp).ceil() + 3.0);
            }
            PipelineStep::Warp { handles } => {
                let md = handles
                    .iter()
                    .map(|h| {
                        let dx = h.to[0] - h.from[0];
                        let dy = h.to[1] - h.from[1];
                        let dz = h.to[2] - h.from[2];
                        (dx * dx + dy * dy + dz * dz).sqrt() as f32
                    })
                    .fold(4.0f32, f32::max);
                reach_vox = reach_vox.max(md.ceil() + 3.0);
            }
            PipelineStep::Mirror { .. } => {
                need_full_box = true;
            }
            PipelineStep::Offset { delta_mm } => {
                reach_vox = reach_vox.max((delta_mm.abs() / min_sp).ceil() + 2.0);
            }
            PipelineStep::SubtractSphere { .. } => {}
        }
    }
    let pad = (reach_vox.ceil() as u32 + 2).max(12);
    let scope = resolve_edit_scope(
        ws,
        branch,
        &man,
        selection_name,
        explicit_box,
        explicit_label,
        pad,
    )?;
    let sz = scope.roi.size();
    let fg_orig: Vec<bool> = scope
        .roi
        .data
        .iter()
        .map(|&v| v == scope.target_label)
        .collect();
    let write_active = if need_full_box {
        scope.writable_air_in_box()
    } else {
        scope.writable_mask(reach_vox)
    };
    let mut phi = sdf_3d(&fg_orig, sz, sp);

    for step in steps {
        let cur_fg: Vec<bool> = phi.par_iter().map(|&v| v <= 0.0).collect();
        match step {
            PipelineStep::Smooth {
                method,
                sigma_mm,
                iterations,
                max_shift_mm,
                min_thickness_mm,
            } => {
                phi = smooth_sdf(
                    &phi,
                    &cur_fg,
                    &write_active,
                    sz,
                    sp,
                    &SmoothParams {
                        method: *method,
                        sigma_mm: *sigma_mm,
                        iterations: *iterations,
                        max_shift_mm: *max_shift_mm,
                        min_thickness_mm: *min_thickness_mm,
                        feather_vox: 3.0,
                    },
                );
            }
            PipelineStep::Destep {
                axis,
                sigma_axis,
                sigma_ortho,
                iterations,
                max_shift_mm,
                protect_features,
                min_thickness_mm,
            } => {
                phi = destep_sdf(
                    &phi,
                    &cur_fg,
                    &write_active,
                    scope.padded_box.min,
                    sz,
                    sp,
                    &DestepParams {
                        axis: *axis,
                        sigma_axis: *sigma_axis,
                        sigma_ortho: *sigma_ortho,
                        iterations: *iterations,
                        max_shift_mm: *max_shift_mm,
                        protect_features: *protect_features,
                        min_thickness_mm: *min_thickness_mm,
                        ..Default::default()
                    },
                );
            }
            PipelineStep::Sharpen {
                mode,
                radius_mm,
                strength,
                crevice_boost,
                ridge_boost,
                max_shift_mm,
            } => {
                phi = sharpen_sdf(
                    &phi,
                    &cur_fg,
                    &write_active,
                    sz,
                    sp,
                    &SharpenParams {
                        mode: *mode,
                        radius_mm: *radius_mm,
                        strength: *strength,
                        crevice_boost: *crevice_boost,
                        ridge_boost: *ridge_boost,
                        max_shift_mm: *max_shift_mm,
                        ..Default::default()
                    },
                );
            }
            PipelineStep::Straighten {
                origin,
                normal,
                symmetry_plane,
                mode,
                strength,
                feather_mm,
                thickness_mm,
            } => {
                let (orig, nrm) = if *symmetry_plane {
                    let sym = estimate_symmetry_plane(ws, &man, Some(&[scope.target_label]))?;
                    (sym.origin_voxel, sym.normal_voxel)
                } else if let (Some(o), Some(n)) = (*origin, *normal) {
                    (o, n)
                } else {
                    fit_plane_pca(&cur_fg, &write_active, scope.padded_box.min, sz)?
                };
                let (next_phi, _) = straighten_sdf(
                    &phi,
                    &cur_fg,
                    &write_active,
                    scope.padded_box.min,
                    sz,
                    sp,
                    &StraightenParams {
                        origin_voxel: orig,
                        normal_voxel: nrm,
                        mode: *mode,
                        strength: *strength,
                        feather_mm: *feather_mm,
                        thickness_mm: *thickness_mm,
                        search_band_mm: 8.0,
                    },
                );
                phi = next_phi;
            }
            PipelineStep::Warp { handles } => {
                phi = warp_sdf_rbf(&phi, &write_active, scope.padded_box.min, sz, handles);
            }
            PipelineStep::Mirror {
                copy_positive_to_negative,
                blend_vox,
            } => {
                let sym = estimate_symmetry_plane(ws, &man, Some(&[scope.target_label]))?;
                phi = mirror_sdf_plane(
                    &phi,
                    &write_active,
                    scope.padded_box.min,
                    sz,
                    sym.origin_voxel,
                    sym.normal_voxel,
                    *copy_positive_to_negative,
                    *blend_vox,
                );
            }
            PipelineStep::Offset { delta_mm } => {
                phi.par_iter_mut().enumerate().for_each(|(i, v)| {
                    if write_active[i] {
                        *v += *delta_mm;
                    }
                });
            }
            PipelineStep::SubtractSphere { center, radius_mm } => {
                let c = DVec3::from_array(*center);
                let [nx, ny, _] = sz;
                let plane = nx * ny;
                phi.par_chunks_mut(plane).enumerate().for_each(|(z, sl)| {
                    let dz =
                        (f64::from(scope.padded_box.min[2] + z as u32) - c.z) * f64::from(sp[2]);
                    for y in 0..ny {
                        let dy = (f64::from(scope.padded_box.min[1] + y as u32) - c.y)
                            * f64::from(sp[1]);
                        for x in 0..nx {
                            let i = x + nx * (y + ny * z);
                            if !write_active[i] {
                                continue;
                            }
                            let dx = (f64::from(scope.padded_box.min[0] + x as u32) - c.x)
                                * f64::from(sp[0]);
                            let sphere_phi =
                                (dx * dx + dy * dy + dz * dz).sqrt() as f32 - *radius_mm;
                            sl[x + nx * y] = sl[x + nx * y].max(-sphere_phi);
                        }
                    }
                });
            }
        }
    }

    let new_fg: Vec<bool> = phi.par_iter().map(|&v| v <= 0.0).collect();
    let new_roi = merge_binary_edit(
        &scope.roi,
        &new_fg,
        &write_active,
        scope.target_label,
        &opts.write_policy,
    );
    check_structural_guards(
        &scope.roi,
        &new_roi,
        scope.target_label,
        man.geometry.spacing,
        opts,
    )?;
    let (next_man, stats) = man.apply_roi(&ws.objects_dir(), &new_roi)?;
    let mut final_opts = opts.clone();
    if final_opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        final_opts.render_only_labels = Some(vec![scope.target_label]);
    }

    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "pipeline",
        json!({ "steps": steps.len(), "label": scope.target_label }),
        format!(
            "sdf pipeline ({} steps) on label {}",
            steps.len(),
            scope.target_label
        ),
        json!({ "steps_run": steps.len(), "label": scope.target_label }),
        &final_opts,
        started,
    )
}
