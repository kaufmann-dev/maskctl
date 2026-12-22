//! Shared transactional ROI harness: label protection, claims, edit lock, `--preview`,
//! parallel `--sweep`, inline `--verify`, and instant `commit-preview`.

use std::collections::BTreeMap;
use std::time::Instant;

use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::analyze::diff::surface_shift_stats;
use crate::error::{MaskctlError, Result};
use crate::geometry::{VolumeGeometry, VoxelBox, now_iso};
use crate::lock::verify_lock;
use crate::math::edt::{edt_3d_sq, sdf_3d};
use crate::math::sdf::estimate_thickness_3d;
use crate::math::simple::keep_topology;
use crate::parallel::claim::{load_claim, verify_claim};
use crate::render::camera::{direction_from_angles, fit_half_height, look_at};
use crate::render::compose::{
    LegendEntry, RenderSidecar, Tile3D, compose_3d_sheet, compose_slice_sheet, save_with_sidecar,
};
use crate::render::raycast::{RayScene, RenderMode, VisibilityFilter, auto_camera_angles};
use crate::render::slice::{SliceRenderOptions, render_slice_tile};
use crate::selection::{SelectOp, Selection, label_bbox, load_selection};
use crate::store::manifest::{ChangeStats, RevisionManifest, RoiVolume};
use crate::store::workspace::{PreviewRecord, Workspace};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WritePolicy {
    /// Only toggle voxels between `0` (background) and `target_label`. Other labels are untouched!
    TargetOnly,
    /// Allow overwriting specific additional labels alongside `0` and `target_label`.
    OverwriteLabels(Vec<u16>),
    /// Allow overwriting any label inside the active mask.
    OverwriteAll,
}

#[derive(Clone, Debug)]
pub struct EditOptions {
    pub preview: bool,
    pub verify: bool,
    pub write_policy: WritePolicy,
    pub keep_topology: bool,
    pub min_thickness_guard_mm: Option<f64>,
    pub verify_mode: RenderMode,
    /// Optional slice axis (`0=x, 1=y, 2=z`) for 2D preview/sweep renders.
    pub preview_slice_axis: Option<usize>,
    /// Optional label isolation for 3D preview/sweep/verify renders.
    pub render_only_labels: Option<Vec<u16>>,
    pub allow_no_change: bool,
}

impl Default for EditOptions {
    fn default() -> Self {
        Self {
            preview: false,
            verify: false,
            write_policy: WritePolicy::TargetOnly,
            keep_topology: false,
            min_thickness_guard_mm: None,
            verify_mode: RenderMode::Smooth,
            preview_slice_axis: None,
            render_only_labels: None,
            allow_no_change: false,
        }
    }
}

/// Resolved ROI working buffer + active selection mask + target label.
pub struct ResolvedEditScope {
    pub selection_box: VoxelBox,
    pub padded_box: VoxelBox,
    /// Optional spatial boundary constraining air expansion (from explicit `--box`, a selection's
    /// spatial op, and/or the branch's active claim box).
    pub air_limit: Option<VoxelBox>,
    pub roi: RoiVolume,
    /// Boolean mask over `padded_box` indicating which voxels are inside the user's editable region.
    pub active: Vec<bool>,
    pub target_label: u16,
    pub selection: Option<Selection>,
}

impl ResolvedEditScope {
    /// Expand `active` into adjacent background air (`roi.data == 0`) within `reach_vox` voxels
    /// (bounded by `air_limit` and `padded_box`) so label-filtered selections (`select --label ...`)
    /// can shift surfaces outward into air as well as inward without ever crossing claims or other labels.
    pub fn writable_mask(&self, reach_vox: f32) -> Vec<bool> {
        if reach_vox <= 0.0 {
            return self.active.clone();
        }
        let sz = self.roi.size();
        let d2 = edt_3d_sq(&self.active, sz, [1.0, 1.0, 1.0]);
        let r2 = reach_vox * reach_vox + 0.01;
        let bb = self.padded_box;
        let lim = self.air_limit;
        let [nx, ny, _nz] = sz;
        let plane = nx * ny;
        (0..self.roi.data.len())
            .into_par_iter()
            .map(|i| {
                if self.active[i] {
                    return true;
                }
                if self.roi.data[i] != 0 || d2[i] > r2 {
                    return false;
                }
                if let Some(lbox) = lim {
                    let z = i / plane;
                    let rem = i % plane;
                    let y = rem / nx;
                    let x = rem % nx;
                    let gp = [
                        bb.min[0] + x as u32,
                        bb.min[1] + y as u32,
                        bb.min[2] + z as u32,
                    ];
                    return lbox.contains(gp);
                }
                true
            })
            .collect()
    }

    /// Expand `active` to include all background air (`roi.data == 0`) inside `air_limit` (or
    /// `selection_box`), useful for cavity filling and symmetry mirroring on label-filtered selections.
    pub fn writable_air_in_box(&self) -> Vec<bool> {
        let lim = self.air_limit.unwrap_or(self.selection_box);
        let bb = self.padded_box;
        let [nx, ny, _nz] = self.roi.size();
        let plane = nx * ny;
        (0..self.roi.data.len())
            .into_par_iter()
            .map(|i| {
                if self.active[i] {
                    return true;
                }
                if self.roi.data[i] != 0 {
                    return false;
                }
                let z = i / plane;
                let rem = i % plane;
                let y = rem / nx;
                let x = rem % nx;
                lim.contains([
                    bb.min[0] + x as u32,
                    bb.min[1] + y as u32,
                    bb.min[2] + z as u32,
                ])
            })
            .collect()
    }
}

/// Extract the user's explicit spatial region from a single-step selection (e.g. `select --box ... --label ...`),
/// so air expansion stays cleanly inside the intended box even when the tight foreground bbox is smaller.
fn selection_spatial_box(sel: &Selection, geom: &VolumeGeometry) -> Option<VoxelBox> {
    if sel.meta.ops.len() != 1 {
        return None;
    }
    let dims = geom.dimensions;
    match &sel.meta.ops[0].op {
        SelectOp::Box { min, max } => VoxelBox::new(*min, *max).ok().and_then(|b| b.clamped(dims)),
        SelectOp::WorldBox { min, max } => geom.world_bounds_to_voxel_box(*min, *max),
        SelectOp::Slab { axis, lo, hi } => {
            if *axis > 2 || lo > hi || *hi >= dims[*axis] {
                return None;
            }
            let mut min = [0, 0, 0];
            let mut max = [dims[0] - 1, dims[1] - 1, dims[2] - 1];
            min[*axis] = *lo;
            max[*axis] = *hi;
            VoxelBox::new(min, max).ok()
        }
        SelectOp::Sphere { center, radius } => {
            if *radius <= 0.0 {
                return None;
            }
            let lo = [
                (center[0] - radius).floor().max(0.0) as u32,
                (center[1] - radius).floor().max(0.0) as u32,
                (center[2] - radius).floor().max(0.0) as u32,
            ];
            let hi = [
                (center[0] + radius).ceil().min((dims[0] - 1) as f64) as u32,
                (center[1] + radius).ceil().min((dims[1] - 1) as f64) as u32,
                (center[2] + radius).ceil().min((dims[2] - 1) as f64) as u32,
            ];
            VoxelBox::new(lo, hi).ok()
        }
        SelectOp::WorldSphere { center, radius_mm } => {
            if *radius_mm <= 0.0 {
                return None;
            }
            geom.world_bounds_to_voxel_box(
                [
                    center[0] - radius_mm,
                    center[1] - radius_mm,
                    center[2] - radius_mm,
                ],
                [
                    center[0] + radius_mm,
                    center[1] + radius_mm,
                    center[2] + radius_mm,
                ],
            )
        }
        _ => None,
    }
}

pub fn resolve_edit_scope(
    ws: &Workspace,
    branch: &str,
    manifest: &RevisionManifest,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    explicit_label: Option<u16>,
    pad_vox: u32,
) -> Result<ResolvedEditScope> {
    let dims = manifest.geometry.dimensions;
    let selection = match selection_name {
        Some(name) => Some(load_selection(ws, branch, name)?),
        None => None,
    };

    let sel_box = if let Some(b) = explicit_box {
        b.clamped(dims)
            .ok_or_else(|| MaskctlError::usage("specified --box is outside volume bounds"))?
    } else if let Some(ref s) = selection {
        s.meta
            .bbox
            .ok_or_else(|| MaskctlError::usage(format!("selection {:?} is empty", s.meta.name)))?
    } else if let Some(lbl) = explicit_label {
        label_bbox(manifest, &[lbl]).ok_or_else(|| {
            MaskctlError::not_found(format!("label {lbl} has no foreground voxels"))
        })?
    } else {
        manifest
            .foreground_bbox()
            .ok_or_else(|| MaskctlError::not_found("volume has no foreground voxels"))?
    };

    let sel_spatial = selection
        .as_ref()
        .and_then(|s| selection_spatial_box(s, &manifest.geometry));
    let work_box = match (explicit_box, sel_spatial) {
        (None, Some(sb)) => sel_box.union(sb),
        _ => sel_box,
    };
    let padded_box = work_box.padded(pad_vox, dims);
    let roi = manifest.load_roi(&ws.objects_dir(), padded_box)?;

    // Constrain newly expanded air voxels to any explicit spatial box AND the branch's active claim.
    let claim_box = ws
        .branch_ref(branch)
        .ok()
        .and_then(|b| b.claim)
        .and_then(|cname| load_claim(ws, &cname).ok())
        .and_then(|c| c.box_ijk);
    let base_air_lim = explicit_box.and_then(|b| b.clamped(dims)).or(sel_spatial);
    let air_limit = match (base_air_lim, claim_box) {
        (Some(a), Some(c)) => a.intersect(c).or(Some(a)),
        (Some(a), None) => Some(a),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };

    let active = if let Some(ref s) = selection {
        let mut m = s.to_mask(padded_box);
        if let Some(b) = explicit_box {
            let sz = roi.size();
            for z in 0..sz[2] {
                for y in 0..sz[1] {
                    for x in 0..sz[0] {
                        let p = [
                            padded_box.min[0] + x as u32,
                            padded_box.min[1] + y as u32,
                            padded_box.min[2] + z as u32,
                        ];
                        if !b.contains(p) {
                            m[x + sz[0] * (y + sz[1] * z)] = false;
                        }
                    }
                }
            }
        }
        m
    } else {
        let sz = roi.size();
        let mut m = vec![false; roi.data.len()];
        for z in 0..sz[2] {
            let gz = padded_box.min[2] + z as u32;
            if gz < sel_box.min[2] || gz > sel_box.max[2] {
                continue;
            }
            for y in 0..sz[1] {
                let gy = padded_box.min[1] + y as u32;
                if gy < sel_box.min[1] || gy > sel_box.max[1] {
                    continue;
                }
                for x in 0..sz[0] {
                    let gx = padded_box.min[0] + x as u32;
                    if gx >= sel_box.min[0] && gx <= sel_box.max[0] {
                        m[x + sz[0] * (y + sz[1] * z)] = true;
                    }
                }
            }
        }
        m
    };

    let target_label = match explicit_label {
        Some(l) => l,
        None => infer_target_label(&roi, &active)?,
    };

    Ok(ResolvedEditScope {
        selection_box: work_box,
        padded_box,
        air_limit,
        roi,
        active,
        target_label,
        selection,
    })
}

fn infer_target_label(roi: &RoiVolume, active: &[bool]) -> Result<u16> {
    let mut counts: BTreeMap<u16, u64> = BTreeMap::new();
    for (&v, &a) in roi.data.iter().zip(active.iter()) {
        if a && v != 0 {
            *counts.entry(v).or_insert(0) += 1;
        }
    }
    if counts.is_empty() {
        // Fallback: check padded ROI.
        for &v in &roi.data {
            if v != 0 {
                *counts.entry(v).or_insert(0) += 1;
            }
        }
    }
    if counts.is_empty() {
        return Ok(1);
    }
    if counts.len() == 1 {
        return Ok(*counts.keys().next().unwrap());
    }
    // Multiple labels in selection -> pick the dominant label (and caller can override with --label).
    let (&best, _) = counts.iter().max_by_key(|&(_, c)| c).unwrap();
    Ok(best)
}

/// Apply a binary edited mask for `target_label` back onto `old_roi` honoring `active` and `WritePolicy`.
pub fn merge_binary_edit(
    old_roi: &RoiVolume,
    new_fg: &[bool],
    active: &[bool],
    target_label: u16,
    policy: &WritePolicy,
) -> RoiVolume {
    let mut out = old_roi.clone();
    for i in 0..out.data.len() {
        if !active[i] {
            continue;
        }
        let old_v = out.data[i];
        let want_fg = new_fg[i];
        let can_write = match policy {
            WritePolicy::TargetOnly => old_v == 0 || old_v == target_label,
            WritePolicy::OverwriteLabels(allowed) => {
                old_v == 0 || old_v == target_label || allowed.contains(&old_v)
            }
            WritePolicy::OverwriteAll => true,
        };
        if !can_write {
            continue;
        }
        if want_fg {
            out.data[i] = target_label;
        } else if old_v == target_label || matches!(policy, WritePolicy::OverwriteAll) {
            out.data[i] = 0;
        } else if let WritePolicy::OverwriteLabels(allowed) = policy
            && allowed.contains(&old_v)
        {
            out.data[i] = 0;
        }
    }
    out
}

/// Undo changes that would alter how labels or background connect. Returns the voxels undone.
pub fn hold_topology(
    ws: &Workspace,
    man: &RevisionManifest,
    old_roi: &RoiVolume,
    new_roi: &mut RoiVolume,
) -> Result<Vec<[u32; 3]>> {
    let wide = old_roi.bbox.padded(1, man.geometry.dimensions);
    let around = man.load_roi(&ws.objects_dir(), wide)?;
    let [nx, ny, _] = old_roi.size();
    Ok(keep_topology(&around, old_roi, new_roi)
        .into_iter()
        .map(|i| {
            let p = [i % nx, i / nx % ny, i / (nx * ny)];
            std::array::from_fn(|a| old_roi.bbox.min[a] + p[a] as u32)
        })
        .collect())
}

/// Refuse an exact edit as a whole if any of its voxels would alter how things connect.
pub fn refuse_topology_change(
    ws: &Workspace,
    man: &RevisionManifest,
    old_roi: &RoiVolume,
    new_roi: &RoiVolume,
    what: &str,
) -> Result<()> {
    let held = hold_topology(ws, man, old_roi, &mut new_roi.clone())?;
    let Some(example) = held.first() else {
        return Ok(());
    };
    Err(MaskctlError::rejected(
        "topology_changed",
        format!(
            "{} {what} would open or close a hole, split a piece, or join two (e.g. {example:?}); nothing modified",
            held.len()
        ),
        json!({ "held_back": held.len(), "example": example }),
    ))
}

/// Turn edited voxels into a new manifest under the edit's topology and thickness rules.
pub fn settle_edit(
    ws: &Workspace,
    man: &RevisionManifest,
    old_roi: &RoiVolume,
    mut new_roi: RoiVolume,
    target_label: u16,
    opts: &EditOptions,
) -> Result<(RoiVolume, RevisionManifest, ChangeStats)> {
    let held_back = if opts.keep_topology {
        Some(hold_topology(ws, man, old_roi, &mut new_roi)?.len() as u64)
    } else {
        None
    };
    check_thickness(old_roi, &new_roi, target_label, man.geometry.spacing, opts)?;
    let (next, mut stats) = man.apply_roi(&ws.objects_dir(), &new_roi)?;
    stats.held_back = held_back;
    Ok((new_roi, next, stats))
}

/// `settle_edit` for a new foreground mask of the scope's target label.
pub fn settle_binary_edit(
    ws: &Workspace,
    man: &RevisionManifest,
    scope: &ResolvedEditScope,
    new_fg: &[bool],
    active: &[bool],
    opts: &EditOptions,
) -> Result<(RoiVolume, RevisionManifest, ChangeStats)> {
    let label = scope.target_label;
    let new_roi = merge_binary_edit(&scope.roi, new_fg, active, label, &opts.write_policy);
    settle_edit(ws, man, &scope.roi, new_roi, label, opts)
}

fn check_thickness(
    old_roi: &RoiVolume,
    new_roi: &RoiVolume,
    target_label: u16,
    spacing: [f64; 3],
    opts: &EditOptions,
) -> Result<()> {
    let sz = old_roi.size();
    if let Some(min_mm) = opts.min_thickness_guard_mm {
        let sp = [spacing[0] as f32, spacing[1] as f32, spacing[2] as f32];
        let old_fg: Vec<bool> = old_roi.data.iter().map(|&v| v == target_label).collect();
        let new_fg: Vec<bool> = new_roi.data.iter().map(|&v| v == target_label).collect();
        let old_phi = sdf_3d(&old_fg, sz, sp);
        let new_phi = sdf_3d(&new_fg, sz, sp);
        let old_t = estimate_thickness_3d(&old_fg, &old_phi, sz, sp, min_mm as f32 + 1.0);
        let new_t = estimate_thickness_3d(&new_fg, &new_phi, sz, sp, min_mm as f32 + 1.0);
        let mut thinned = 0u64;
        for i in 0..new_fg.len() {
            if new_fg[i] && new_t[i] < min_mm as f32 && (!old_fg[i] || old_t[i] >= min_mm as f32) {
                thinned += 1;
            }
        }
        if thinned > 0 {
            return Err(MaskctlError::rejected(
                "thin_wall_violation",
                format!("edit would thin {thinned} voxels below --min-thickness-mm {min_mm:.2} mm"),
                json!({ "thinned_voxels": thinned, "min_thickness_mm": min_mm }),
            ));
        }
    }
    Ok(())
}

/// Complete an edit: enforce claim & lock, compute surface shift, then either save preview or commit!
#[allow(clippy::too_many_arguments)]
pub fn finalize_edit(
    ws: &Workspace,
    branch: &str,
    head_rev: u64,
    parent: &RevisionManifest,
    candidate: &RevisionManifest,
    stats: &ChangeStats,
    allowed_box: Option<VoxelBox>,
    command: &str,
    args: Value,
    summary: String,
    metrics: Value,
    opts: &EditOptions,
    started: Instant,
) -> Result<Value> {
    if stats.changed_voxels == 0 && !opts.allow_no_change {
        return Err(MaskctlError::rejected(
            "no_change",
            format!("{command} produced 0 changed voxels; nothing committed"),
            json!({ "metrics": metrics, "held_back": stats.held_back }),
        ));
    }

    verify_claim(ws, branch, stats)?;
    let lock_info = verify_lock(ws, branch, parent, candidate, stats, allowed_box)?;

    let max_shift_mm = if let Some(cbb) = stats.changed_bbox {
        surface_shift_stats(parent, candidate, &ws.objects_dir(), cbb, None)?.0
    } else {
        0.0
    };
    let vox_vol = parent.geometry.voxel_volume_mm3();
    let vol_delta = (stats.added as i64 - stats.removed as i64) as f64 * vox_vol;

    if opts.preview {
        let pid = make_preview_id(command, head_rev);
        let rec = PreviewRecord {
            id: pid.clone(),
            branch: branch.to_string(),
            parent_rev: head_rev,
            command: command.to_string(),
            args,
            stats: stats.clone(),
            summary: summary.clone(),
            message: ws.message.clone(),
            metrics: metrics.clone(),
            created: now_iso(),
            render_only_labels: opts.render_only_labels.clone(),
            verify_mode: Some(opts.verify_mode.as_str().to_string()),
            preview_slice_axis: opts.preview_slice_axis,
        };
        ws.save_preview(&rec, candidate)?;

        let preview_img = render_comparison_sheet(
            ws,
            branch,
            head_rev,
            parent,
            &[(
                format!("preview ({pid})"),
                candidate,
                Some(format!("d={}", stats.changed_voxels)),
            )],
            stats.changed_bbox.or(allowed_box),
            opts.verify_mode,
            opts.preview_slice_axis,
            opts.render_only_labels.as_deref(),
            &format!("preview {command} on rev {head_rev}"),
            true,
        )?;

        return Ok(json!({
            "preview": true,
            "preview_id": pid,
            "commit_cmd": format!("maskctl commit-preview {pid}"),
            "parent_rev": head_rev,
            "branch": branch,
            "changed_voxels": stats.changed_voxels,
            "added": stats.added,
            "removed": stats.removed,
            "relabeled": stats.relabeled,
            "held_back": stats.held_back,
            "volume_delta_mm3": vol_delta,
            "max_surface_shift_mm": max_shift_mm,
            "changed_bbox": stats.changed_bbox,
            "metrics": metrics,
            "lock": lock_info,
            "image": preview_img.0,
            "sidecar": preview_img.1,
            "seconds": started.elapsed().as_secs_f64(),
        }));
    }

    let meta = ws.commit_manifest(
        branch,
        head_rev,
        &[],
        candidate,
        stats,
        command,
        args,
        summary,
        metrics.clone(),
    )?;

    let mut out = json!({
        "revision": meta.rev,
        "parent_rev": head_rev,
        "branch": branch,
        "changed_chunks": stats.changed_chunks,
        "changed_voxels": stats.changed_voxels,
        "added": stats.added,
        "removed": stats.removed,
        "relabeled": stats.relabeled,
        "held_back": stats.held_back,
        "volume_delta_mm3": vol_delta,
        "max_surface_shift_mm": max_shift_mm,
        "changed_bbox": stats.changed_bbox,
        "label_deltas": stats.label_deltas,
        "metrics": metrics,
        "lock": lock_info,
        "seconds": started.elapsed().as_secs_f64(),
    });

    if opts.verify {
        let (img, sc) = render_comparison_sheet(
            ws,
            branch,
            meta.rev,
            parent,
            &[(format!("after rev {}", meta.rev), candidate, None)],
            stats.changed_bbox.or(allowed_box),
            opts.verify_mode,
            opts.preview_slice_axis,
            opts.render_only_labels.as_deref(),
            &format!("verify {command}: rev {head_rev} -> rev {}", meta.rev),
            true,
        )?;
        out["verify_image"] = json!(img);
        out["verify_sidecar"] = json!(sc);
    }

    Ok(out)
}

fn parse_verify_mode(s: Option<&str>) -> RenderMode {
    match s {
        Some("raking") => RenderMode::Raking,
        Some("voxel") => RenderMode::Voxel,
        Some("labels") => RenderMode::Labels,
        Some("jumps") => RenderMode::Jumps,
        Some("thickness") => RenderMode::Thickness,
        Some("diff") => RenderMode::Diff,
        _ => RenderMode::Smooth,
    }
}

/// Promote a previously saved `--preview` or `--sweep` candidate directly to a real revision!
pub fn commit_preview(
    ws: &Workspace,
    branch: &str,
    preview_id: &str,
    verify: bool,
) -> Result<Value> {
    let started = Instant::now();
    let (rec, candidate) = ws.load_preview(preview_id)?;
    if rec.stats.changed_voxels == 0 {
        return Err(MaskctlError::rejected(
            "no_change",
            format!("preview {preview_id:?} has 0 changed voxels; nothing to commit"),
            json!({ "preview_id": preview_id, "metrics": rec.metrics }),
        ));
    }
    let head = ws.resolve_rev(branch, None)?;
    if head != rec.parent_rev {
        return Err(MaskctlError::branch_head_moved(
            format!(
                "preview {preview_id:?} was computed on rev {}, but branch {branch:?} is now at rev {head}",
                rec.parent_rev
            ),
            json!({ "preview_parent": rec.parent_rev, "branch_head": head }),
        ));
    }
    let parent = ws.manifest(head)?;
    verify_claim(ws, branch, &rec.stats)?;
    let lock_info = verify_lock(
        ws,
        branch,
        &parent,
        &candidate,
        &rec.stats,
        rec.stats.changed_bbox,
    )?;
    // A message given now wins over the one stored when the preview was made.
    let ws = &Workspace {
        root: ws.root.clone(),
        message: ws.message.clone().or_else(|| rec.message.clone()),
    };
    let meta = ws.commit_manifest(
        branch,
        head,
        &[],
        &candidate,
        &rec.stats,
        &rec.command,
        rec.args,
        rec.summary,
        rec.metrics.clone(),
    )?;

    let mut out = json!({
        "committed_preview": preview_id,
        "revision": meta.rev,
        "parent_rev": head,
        "branch": branch,
        "changed_voxels": rec.stats.changed_voxels,
        "added": rec.stats.added,
        "removed": rec.stats.removed,
        "relabeled": rec.stats.relabeled,
        "changed_bbox": rec.stats.changed_bbox,
        "metrics": rec.metrics,
        "lock": lock_info,
        "seconds": started.elapsed().as_secs_f64(),
    });
    if verify {
        let (img, sc) = render_comparison_sheet(
            ws,
            branch,
            meta.rev,
            &parent,
            &[(format!("after rev {}", meta.rev), &candidate, None)],
            rec.stats.changed_bbox,
            parse_verify_mode(rec.verify_mode.as_deref()),
            rec.preview_slice_axis,
            rec.render_only_labels.as_deref(),
            &format!(
                "verify commit-preview {preview_id}: rev {head} -> {}",
                meta.rev
            ),
            true,
        )?;
        out["verify_image"] = json!(img);
        out["verify_sidecar"] = json!(sc);
    }
    Ok(out)
}

/// Evaluate up to 6 parameter values in parallel without committing, save every candidate preview,
/// and emit ONE annotated A/B/C/D comparison contact sheet!
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_parameter_sweep<F>(
    ws: &Workspace,
    branch: &str,
    head_rev: u64,
    parent: &RevisionManifest,
    command: &str,
    param_name: &str,
    values: &[f64],
    focus_box: Option<VoxelBox>,
    mode: RenderMode,
    slice_axis: Option<usize>,
    only_labels: Option<&[u16]>,
    eval: F,
) -> Result<Value>
where
    F: Fn(f64) -> Result<(RevisionManifest, ChangeStats, Value, String, String)> + Sync,
{
    if values.is_empty() || values.len() > 6 {
        return Err(MaskctlError::usage(
            "--sweep accepts between 1 and 6 comma-separated numeric values",
        ));
    }
    let started = Instant::now();
    let results: Result<Vec<(f64, RevisionManifest, ChangeStats, Value, String, String)>> = values
        .iter()
        .map(|&v| {
            let (man, stats, metrics, subtitle, summary) = eval(v)?;
            Ok((v, man, stats, metrics, subtitle, summary))
        })
        .collect();
    let results = results?;

    let mut union_box = focus_box;
    let mut candidates_json = Vec::new();
    let mut render_inputs: Vec<(String, RevisionManifest, Option<String>)> = Vec::new();
    let stamp = short_stamp();

    for (idx, (val, man, stats, metrics, subtitle, summary)) in results.into_iter().enumerate() {
        let pid = format!("sw-{command}-r{head_rev}-{stamp}-{}", idx + 1);
        let rec = PreviewRecord {
            id: pid.clone(),
            branch: branch.to_string(),
            parent_rev: head_rev,
            command: command.to_string(),
            args: json!({ param_name: val }),
            stats: stats.clone(),
            summary,
            message: ws.message.clone(),
            metrics: metrics.clone(),
            created: now_iso(),
            render_only_labels: only_labels.map(|s| s.to_vec()),
            verify_mode: Some(mode.as_str().to_string()),
            preview_slice_axis: slice_axis,
        };
        ws.save_preview(&rec, &man)?;
        if let Some(cbb) = stats.changed_bbox {
            union_box = Some(match union_box {
                None => cbb,
                Some(prev) => prev.union(cbb),
            });
        }
        candidates_json.push(json!({
            "index": idx + 1,
            "preview_id": pid,
            "param": param_name,
            "value": val,
            "changed_voxels": stats.changed_voxels,
            "added": stats.added,
            "removed": stats.removed,
            "held_back": stats.held_back,
            "metrics": metrics,
            "commit_cmd": format!("maskctl commit-preview {pid}"),
        }));
        render_inputs.push((
            format!("#{}: {param_name}={val} ({pid})", idx + 1),
            man,
            Some(subtitle),
        ));
    }

    let refs: Vec<(String, &RevisionManifest, Option<String>)> = render_inputs
        .iter()
        .map(|(l, m, s)| (l.clone(), m, s.clone()))
        .collect();
    let (img, sc) = render_comparison_sheet(
        ws,
        branch,
        head_rev,
        parent,
        &refs,
        union_box,
        mode,
        slice_axis,
        only_labels,
        &format!("sweep {command} {param_name} on rev {head_rev}"),
        false,
    )?;

    Ok(json!({
        "sweep": true,
        "command": command,
        "param": param_name,
        "parent_rev": head_rev,
        "branch": branch,
        "image": img,
        "sidecar": sc,
        "candidates": candidates_json,
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn render_comparison_sheet(
    ws: &Workspace,
    branch: &str,
    rev_label: u64,
    orig: &RevisionManifest,
    candidates: &[(String, &RevisionManifest, Option<String>)],
    focus_box: Option<VoxelBox>,
    mode: RenderMode,
    slice_axis: Option<usize>,
    only_labels: Option<&[u16]>,
    header: &str,
    include_diff_panel: bool,
) -> Result<(String, String)> {
    let dims = orig.geometry.dimensions;
    let bb = focus_box
        .unwrap_or_else(|| {
            orig.foreground_bbox()
                .unwrap_or_else(|| VoxelBox::full(dims))
        })
        .padded(6, dims);

    if let Some(ax) = slice_axis {
        // Render 2D slices at center of focus_box for each candidate!
        let center = bb.center();
        let sidx = center[ax].round().clamp(0.0, (dims[ax] - 1) as f64) as u32;
        let (u_rng, v_rng) = match ax {
            0 => ([bb.min[1], bb.max[1]], [bb.min[2], bb.max[2]]),
            1 => ([bb.min[0], bb.max[0]], [bb.min[2], bb.max[2]]),
            _ => ([bb.min[0], bb.max[0]], [bb.min[1], bb.max[1]]),
        };
        let cfg = ws.config()?;
        let colors: BTreeMap<u16, [u8; 3]> =
            cfg.labels.iter().map(|(&k, v)| (k, v.color)).collect();
        let opts = SliceRenderOptions {
            tile_size: 384,
            u_range: Some(u_rng),
            v_range: Some(v_rng),
            only_labels: None,
            hide_labels: Vec::new(),
            grid: false,
            ghost_adjacent: false,
            overlay_jumps: false,
            crosshair: None,
            rev: rev_label,
            rev_in_label: false,
            underlay: None,
        };
        let mut tiles = Vec::new();
        let mut t0 = render_slice_tile(ws, orig, None, ax, sidx, &opts, &colors)?;
        t0.meta.label = format!("original (rev {rev_label})");
        let th = t0.image.height as i32;
        t0.image.draw_text_pill(
            6,
            th - 18,
            &t0.meta.label,
            1,
            [240, 244, 248, 255],
            [0, 0, 0, 180],
        );
        tiles.push(t0);
        for (lbl, man, sub) in candidates {
            let mut tc = render_slice_tile(ws, man, None, ax, sidx, &opts, &colors)?;
            tc.meta.label = lbl.clone();
            let th = tc.image.height as i32;
            let pill = match sub {
                Some(s) => format!("{lbl} | {s}"),
                None => lbl.clone(),
            };
            tc.image
                .draw_text_pill(6, th - 18, &pill, 1, [255, 232, 145, 255], [0, 0, 0, 180]);
            tiles.push(tc);
        }
        if include_diff_panel && let Some((_, last_man, _)) = candidates.last() {
            let mut td = render_slice_tile(ws, last_man, Some(orig), ax, sidx, &opts, &colors)?;
            td.meta.label = "diff (green=+ red=-)".into();
            let th = td.image.height as i32;
            td.image.draw_text_pill(
                6,
                th - 18,
                &td.meta.label,
                1,
                [150, 240, 175, 255],
                [0, 0, 0, 180],
            );
            tiles.push(td);
        }
        let cols = if tiles.len() <= 3 { tiles.len() } else { 3 };
        let (sheet, metas) = compose_slice_sheet(&tiles, cols, header, &[]);
        let png = ws.next_render_path("compare");
        let sc = RenderSidecar::Slice2D {
            revision: rev_label,
            branch: branch.to_string(),
            image: png.to_string_lossy().into(),
            width: sheet.width,
            height: sheet.height,
            tiles: metas,
        };
        let (a, b) = save_with_sidecar(&sheet, &png, &sc)?;
        return Ok((
            a.to_string_lossy().to_string(),
            b.to_string_lossy().to_string(),
        ));
    }

    // 3D comparison contact sheet!
    let filter = VisibilityFilter {
        only_labels: only_labels.map(|s| s.to_vec()),
        clip_box: Some(bb),
        ..Default::default()
    };
    let orig_scene = RayScene::build(ws, orig.clone(), filter.clone(), mode, None, None)?;
    let (wmin, wmax) = orig.geometry.voxel_box_to_world_bounds(bb);
    let wmin_v = DVec3::from_array(wmin);
    let wmax_v = DVec3::from_array(wmax);
    let target = 0.5 * (wmin_v + wmax_v);
    let radius = 0.5 * (wmax_v - wmin_v).length();
    let (az, el) = auto_camera_angles(&orig_scene, target, radius);
    let (to_cam, up) = direction_from_angles(az, el);
    let half_h = fit_half_height(wmin_v, wmax_v, to_cam, up, 1.15);
    let cam = look_at(
        target,
        to_cam,
        up,
        half_h,
        384,
        384,
        radius * 2.5 + 40.0,
        true,
    );

    let mut tiles = Vec::new();
    let mut revs = Vec::new();
    tiles.push(Tile3D {
        name: "original".into(),
        label: "original".into(),
        camera: cam.clone(),
        image: orig_scene.render_tile(&cam, mode),
        subtitle: None,
        clip_box: None,
    });
    revs.push(rev_label);

    for (lbl, man, sub) in candidates {
        let sc = RayScene::build(ws, (*man).clone(), filter.clone(), mode, None, None)?;
        tiles.push(Tile3D {
            name: lbl.clone(),
            label: lbl.clone(),
            camera: cam.clone(),
            image: sc.render_tile(&cam, mode),
            subtitle: sub.clone(),
            clip_box: None,
        });
        revs.push(rev_label);
    }

    if include_diff_panel && let Some((_, last_man, _)) = candidates.last() {
        let diff_sc = RayScene::build(
            ws,
            (*last_man).clone(),
            filter.clone(),
            RenderMode::Diff,
            None,
            Some(orig.clone()),
        )?;
        tiles.push(Tile3D {
            name: "diff".into(),
            label: "diff (green=+ red=-)".into(),
            camera: cam.clone(),
            image: diff_sc.render_tile(&cam, RenderMode::Diff),
            subtitle: None,
            clip_box: None,
        });
        revs.push(rev_label);
    }

    let legend = if include_diff_panel {
        vec![
            LegendEntry {
                label: "added".into(),
                color: [56, 224, 96],
            },
            LegendEntry {
                label: "removed".into(),
                color: [235, 65, 65],
            },
            LegendEntry {
                label: "relabeled".into(),
                color: [245, 195, 55],
            },
        ]
    } else {
        Vec::new()
    };

    let cols = if tiles.len() <= 3 { tiles.len() } else { 3 };
    let (sheet, sc_tiles) = compose_3d_sheet(
        &tiles,
        &revs,
        cols,
        header,
        &orig.geometry.units,
        false,
        &legend,
    );
    let png = ws.next_render_path("compare");
    let sidecar = RenderSidecar::Render3D {
        revision: rev_label,
        branch: branch.to_string(),
        mode: mode.as_str().to_string(),
        image: png.to_string_lossy().into(),
        width: sheet.width,
        height: sheet.height,
        filter,
        tiles: sc_tiles,
    };
    let (a, b) = save_with_sidecar(&sheet, &png, &sidecar)?;
    Ok((
        a.to_string_lossy().to_string(),
        b.to_string_lossy().to_string(),
    ))
}

fn short_stamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64 % 1_000_000)
        .unwrap_or(0)
}

fn make_preview_id(command: &str, rev: u64) -> String {
    format!("pv-{command}-r{rev}-{}", short_stamp())
}

/// Parse `--sweep param=v1,v2,v3` into `(param_name, values)`.
pub fn parse_sweep_spec(spec: &str) -> Result<(String, Vec<f64>)> {
    let (name, rest) = spec.split_once('=').ok_or_else(|| {
        MaskctlError::usage(format!(
            "invalid --sweep {spec:?}: expected PARAM=V1,V2,..."
        ))
    })?;
    let vals: Vec<f64> = rest
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .map_err(|_| MaskctlError::usage(format!("invalid numeric sweep value {s:?}")))
        })
        .collect::<Result<_>>()?;
    if vals.is_empty() {
        return Err(MaskctlError::usage("--sweep requires at least one value"));
    }
    Ok((name.trim().to_ascii_lowercase(), vals))
}
