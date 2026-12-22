//! High-level command API shared by the CLI and library callers.
//! Every function returns a JSON-ready `serde_json::Value` or a typed `MaskctlError`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::{DMat4, DVec3};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::analyze::diff::diff_revisions;
use crate::analyze::jumps::{JumpAxis, compute_stairstep_map, scan_jumps, scan_stairsteps};
use crate::analyze::necks::scan_necks;
use crate::analyze::openings::scan_openings;
use crate::analyze::path::{PathSpec, Space, find_path, path_json};
use crate::analyze::report::build_qa_report;
use crate::analyze::spots::{Spot, draw_spot, find_spots};
use crate::analyze::symmetry::{estimate_symmetry_plane, scan_asymmetry};
use crate::analyze::unwalled::{Materials, scan_unwalled};
use crate::analyze::{
    save_scan_selection, scan_cavities, scan_contacts, scan_islands, scan_spikes, scan_thin,
};
use crate::checks::{Check, add_check, list_checks, remove_check, run_checks};
use crate::codecs::npy::{write_npy_u8, write_npy_u16};
use crate::codecs::{ExportDtype, StorageDtype, load_label_names_json, load_volume, save_volume};
use crate::error::{MaskctlError, Result};
use crate::geometry::{Matrix4, VoxelBox, row_major_to_dmat4};
use crate::images::{add_image, list_images, load_image_meta, remove_image};
use crate::landmarks::{
    export_slicer_mrk, load_landmarks, measure_landmarks, remove_landmark, set_landmark,
};
use crate::lock::{clear_lock, set_lock};
use crate::math::edt::sdf_3d;
use crate::mesh::{MeshParams, mesh_labels};
use crate::ops::cleanup::{CleanParams, MorphOp, clean_mask, morph_mask};
use crate::ops::dejump::{DejumpParams, dejump_mask};
use crate::ops::destep::{DestepParams, destep_sdf};
use crate::ops::exec::run_exec;
use crate::ops::harness::{
    EditOptions, commit_preview, finalize_edit, parse_sweep_spec, refuse_topology_change,
    resolve_edit_scope, run_parameter_sweep, settle_binary_edit, settle_edit,
};
use crate::ops::import::import_labels;
use crate::ops::labels::{
    create_label, merge_or_delete_label, relabel_selection, rename_label, separate_label,
};
use crate::ops::pipeline::{PipelineStep, run_pipeline};
use crate::ops::resample::resample_volume;
use crate::ops::sculpt::{
    SculptPrim, VoxelLists, apply_sculpt_batch, apply_voxel_lists, batch_bbox,
};
use crate::ops::seam::{BlendSeamParams, SeamPlane, blend_seam_sdf};
use crate::ops::sharpen::{SharpenParams, sharpen_sdf};
use crate::ops::smooth::{SmoothParams, smooth_sdf};
use crate::ops::straighten::{
    StraightenParams, WarpHandle, fit_plane_pca, mirror_sdf_plane, plane_from_3_points,
    straighten_sdf, warp_sdf_rbf,
};
use crate::parallel::{
    MergeStrategy, apply_patch, create_branch, delete_branch, export_patch, list_branches,
    list_claims, merge_branch, release_claim, set_claim, workspace_status,
};
use crate::render::camera::{
    Camera, FreeCamera, direction_from_angles, fit_half_height, look_at, orbit_cameras,
    overview_cameras,
};
use crate::render::compose::{
    LegendEntry, RenderSidecar, Tile3D, compose_3d_sheet, compose_slice_sheet, read_sidecar,
    save_with_sidecar,
};
use crate::render::raycast::{RayScene, RenderMode, VisibilityFilter, auto_camera_angles};
use crate::render::slice::{
    ImageUnderlay, NO_DATA_COLOR, SliceRenderOptions, pick_slice_tile, render_slice_ascii,
    render_slice_tile,
};
use crate::selection::{
    SelectMode, SelectOp, SelectStep, Selection, evaluate_selection_step, label_bbox,
    list_selections, load_selection, save_selection,
};
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::{Workspace, default_label_color, write_atomic};

// --------------------------------------------------------------------------- Workspace / History

pub fn init(
    workspace_root: &Path,
    input: &Path,
    label_names_path: Option<&Path>,
    force: bool,
) -> Result<Value> {
    let started = Instant::now();
    let decoded = load_volume(input)?;
    let extra = match label_names_path {
        Some(p) => load_label_names_json(p)?,
        None => BTreeMap::new(),
    };
    let (ws, meta, man) = Workspace::create(workspace_root, &decoded, input, &extra, force)?;
    let stats = man.label_stats(&ws.objects_dir())?;
    let vox_vol = man.geometry.voxel_volume_mm3();
    let labels_json: Vec<Value> = stats
        .iter()
        .map(|(&id, &(cnt, bb))| {
            json!({
                "id": id,
                "name": ws.label_name(id),
                "voxels": cnt,
                "volume_mm3": cnt as f64 * vox_vol,
                "bbox": bb,
            })
        })
        .collect();
    let ws_abs = std::fs::canonicalize(&ws.root).unwrap_or(ws.root.clone());
    Ok(json!({
        "workspace": ws_abs.to_string_lossy(),
        "revision": meta.rev,
        "branch": meta.branch,
        "tree_hash": meta.tree_hash,
        "format": decoded.format.as_str(),
        "dimensions": man.geometry.dimensions,
        "spacing_mm": man.geometry.spacing,
        "orientation": man.geometry.orientation_string(),
        "units": man.geometry.units,
        "chunks_total": man.chunks.len(),
        "chunks_active": meta.changed_chunks,
        "labels": labels_json,
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

pub fn info(ws: &Workspace, branch: &str, rev: Option<u64>) -> Result<Value> {
    let r = ws.resolve_rev(branch, rev)?;
    let cached = ws.stats(r)?.get("info").cloned();
    let body = if let Some(c) = cached {
        c
    } else {
        let man = ws.manifest(r)?;
        let stats = man.label_stats(&ws.objects_dir())?;
        let vox_vol = man.geometry.voxel_volume_mm3();
        let (wmin, wmax) = man.geometry.world_bounds();
        let total_fg: u64 = stats.values().map(|x| x.0).sum();
        let labels_json: Vec<Value> = stats
            .iter()
            .map(|(&id, &(cnt, bb))| {
                let (lwmin, lwmax) = man.geometry.voxel_box_to_world_bounds(bb);
                json!({
                    "id": id,
                    "name": ws.label_name(id),
                    "voxels": cnt,
                    "volume_mm3": cnt as f64 * vox_vol,
                    "bbox": bb,
                    "world_bbox": { "min": lwmin, "max": lwmax },
                })
            })
            .collect();
        let built = json!({
            "dimensions": man.geometry.dimensions,
            "spacing_mm": man.geometry.spacing,
            "orientation": man.geometry.orientation_string(),
            "units": man.geometry.units,
            "world_bounds": { "min": wmin, "max": wmax },
            "foreground_bbox": man.foreground_bbox(),
            "foreground_voxels": total_fg,
            "foreground_mm3": total_fg as f64 * vox_vol,
            "chunks_total": man.chunks.len(),
            "chunks_active": man.chunks.iter().filter(|c| c.has_any_nonzero()).count(),
            "labels": labels_json,
        });
        ws.update_stats(r, "info", built.clone())?;
        built
    };
    let head = ws.branch_ref(branch)?.head;
    Ok(json!({
        "revision": r,
        "branch": branch,
        "head": head,
        "info": body,
    }))
}

pub fn status(ws: &Workspace, branch: &str) -> Result<Value> {
    Ok(serde_json::to_value(workspace_status(ws, branch)?)?)
}

pub fn log(ws: &Workspace, branch: &str, all: bool) -> Result<Value> {
    let bref = ws.branch_ref(branch)?;
    let metas = if all {
        ws.all_revisions()?
    } else {
        ws.primary_ancestors(bref.head)?
            .into_iter()
            .rev()
            .map(|r| ws.meta(r))
            .collect::<Result<Vec<_>>>()?
    };
    Ok(json!({
        "branch": branch,
        "head": bref.head,
        "redo": bref.redo,
        "revisions": metas,
    }))
}

pub fn undo(ws: &Workspace, branch: &str) -> Result<Value> {
    let (old, new) = ws.undo(branch)?;
    Ok(json!({ "branch": branch, "from": old, "head": new }))
}

pub fn redo(ws: &Workspace, branch: &str) -> Result<Value> {
    let (old, new) = ws.redo(branch)?;
    Ok(json!({ "branch": branch, "from": old, "head": new }))
}

pub fn checkout(ws: &Workspace, branch: &str, rev: u64) -> Result<Value> {
    let (old, new) = ws.checkout(branch, rev)?;
    Ok(json!({ "branch": branch, "from": old, "head": new }))
}

pub fn diff(
    ws: &Workspace,
    branch: &str,
    rev_a: u64,
    rev_b: u64,
    label_spec: Option<&str>,
    spots: Option<usize>,
    output: Option<&Path>,
) -> Result<Value> {
    let label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let mut out = serde_json::to_value(diff_revisions(ws, rev_a, rev_b, label)?)?;
    if let Some(limit) = spots {
        out["spots"] = diff_spots(ws, branch, rev_a, rev_b, label, limit, output)?;
    }
    Ok(out)
}

/// Places per image, so that a sheet stays readable.
const SPOTS_PER_SHEET: usize = 12;

/// Save the most striking changed places as selections and draw them before and after.
fn diff_spots(
    ws: &Workspace,
    branch: &str,
    rev_a: u64,
    rev_b: u64,
    label: Option<u16>,
    limit: usize,
    output: Option<&Path>,
) -> Result<Value> {
    let (ma, mb) = (ws.manifest(rev_a)?, ws.manifest(rev_b)?);
    let found = find_spots(ws, &ma, &mb, label)?;
    let (shown, hidden) = found.split_at(limit.min(found.len()));
    let mut items = Vec::new();
    for (i, s) in shown.iter().enumerate() {
        let name = format!("diff.spot.{}", i + 1);
        save_scan_selection(ws, branch, rev_b, &name, &s.voxels)?;
        let center: [f64; 3] = std::array::from_fn(|a| {
            s.voxels.iter().map(|v| f64::from(v[a])).sum::<f64>() / s.voxels.len() as f64
        });
        let mut item = serde_json::to_value(s)?;
        item["selection"] = json!(name);
        item["voxels"] = json!(s.voxels.len());
        item["centroid"] = json!(center);
        items.push(item);
    }
    let mut images = Vec::new();
    for (sheet, group) in shown.chunks(SPOTS_PER_SHEET).enumerate() {
        let first = sheet * SPOTS_PER_SHEET;
        let drawn = group
            .par_iter()
            .enumerate()
            .map(|(i, s)| draw_spot(ws, (rev_a, &ma), (rev_b, &mb), s, first + i + 1, 320))
            .collect::<Result<Vec<_>>>()?;
        let (tiles, revs): (Vec<Tile3D>, Vec<u64>) = drawn.into_iter().flatten().unzip();
        let cols = if group.len() > 2 { 6 } else { 3 };
        let (img, side) = compose_3d_sheet(
            &tiles,
            &revs,
            cols,
            &format!(
                "maskctl diff {rev_a} -> {rev_b} | places {}-{} of {}, {} of them one layer deep",
                first + 1,
                first + group.len(),
                found.len(),
                found.iter().filter(|s| s.one_layer).count()
            ),
            &mb.geometry.units,
            false,
            &diff_legend(),
        );
        let path = match output {
            Some(p) if sheet == 0 => p.to_path_buf(),
            Some(p) => {
                let stem = p.file_stem().unwrap_or_default().to_string_lossy();
                p.with_file_name(format!("{stem}-{}.png", sheet + 1))
            }
            None => ws.next_render_path(&format!("diff-r{rev_a}-r{rev_b}")),
        };
        let sidecar = RenderSidecar::Render3D {
            revision: rev_b,
            branch: branch.to_string(),
            mode: RenderMode::Labels.as_str().to_string(),
            image: path.to_string_lossy().into(),
            width: img.width,
            height: img.height,
            filter: VisibilityFilter::default(),
            tiles: side,
        };
        let (image, meta) = save_with_sidecar(&img, &path, &sidecar)?;
        images.push(json!({ "image": image, "meta": meta }));
    }
    let count = |one_layer: bool| {
        let of: Vec<&Spot> = hidden.iter().filter(|s| s.one_layer == one_layer).collect();
        json!({
            "places": of.len(),
            "voxels": of.iter().map(|s| s.voxels.len()).sum::<usize>(),
            "largest_shift_mm": of.first().map_or(0.0, |s| s.shift_mm),
        })
    };
    Ok(json!({
        "total": found.len(),
        "not_shown": { "deeper": count(false), "one_layer": count(true) },
        "items": items,
        "images": images,
    }))
}

pub fn export(
    ws: &Workspace,
    branch: &str,
    output: &Path,
    rev: Option<u64>,
    dtype: ExportDtype,
    strip_metadata: bool,
    bbox: Option<VoxelBox>,
) -> Result<Value> {
    let started = Instant::now();
    let r = ws.resolve_rev(branch, rev)?;
    let man = ws.manifest(r)?;
    if output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("npy"))
    {
        return export_npy(ws, branch, output, r, &man, dtype, bbox, started);
    }
    if bbox.is_some() {
        return Err(MaskctlError::usage("--box works only with .npy output"));
    }
    let voxels = man.load_full_volume(&ws.objects_dir())?;
    let label_names = ws.label_names_map()?;
    let (fmt, out_dtype, bytes) = save_volume(
        output,
        &man.geometry,
        &voxels,
        &label_names,
        dtype,
        strip_metadata,
    )?;
    let abs = std::fs::canonicalize(output).unwrap_or_else(|_| output.to_path_buf());
    Ok(json!({
        "output": abs.to_string_lossy(),
        "revision": r,
        "branch": branch,
        "format": fmt.as_str(),
        "dtype": out_dtype,
        "dimensions": man.geometry.dimensions,
        "spacing_mm": man.geometry.spacing,
        "bytes": bytes,
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

/// Write the chosen labels as one closed binary STL in RAS+ millimetres, or nothing if it is flawed.
pub fn mesh(
    ws: &Workspace,
    branch: &str,
    output: &Path,
    rev: Option<u64>,
    labels_spec: Option<&str>,
    transform: Option<&Path>,
    params: MeshParams,
) -> Result<Value> {
    let started = Instant::now();
    if !output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("stl"))
    {
        return Err(MaskctlError::usage("the output must be an .stl file"));
    }
    if params
        .max_error_mm
        .is_some_and(|e| !e.is_finite() || e < 0.0)
    {
        return Err(MaskctlError::usage("--max-error-mm must be 0 or more"));
    }
    let r = ws.resolve_rev(branch, rev)?;
    let man = ws.manifest(r)?;
    let present: Vec<u16> = man.label_stats(&ws.objects_dir())?.into_keys().collect();
    let labels = match labels_spec {
        Some(s) => ws.resolve_label_list(s)?,
        None if present.len() == 1 => present.clone(),
        None => {
            return Err(MaskctlError::usage_with(
                "choose what to mesh with --labels; they become one surface",
                json!({ "labels": present }),
            ));
        }
    };
    if let Some(missing) = labels.iter().find(|l| !present.contains(l)) {
        return Err(MaskctlError::not_found(format!(
            "label {missing} has no voxels in revision {r}"
        )));
    }
    let extra = match transform {
        Some(path) => read_transform(path)?,
        None => DMat4::IDENTITY,
    };
    let bbox = label_bbox(&man, &labels)
        .ok_or_else(|| MaskctlError::Internal("labels without a bounding box".into()))?;
    let roi = man.load_roi(&ws.objects_dir(), bbox)?;
    let to_world = extra * row_major_to_dmat4(man.geometry.index_to_world);
    let (bytes, report) = mesh_labels(roi, &labels, to_world, params)?;
    write_atomic(output, &bytes)?;
    let abs = std::fs::canonicalize(output).unwrap_or_else(|_| output.to_path_buf());
    let mut out = json!({
        "output": abs.to_string_lossy(),
        "revision": r,
        "branch": branch,
        "labels": labels,
        "bytes": bytes.len(),
        "seconds": started.elapsed().as_secs_f64(),
    });
    if let (Value::Object(out), Value::Object(report)) = (&mut out, serde_json::to_value(report)?) {
        out.extend(report);
    }
    Ok(out)
}

/// A 4x4 matrix as a JSON array of rows, applied after the volume's own affine.
fn read_transform(path: &Path) -> Result<DMat4> {
    let bad = |why: &str| MaskctlError::usage(format!("{}: {why}", path.display()));
    let rows: Matrix4 = serde_json::from_slice(&std::fs::read(path)?)
        .map_err(|_| bad("expected a 4x4 matrix as a JSON array of rows"))?;
    if rows[3] != [0.0, 0.0, 0.0, 1.0] {
        return Err(bad("the last row must be 0 0 0 1"));
    }
    let m = row_major_to_dmat4(rows);
    if !m.determinant().is_finite() || m.determinant().abs() < 1e-12 {
        return Err(bad("the matrix is singular"));
    }
    Ok(m)
}

/// Raw label array indexed `[x, y, z]`; `origin_voxel` is the volume index of element `[0, 0, 0]`.
#[allow(clippy::too_many_arguments)]
fn export_npy(
    ws: &Workspace,
    branch: &str,
    output: &Path,
    rev: u64,
    man: &RevisionManifest,
    dtype: ExportDtype,
    bbox: Option<VoxelBox>,
    started: Instant,
) -> Result<Value> {
    let dims = man.geometry.dimensions;
    let bb = match bbox {
        Some(b) => b
            .clamped(dims)
            .ok_or_else(|| MaskctlError::usage("--box is outside volume bounds"))?,
        None => VoxelBox::full(dims),
    };
    let roi = man.load_roi(&ws.objects_dir(), bb)?;
    let shape = roi.size();
    let max = roi.data.iter().copied().max().unwrap_or(0);
    let out_dtype = dtype.resolve(max)?;
    let [nx, ny, nz] = shape;
    let c_order = (0..nx).flat_map(|x| {
        let data = &roi.data;
        (0..ny).flat_map(move |y| (0..nz).map(move |z| data[x + nx * (y + ny * z)]))
    });
    match out_dtype {
        StorageDtype::U8 => {
            let data: Vec<u8> = c_order.map(|v| v as u8).collect();
            write_npy_u8(output, shape, &data)?;
        }
        StorageDtype::U16 => {
            let data: Vec<u16> = c_order.collect();
            write_npy_u16(output, shape, &data)?;
        }
    }
    let abs = std::fs::canonicalize(output).unwrap_or_else(|_| output.to_path_buf());
    Ok(json!({
        "output": abs.to_string_lossy(),
        "revision": rev,
        "branch": branch,
        "format": "npy",
        "dtype": out_dtype,
        "shape": shape,
        "origin_voxel": bb.min,
        "spacing_mm": man.geometry.spacing,
        "bytes": std::fs::metadata(output)?.len(),
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

// --------------------------------------------------------------------------- Parallel work

pub fn branch_create(
    ws: &Workspace,
    name: &str,
    from: Option<&str>,
    owner: Option<String>,
    claim: Option<String>,
) -> Result<Value> {
    Ok(serde_json::to_value(create_branch(
        ws, name, from, owner, claim,
    )?)?)
}

pub fn branch_list(ws: &Workspace) -> Result<Value> {
    Ok(json!({ "branches": list_branches(ws)? }))
}

pub fn branch_switch(ws: &Workspace, name: &str) -> Result<Value> {
    ws.set_default_branch(name)?;
    let b = ws.branch_ref(name)?;
    Ok(json!({ "default_branch": b.name, "head": b.head }))
}

pub fn branch_delete(ws: &Workspace, name: &str) -> Result<Value> {
    delete_branch(ws, name)?;
    Ok(json!({ "deleted": name }))
}

#[allow(clippy::too_many_arguments)]
pub fn claim_set(
    ws: &Workspace,
    branch: &str,
    name: &str,
    owner: String,
    box_ijk: Option<VoxelBox>,
    world_box: Option<([f64; 3], [f64; 3])>,
    labels_spec: Option<&str>,
    allow_overlap: bool,
) -> Result<Value> {
    let resolved_box = if let Some(b) = box_ijk {
        Some(b)
    } else if let Some((wmin, wmax)) = world_box {
        let head = ws.resolve_rev(branch, None)?;
        let man = ws.manifest(head)?;
        man.geometry.world_bounds_to_voxel_box(wmin, wmax)
    } else {
        None
    };
    let labels = match labels_spec {
        Some(s) => ws.resolve_label_list(s)?,
        None => Vec::new(),
    };
    let c = set_claim(ws, name, owner, resolved_box, labels, allow_overlap)?;
    Ok(serde_json::to_value(c)?)
}

pub fn claim_list(ws: &Workspace) -> Result<Value> {
    Ok(json!({ "claims": list_claims(ws)? }))
}

pub fn claim_release(ws: &Workspace, name: &str) -> Result<Value> {
    release_claim(ws, name)?;
    Ok(json!({ "released": name }))
}

pub fn merge(
    ws: &Workspace,
    source_branch: &str,
    target_branch: &str,
    strategy: MergeStrategy,
    dry_run: bool,
) -> Result<Value> {
    let res = merge_branch(ws, source_branch, target_branch, strategy, dry_run)?;
    if !res.merged && res.conflict_voxels > 0 {
        let sel = Selection::from_coords(
            "merge.conflicts".to_string(),
            false,
            Some(target_branch.to_string()),
            res.target_rev,
            &res.conflict_coords,
            vec![],
        );
        save_selection(ws, target_branch, &sel)?;
        return Err(MaskctlError::rejected(
            "merge_conflict",
            format!(
                "merge of {source_branch:?} into {target_branch:?} has {} conflicting voxels (saved as selection 'merge.conflicts')",
                res.conflict_voxels
            ),
            json!({
                "source_branch": source_branch,
                "target_branch": target_branch,
                "base_rev": res.base_rev,
                "conflict_voxels": res.conflict_voxels,
                "conflict_bbox": res.conflict_bbox,
                "selection": "merge.conflicts",
                "inspect_cmd": "maskctl slice --ortho --selection merge.conflicts --grid",
                "resolve_hint": format!("maskctl merge {source_branch} --into {target_branch} --strategy theirs|ours|union"),
            }),
        ));
    }
    Ok(serde_json::to_value(res)?)
}

pub fn patch_export(
    ws: &Workspace,
    branch: &str,
    from_rev: Option<u64>,
    to_rev: Option<u64>,
    output: &Path,
) -> Result<Value> {
    let bref = ws.branch_ref(branch)?;
    let from = from_rev.unwrap_or(bref.base);
    let to = to_rev.unwrap_or(bref.head);
    Ok(serde_json::to_value(export_patch(
        ws, branch, from, to, output,
    )?)?)
}

pub fn patch_apply(
    ws: &Workspace,
    branch: &str,
    patch_path: &Path,
    strategy: MergeStrategy,
    dry_run: bool,
) -> Result<Value> {
    let res = apply_patch(ws, branch, patch_path, strategy, dry_run)?;
    if !res.applied && res.conflict_voxels > 0 {
        let head = ws.resolve_rev(branch, None)?;
        let sel = Selection::from_coords(
            "merge.conflicts".to_string(),
            false,
            Some(branch.to_string()),
            head,
            &res.conflict_coords,
            vec![],
        );
        save_selection(ws, branch, &sel)?;
        return Err(MaskctlError::rejected(
            "patch_conflict",
            format!(
                "patch apply has {} conflicting voxels (saved as selection 'merge.conflicts')",
                res.conflict_voxels
            ),
            json!({
                "conflict_voxels": res.conflict_voxels,
                "conflict_bbox": res.conflict_bbox,
                "selection": "merge.conflicts",
            }),
        ));
    }
    Ok(serde_json::to_value(res)?)
}

// --------------------------------------------------------------------------- Inspect: Render, Slice, Pick, Profile, Query

#[allow(clippy::too_many_arguments)]
pub fn render(
    ws: &Workspace,
    branch: &str,
    mode: RenderMode,
    view: &str,
    selection_name: Option<&str>,
    target_voxel: Option<[f64; 3]>,
    target_world: Option<[f64; 3]>,
    azimuth: Option<f64>,
    elevation: Option<f64>,
    radius_mm: Option<f64>,
    size: u32,
    only_labels: Option<&str>,
    hide_labels: Option<&str>,
    ghost_labels: Option<&str>,
    clip_radius_mm: Option<f64>,
    clip_box: Option<VoxelBox>,
    cut_plane: Option<(&str, f64, &str)>,
    compare_rev: Option<u64>,
    against_rev: Option<u64>,
    auto: bool,
    perspective: bool,
    free_camera: Option<FreeCamera>,
    ticks: bool,
    rev: Option<u64>,
    output: Option<&Path>,
) -> Result<Value> {
    let started = Instant::now();
    let r = ws.resolve_rev(branch, rev)?;
    let man = ws.manifest(r)?;

    let sel = selection_name
        .map(|s| load_selection(ws, branch, s))
        .transpose()?;

    let only = only_labels.map(|s| ws.resolve_label_list(s)).transpose()?;
    let hide = hide_labels
        .map(|s| ws.resolve_label_list(s))
        .transpose()?
        .unwrap_or_default();
    let ghost = ghost_labels
        .map(|s| ws.resolve_label_list(s))
        .transpose()?
        .unwrap_or_default();

    let cut = match cut_plane {
        Some((ax_s, pos, side)) => {
            let ax = man.geometry.resolve_axis(ax_s)?;
            let keep_gt = match side {
                "+" | "pos" | "above" | "gt" => true,
                "-" | "neg" | "below" | "lt" => false,
                _ => {
                    return Err(MaskctlError::usage("--cut-plane side must be '+' or '-'"));
                }
            };
            Some((ax, pos, keep_gt))
        }
        None => None,
    };

    // Determine framing AABB from selection, clip_box, only_labels, or whole foreground.
    let frame_box = if let Some(ref s) = sel
        && let Some(sb) = s.meta.bbox
    {
        sb
    } else if let Some(cb) = clip_box {
        cb
    } else if let Some(ref ls) = only {
        label_bbox(&man, ls).unwrap_or_else(|| VoxelBox::full(man.geometry.dimensions))
    } else {
        man.foreground_bbox()
            .unwrap_or_else(|| VoxelBox::full(man.geometry.dimensions))
    };

    let (wmin_a, wmax_a) = man.geometry.voxel_box_to_world_bounds(frame_box);
    let wmin = DVec3::from_array(wmin_a);
    let wmax = DVec3::from_array(wmax_a);
    let focus = if let Some(fc) = free_camera {
        DVec3::from_array(man.geometry.voxel_to_world(fc.voxel))
    } else if let Some(tw) = target_world {
        DVec3::from_array(tw)
    } else if let Some(tv) = target_voxel {
        DVec3::from_array(man.geometry.voxel_to_world(tv))
    } else {
        0.5 * (wmin + wmax)
    };
    let box_radius = (0.5 * (wmax - wmin).length()).max(2.0);
    let frame_radius = radius_mm.unwrap_or(box_radius);

    let filter = VisibilityFilter {
        only_labels: only,
        hide_labels: hide,
        ghost_labels: ghost,
        clip_box,
        clip_sphere_world: clip_radius_mm.map(|cr| (focus.to_array(), cr)),
        cut_plane: cut,
    };

    let against_man = if mode == RenderMode::Diff {
        let ag_rev = against_rev
            .or_else(|| ws.meta(r).ok().and_then(|m| m.parents.first().copied()))
            .unwrap_or(0);
        Some(ws.manifest(ag_rev)?)
    } else {
        None
    };

    let scene = RayScene::build(
        ws,
        man.clone(),
        filter.clone(),
        mode,
        sel.as_ref(),
        against_man,
    )?;

    let (cams, cols) = if let Some(fc) = free_camera {
        let (fwd, up) = fc.directions();
        let ahead = scene.trace_ray(focus, fwd);
        let at = fc.voxel.map(|v| v.round());
        if let Some(hit) = &ahead
            && hit.voxel.map(f64::from) == at
        {
            return Err(MaskctlError::usage(format!(
                "--camera {:?} is inside label {}; move it into open space or hide that label",
                fc.voxel, hit.label
            )));
        }
        // Focus on what the view center shows, so the scale bar is true there.
        let distance = ahead.map_or(10.0, |h| (h.hit_world - focus).length().max(1e-3));
        let cam = Camera {
            position: focus.to_array(),
            focal_point: (focus + fwd * distance).to_array(),
            view_up: up.to_array(),
            parallel: false,
            parallel_scale: 1.0,
            view_angle_deg: fc.fov_deg,
            width: size,
            height: size,
        };
        let label = format!("yaw {:.0} pitch {:.0}", fc.yaw_deg, fc.pitch_deg);
        (vec![("camera".to_string(), label, cam)], 1usize)
    } else if auto || view == "view" || azimuth.is_some() || elevation.is_some() {
        let (az, el) = if auto {
            auto_camera_angles(&scene, focus, frame_radius)
        } else {
            (azimuth.unwrap_or(0.0), elevation.unwrap_or(0.0))
        };
        let (to_cam, up) = direction_from_angles(az, el);
        let half_h = radius_mm.unwrap_or_else(|| fit_half_height(wmin, wmax, to_cam, up, 1.15));
        let clr = (wmax - wmin).length() * 1.6 + 20.0;
        let cam = look_at(focus, to_cam, up, half_h, size, size, clr, !perspective);
        (
            vec![("view".to_string(), format!("az {az:.0} el {el:.0}"), cam)],
            1usize,
        )
    } else if view == "orbit" {
        let az = azimuth.unwrap_or(0.0);
        let el = elevation.unwrap_or(0.0);
        let (to_cam, up) = direction_from_angles(az, el);
        let half_h = radius_mm.unwrap_or_else(|| fit_half_height(wmin, wmax, to_cam, up, 1.2));
        let clr = (wmax - wmin).length() * 1.6 + 20.0;
        (
            orbit_cameras(focus, az, el, half_h, clr, size, !perspective),
            3usize,
        )
    } else {
        (overview_cameras(wmin, wmax, size), 3usize)
    };

    let mut tiles = Vec::new();
    let mut tile_revs = Vec::new();
    if let Some(cmp_rev) = compare_rev {
        let cmp_man = ws.manifest(cmp_rev)?;
        let cmp_scene = RayScene::build(ws, cmp_man, filter.clone(), mode, sel.as_ref(), None)?;
        for (name, label, cam) in cams {
            tiles.push(Tile3D {
                name: format!("rev{cmp_rev}_{name}"),
                label: format!("rev {cmp_rev}: {label}"),
                camera: cam.clone(),
                image: cmp_scene.render_tile(&cam, mode),
                subtitle: None,
                clip_box: None,
            });
            tile_revs.push(cmp_rev);
            tiles.push(Tile3D {
                name: format!("rev{r}_{name}"),
                label: format!("rev {r}: {label}"),
                camera: cam.clone(),
                image: scene.render_tile(&cam, mode),
                subtitle: None,
                clip_box: None,
            });
            tile_revs.push(r);
        }
    } else {
        for (name, label, cam) in cams {
            let img = scene.render_tile(&cam, mode);
            tiles.push(Tile3D {
                name,
                label,
                camera: cam,
                image: img,
                subtitle: None,
                clip_box: None,
            });
            tile_revs.push(r);
        }
    }

    let legend = build_legend(ws, &scene, mode)?;
    let final_cols = if compare_rev.is_some() { 2 } else { cols };
    let header = format!(
        "maskctl rev {r} ({branch}) | mode={} | {}",
        mode.as_str(),
        man.geometry.orientation_string()
    );
    let (sheet, sidecar_tiles) = compose_3d_sheet(
        &tiles,
        &tile_revs,
        final_cols,
        &header,
        &man.geometry.units,
        ticks,
        &legend,
    );

    let view = if free_camera.is_some() {
        "camera"
    } else {
        view
    };
    let png_path: PathBuf = match output {
        Some(p) => p.to_path_buf(),
        None => ws.next_render_path(&format!("{view}-{}-r{r}", mode.as_str())),
    };
    let sidecar = RenderSidecar::Render3D {
        revision: r,
        branch: branch.to_string(),
        mode: mode.as_str().to_string(),
        image: png_path.to_string_lossy().into(),
        width: sheet.width,
        height: sheet.height,
        filter,
        tiles: sidecar_tiles,
    };
    let (abs_img, abs_meta) = save_with_sidecar(&sheet, &png_path, &sidecar)?;

    Ok(json!({
        "revision": r,
        "branch": branch,
        "mode": mode.as_str(),
        "view": view,
        "image": abs_img.to_string_lossy(),
        "meta": abs_meta.to_string_lossy(),
        "width": sheet.width,
        "height": sheet.height,
        "tiles": tiles.len(),
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

fn diff_legend() -> Vec<LegendEntry> {
    [
        ("added", [56, 224, 96]),
        ("removed", [235, 65, 65]),
        ("relabeled", [245, 195, 55]),
    ]
    .map(|(label, color)| LegendEntry {
        label: label.into(),
        color,
    })
    .into()
}

fn build_legend(ws: &Workspace, scene: &RayScene, mode: RenderMode) -> Result<Vec<LegendEntry>> {
    match mode {
        RenderMode::Labels => {
            let cfg = ws.config()?;
            Ok(cfg
                .labels
                .values()
                .map(|l| LegendEntry {
                    label: format!("{}:{}", l.id, l.name),
                    color: l.color,
                })
                .collect())
        }
        RenderMode::Diff => Ok(diff_legend()),
        RenderMode::Jumps => Ok(vec![
            LegendEntry {
                label: "0-1 vox".into(),
                color: [168, 173, 184],
            },
            LegendEntry {
                label: "2 vox".into(),
                color: [250, 220, 60],
            },
            LegendEntry {
                label: "3 vox".into(),
                color: [250, 128, 36],
            },
            LegendEntry {
                label: "4+ vox".into(),
                color: [235, 36, 46],
            },
        ]),
        RenderMode::Thickness => Ok(vec![
            LegendEntry {
                label: "<1mm".into(),
                color: [235, 41, 51],
            },
            LegendEntry {
                label: "1-2mm".into(),
                color: [250, 153, 41],
            },
            LegendEntry {
                label: "2-3.5mm".into(),
                color: [240, 224, 76],
            },
            LegendEntry {
                label: ">3.5mm".into(),
                color: [115, 179, 230],
            },
        ]),
        RenderMode::Claims => Ok(scene
            .claims
            .iter()
            .enumerate()
            .map(|(i, c)| LegendEntry {
                label: format!("{} ({})", c.name, c.owner),
                color: default_label_color((i as u16) + 2),
            })
            .collect()),
        RenderMode::Branches => {
            let mut out: Vec<LegendEntry> = scene
                .branch_names
                .iter()
                .enumerate()
                .map(|(i, b)| LegendEntry {
                    label: b.clone(),
                    color: default_label_color((i as u16) + 2),
                })
                .collect();
            if !out.is_empty() {
                out.push(LegendEntry {
                    label: "overlap".into(),
                    color: [242, 46, 217],
                });
            }
            Ok(out)
        }
        _ => Ok(Vec::new()),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn slice(
    ws: &Workspace,
    branch: &str,
    axis_str: Option<&str>,
    at: Option<u32>,
    at_mm: Option<f64>,
    range: Option<(u32, u32)>,
    step: Option<u32>,
    count: Option<usize>,
    ortho: bool,
    at_xyz: Option<[u32; 3]>,
    selection_name: Option<&str>,
    crop_box: Option<VoxelBox>,
    only_labels: Option<&str>,
    hide_labels: Option<&str>,
    tile_size: u32,
    grid: bool,
    ghost_adjacent: bool,
    overlay_jumps: bool,
    against_rev: Option<u64>,
    compare_rev: Option<u64>,
    image: Option<&str>,
    window: Option<[f32; 2]>,
    ascii: bool,
    rev: Option<u64>,
    output: Option<&Path>,
) -> Result<Value> {
    let started = Instant::now();
    let r = ws.resolve_rev(branch, rev)?;
    let man = ws.manifest(r)?;
    let dims = man.geometry.dimensions;

    let sel = selection_name
        .map(|s| load_selection(ws, branch, s))
        .transpose()?;
    let focus_box = crop_box
        .or_else(|| {
            sel.as_ref()
                .and_then(|s| s.meta.bbox.map(|b| b.padded(8, dims)))
        })
        .or_else(|| man.foreground_bbox().map(|b| b.padded(4, dims)))
        .unwrap_or_else(|| VoxelBox::full(dims));

    let only = only_labels.map(|s| ws.resolve_label_list(s)).transpose()?;
    let hide = hide_labels
        .map(|s| ws.resolve_label_list(s))
        .transpose()?
        .unwrap_or_default();
    let against_man = against_rev.map(|ar| ws.manifest(ar)).transpose()?;
    // Panels per slice: the compared revision first, then the current one.
    let mut panels = vec![(r, man.clone())];
    if let Some(cr) = compare_rev {
        let cmp = ws.manifest(cr)?;
        if cmp.geometry.dimensions != dims {
            return Err(MaskctlError::usage(format!(
                "--compare revision {cr} has a different grid than revision {r}"
            )));
        }
        panels.insert(0, (cr, cmp));
    }
    let underlay = match image {
        Some(name) => {
            let meta = load_image_meta(ws, name)?;
            let window = window.unwrap_or([meta.min, meta.max]);
            if window[0] >= window[1] {
                return Err(MaskctlError::usage("--window LO must be < HI"));
            }
            Some(ImageUnderlay {
                image: name.to_string(),
                window,
            })
        }
        None => None,
    };
    let cfg = ws.config()?;
    let colors: BTreeMap<u16, [u8; 3]> = cfg.labels.iter().map(|(&k, v)| (k, v.color)).collect();

    if ortho {
        let c = at_xyz.unwrap_or_else(|| {
            let fc = focus_box.center();
            [
                fc[0].round().clamp(0.0, (dims[0] - 1) as f64) as u32,
                fc[1].round().clamp(0.0, (dims[1] - 1) as f64) as u32,
                fc[2].round().clamp(0.0, (dims[2] - 1) as f64) as u32,
            ]
        });
        let mut tiles = Vec::new();
        for ((rev, man), (ax, u_rng, v_rng, ch)) in panels.iter().flat_map(|p| {
            [
                (
                    2usize,
                    [focus_box.min[0], focus_box.max[0]],
                    [focus_box.min[1], focus_box.max[1]],
                    [c[0], c[1]],
                ),
                (
                    1usize,
                    [focus_box.min[0], focus_box.max[0]],
                    [focus_box.min[2], focus_box.max[2]],
                    [c[0], c[2]],
                ),
                (
                    0usize,
                    [focus_box.min[1], focus_box.max[1]],
                    [focus_box.min[2], focus_box.max[2]],
                    [c[1], c[2]],
                ),
            ]
            .map(|view| (p, view))
        }) {
            let opts = SliceRenderOptions {
                tile_size,
                u_range: Some(u_rng),
                v_range: Some(v_rng),
                only_labels: only.clone(),
                hide_labels: hide.clone(),
                grid,
                ghost_adjacent,
                overlay_jumps,
                crosshair: Some(ch),
                rev: *rev,
                rev_in_label: compare_rev.is_some(),
                underlay: underlay.clone(),
            };
            tiles.push(render_slice_tile(
                ws,
                man,
                against_man.as_ref(),
                ax,
                c[ax].min(dims[ax] - 1),
                &opts,
                &colors,
            )?);
        }
        let legend: Vec<LegendEntry> = cfg
            .labels
            .values()
            .map(|l| LegendEntry {
                label: format!("{}:{}", l.id, l.name),
                color: l.color,
            })
            .collect();
        let header = format!(
            "maskctl ortho rev {r} ({branch}) at voxel [{}, {}, {}]",
            c[0], c[1], c[2]
        );
        let (sheet, metas) = compose_slice_sheet(&tiles, 3, &header, &legend);
        let png = output
            .map(Path::to_path_buf)
            .unwrap_or_else(|| ws.next_render_path(&format!("ortho-r{r}")));
        let sc = RenderSidecar::Slice2D {
            revision: r,
            branch: branch.to_string(),
            image: png.to_string_lossy().into(),
            width: sheet.width,
            height: sheet.height,
            tiles: metas,
        };
        let (abs_img, abs_meta) = save_with_sidecar(&sheet, &png, &sc)?;
        return Ok(json!({
            "revision": r,
            "branch": branch,
            "ortho": true,
            "center_voxel": c,
            "image": abs_img.to_string_lossy(),
            "meta": abs_meta.to_string_lossy(),
            "width": sheet.width,
            "height": sheet.height,
            "seconds": started.elapsed().as_secs_f64(),
        }));
    }

    let ax = man.geometry.resolve_axis(axis_str.unwrap_or("z"))?;
    let (u_rng, v_rng) = match ax {
        0 => (
            [focus_box.min[1], focus_box.max[1]],
            [focus_box.min[2], focus_box.max[2]],
        ),
        1 => (
            [focus_box.min[0], focus_box.max[0]],
            [focus_box.min[2], focus_box.max[2]],
        ),
        _ => (
            [focus_box.min[0], focus_box.max[0]],
            [focus_box.min[1], focus_box.max[1]],
        ),
    };

    let indices: Vec<u32> = if let Some((lo, hi)) = range {
        let lo = lo.min(dims[ax] - 1);
        let hi = hi.min(dims[ax] - 1);
        if lo > hi {
            return Err(MaskctlError::usage("--range LO must be <= HI"));
        }
        if let Some(st) = step {
            let st = st.max(1);
            (lo..=hi).step_by(st as usize).take(16).collect()
        } else {
            let n = count.unwrap_or(9).clamp(1, 16);
            if n == 1 || lo == hi {
                vec![(lo + hi) / 2]
            } else {
                (0..n)
                    .map(|i| lo + ((hi - lo) as f64 * i as f64 / (n - 1) as f64).round() as u32)
                    .collect()
            }
        }
    } else if let Some(n) = count {
        let lo = focus_box.min[ax];
        let hi = focus_box.max[ax];
        let n = n.clamp(1, 16);
        if n == 1 || lo == hi {
            vec![(lo + hi) / 2]
        } else {
            (0..n)
                .map(|i| lo + ((hi - lo) as f64 * i as f64 / (n - 1) as f64).round() as u32)
                .collect()
        }
    } else if let Some(mm) = at_mm {
        let mut w = man.geometry.voxel_to_world(focus_box.center());
        let (wa, _) = man.geometry.axis_codes[ax].world_axis_sign();
        w[wa] = mm;
        let v = man.geometry.world_to_voxel(w);
        vec![v[ax].round().clamp(0.0, (dims[ax] - 1) as f64) as u32]
    } else if let Some(idx) = at {
        vec![idx.min(dims[ax] - 1)]
    } else {
        vec![
            focus_box.center()[ax]
                .round()
                .clamp(0.0, (dims[ax] - 1) as f64) as u32,
        ]
    };

    let mut opts = SliceRenderOptions {
        tile_size,
        u_range: Some(u_rng),
        v_range: Some(v_rng),
        only_labels: only,
        hide_labels: hide,
        grid,
        ghost_adjacent,
        overlay_jumps,
        crosshair: None,
        rev: r,
        rev_in_label: compare_rev.is_some(),
        underlay,
    };

    if ascii {
        let txt = render_slice_ascii(ws, &man, ax, indices[0], u_rng, v_rng, &opts)?;
        let ax_name = ["x", "y", "z"][ax];
        return Ok(json!({
            "revision": r,
            "axis": ax_name,
            "slice": indices[0],
            "ascii": txt,
        }));
    }

    let mut tiles = Vec::with_capacity(indices.len());
    for &idx in &indices {
        for (rev, panel) in &panels {
            opts.rev = *rev;
            tiles.push(render_slice_tile(
                ws,
                panel,
                against_man.as_ref(),
                ax,
                idx,
                &opts,
                &colors,
            )?);
        }
    }
    let cols = if compare_rev.is_some() {
        if indices.len() <= 3 { 2 } else { 4 }
    } else if tiles.len() <= 2 {
        tiles.len()
    } else if tiles.len() <= 4 {
        2
    } else if tiles.len() <= 9 {
        3
    } else {
        4
    };
    let mut legend: Vec<LegendEntry> = if against_man.is_some() {
        vec![
            LegendEntry {
                label: "added".into(),
                color: [65, 225, 105],
            },
            LegendEntry {
                label: "removed".into(),
                color: [235, 70, 70],
            },
            LegendEntry {
                label: "relabeled".into(),
                color: [245, 195, 55],
            },
        ]
    } else {
        cfg.labels
            .values()
            .map(|l| LegendEntry {
                label: format!("{}:{}", l.id, l.name),
                color: l.color,
            })
            .collect()
    };
    if opts.underlay.is_some() {
        legend.push(LegendEntry {
            label: "no image data".into(),
            color: NO_DATA_COLOR,
        });
    }

    let header = format!(
        "maskctl slice rev {r} ({branch}) | axis={} | {} tiles",
        ["x", "y", "z"][ax],
        tiles.len()
    );
    let (sheet, metas) = compose_slice_sheet(&tiles, cols, &header, &legend);
    let png = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| ws.next_render_path(&format!("slice-{}-r{r}", ["x", "y", "z"][ax])));
    let sc = RenderSidecar::Slice2D {
        revision: r,
        branch: branch.to_string(),
        image: png.to_string_lossy().into(),
        width: sheet.width,
        height: sheet.height,
        tiles: metas,
    };
    let (abs_img, abs_meta) = save_with_sidecar(&sheet, &png, &sc)?;
    let ax_name = ["x", "y", "z"][ax];
    Ok(json!({
        "revision": r,
        "branch": branch,
        "axis": ax_name,
        "slices": indices,
        "image": abs_img.to_string_lossy(),
        "meta": abs_meta.to_string_lossy(),
        "width": sheet.width,
        "height": sheet.height,
        "seconds": started.elapsed().as_secs_f64(),
    }))
}

pub fn pick(ws: &Workspace, meta_path: &Path, coords: &[f64]) -> Result<Value> {
    if coords.is_empty() || !coords.len().is_multiple_of(2) {
        return Err(MaskctlError::usage(
            "pick expects pairs of pixel coordinates: U V [U V ...]",
        ));
    }
    let sidecar = read_sidecar(meta_path)?;
    match sidecar {
        RenderSidecar::Render3D {
            revision,
            filter,
            tiles,
            mode,
            ..
        } => {
            // Pick the surface that the image shows.
            let smooth = mode == RenderMode::Smooth.as_str();
            let mut scenes = BTreeMap::new();
            let mut picks = Vec::new();
            for &[u, v] in coords.as_chunks::<2>().0 {
                let tile = tiles.iter().find(|t| {
                    let [x0, y0, w, h] = t.viewport;
                    u >= f64::from(x0)
                        && v >= f64::from(y0)
                        && u < f64::from(x0 + w)
                        && v < f64::from(y0 + h)
                });
                let Some(t) = tile else {
                    picks.push(json!({ "pixel": [u, v], "hit": false, "reason": "outside_tile" }));
                    continue;
                };
                let key = (t.rev, t.clip_box.map(|b| (b.min, b.max)));
                if let std::collections::btree_map::Entry::Vacant(e) = scenes.entry(key) {
                    let man = ws.manifest(t.rev)?;
                    let mut filter = filter.clone();
                    filter.clip_box = t.clip_box.or(filter.clip_box);
                    e.insert(RayScene::build(
                        ws,
                        man,
                        filter,
                        RenderMode::Smooth,
                        None,
                        None,
                    )?);
                }
                let sc = &scenes[&key];
                let lu = u - f64::from(t.viewport[0]);
                let lv = v - f64::from(t.viewport[1]);
                let (ro, rd) = t.camera.pixel_to_ray(lu, lv);
                let hit = if smooth {
                    sc.trace_surface(ro, rd)
                } else {
                    sc.trace_ray(ro, rd)
                };
                if let Some(hit) = hit
                    && hit.label > 0
                {
                    let sn = if smooth {
                        sc.surface_normal(hit.hit_voxel_f, hit.face_normal_voxel)
                    } else {
                        sc.smooth_normal_voxel(
                            hit.voxel[0] as i32,
                            hit.voxel[1] as i32,
                            hit.voxel[2] as i32,
                            hit.face_normal_voxel,
                        )
                    };
                    picks.push(json!({
                        "pixel": [u, v],
                        "tile": t.name,
                        "hit": true,
                        "voxel": hit.voxel,
                        "adjacent_air": hit.adjacent_air,
                        "world_mm": hit.hit_world.to_array(),
                        "label": hit.label,
                        "label_name": ws.label_name(hit.label),
                        "face_normal": hit.face_normal_voxel.to_array(),
                        "smooth_normal": sn.to_array(),
                    }));
                } else {
                    picks.push(json!({
                        "pixel": [u, v],
                        "tile": t.name,
                        "hit": false,
                        "reason": "background",
                    }));
                }
            }
            Ok(json!({ "revision": revision, "kind": "render3d", "picks": picks }))
        }
        RenderSidecar::Slice2D {
            revision, tiles, ..
        } => {
            let mut picks = Vec::new();
            for &[u, v] in coords.as_chunks::<2>().0 {
                let found = tiles
                    .iter()
                    .find_map(|t| pick_slice_tile(t, u, v).map(|p| (t, p)));
                let Some((t, vox)) = found else {
                    picks.push(json!({ "pixel": [u, v], "hit": false, "reason": "outside_slice" }));
                    continue;
                };
                let man = ws.manifest(t.rev)?;
                let roi = man.load_roi(&ws.objects_dir(), VoxelBox { min: vox, max: vox })?;
                let lbl = roi.data[0];
                let world = man.geometry.voxel_to_world([
                    f64::from(vox[0]),
                    f64::from(vox[1]),
                    f64::from(vox[2]),
                ]);
                picks.push(json!({
                    "pixel": [u, v],
                    "tile": t.name,
                    "hit": true,
                    "voxel": vox,
                    "world_mm": world,
                    "label": lbl,
                    "label_name": ws.label_name(lbl),
                }));
            }
            Ok(json!({ "revision": revision, "kind": "slice2d", "picks": picks }))
        }
    }
}

/// Exact 1D surface height profile along `along_axis` measuring `height_axis` (min or max edge)
/// at a fixed coordinate on the third axis — zero-image quantitative stair-step / jump check!
#[allow(clippy::too_many_arguments)]
pub fn profile(
    ws: &Workspace,
    branch: &str,
    height_axis_s: &str,
    along_axis_s: &str,
    fixed_coord: u32,
    range: Option<(u32, u32)>,
    side: &str,
    label_spec: Option<&str>,
    rev: Option<u64>,
) -> Result<Value> {
    let r = ws.resolve_rev(branch, rev)?;
    let man = ws.manifest(r)?;
    let h_ax = man.geometry.resolve_axis(height_axis_s)?;
    let a_ax = man.geometry.resolve_axis(along_axis_s)?;
    if h_ax == a_ax {
        return Err(MaskctlError::usage(
            "--axis and --along must be different axes",
        ));
    }
    let f_ax = 3 - h_ax - a_ax;
    let dims = man.geometry.dimensions;
    if fixed_coord >= dims[f_ax] {
        return Err(MaskctlError::usage(format!(
            "fixed coordinate {fixed_coord} out of bounds (< {})",
            dims[f_ax]
        )));
    }
    let target_lbl = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let (w, h, sl) = man.load_slice(&ws.objects_dir(), f_ax, fixed_coord)?;
    let (u_ax, _v_ax) = match f_ax {
        0 => (1usize, 2usize),
        1 => (0usize, 2usize),
        _ => (0usize, 1usize),
    };
    let (lo, hi) = range.unwrap_or((0, dims[a_ax] - 1));
    let hi = hi.min(dims[a_ax] - 1);
    let want_max = side.eq_ignore_ascii_case("max");

    let mut samples = Vec::new();
    let mut vals: Vec<Option<i32>> = Vec::new();
    for a in lo..=hi {
        let mut found: Option<u32> = None;
        for h_i in 0..dims[h_ax] {
            let (u, v) = if u_ax == a_ax {
                (a as usize, h_i as usize)
            } else {
                (h_i as usize, a as usize)
            };
            let lbl = sl[u + w * v];
            let ok = match target_lbl {
                Some(t) => lbl == t,
                None => lbl != 0,
            };
            if ok {
                found = Some(match found {
                    None => h_i,
                    Some(prev) => {
                        if want_max {
                            prev.max(h_i)
                        } else {
                            prev.min(h_i)
                        }
                    }
                });
            }
        }
        vals.push(found.map(|x| x as i32));
        samples.push((a, found));
    }
    let _ = h;

    let mut jumps_gt1 = 0usize;
    let mut max_step = 0i32;
    let mut rows = Vec::new();
    for idx in 0..samples.len() {
        let delta = if idx > 0
            && let (Some(prev), Some(cur)) = (vals[idx - 1], vals[idx])
        {
            let d = cur - prev;
            if d.abs() > 1 {
                jumps_gt1 += 1;
            }
            max_step = max_step.max(d.abs());
            Some(d)
        } else {
            None
        };
        if samples[idx].1.is_some() {
            rows.push(json!({
                "pos": samples[idx].0,
                "height": samples[idx].1,
                "delta": delta,
            }));
        }
    }

    let h_name = ["x", "y", "z"][h_ax];
    let a_name = ["x", "y", "z"][a_ax];
    let f_name = ["x", "y", "z"][f_ax];
    Ok(json!({
        "revision": r,
        "height_axis": h_name,
        "along_axis": a_name,
        "fixed_axis": f_name,
        "fixed_coord": fixed_coord,
        "side": if want_max { "max" } else { "min" },
        "samples": rows.len(),
        "jumps_gt1": jumps_gt1,
        "max_step": max_step,
        "profile": rows,
    }))
}

pub fn query_selection(
    ws: &Workspace,
    branch: &str,
    name: &str,
    include_voxels: bool,
    limit: usize,
    rev: Option<u64>,
) -> Result<Value> {
    let r = ws.resolve_rev(branch, rev)?;
    let man = ws.manifest(r)?;
    let sel = load_selection(ws, branch, name)?;
    let mut label_counts: BTreeMap<u16, u64> = BTreeMap::new();
    if let Some(bb) = sel.meta.bbox {
        let roi = man.load_roi(&ws.objects_dir(), bb)?;
        let smask = sel.to_mask(bb);
        for (&v, &m) in roi.data.iter().zip(smask.iter()) {
            if m {
                *label_counts.entry(v).or_insert(0) += 1;
            }
        }
    }
    let world_centroid = sel.meta.centroid.map(|c| man.geometry.voxel_to_world(c));
    let breakdown: Vec<Value> = label_counts
        .into_iter()
        .map(|(l, c)| json!({ "label": l, "name": ws.label_name(l), "voxels": c }))
        .collect();
    let mut out = json!({
        "selection": sel.meta.name,
        "shared": sel.meta.shared,
        "revision": r,
        "count": sel.meta.count,
        "bbox": sel.meta.bbox,
        "centroid": sel.meta.centroid,
        "world_centroid_mm": world_centroid,
        "labels": breakdown,
    });
    if include_voxels {
        out["voxels"] = json!(sel.sample_coords(limit));
        out["truncated"] = json!(sel.meta.count as usize > limit);
    }
    Ok(out)
}

// --------------------------------------------------------------------------- Selections

#[allow(clippy::too_many_arguments)]
pub fn select(
    ws: &Workspace,
    branch: &str,
    name: &str,
    step: SelectStep,
    rerun: bool,
    shared: bool,
) -> Result<Value> {
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let is_shared = shared || name.starts_with("region.");

    let (bbox, mask, ops) = if rerun {
        let old = load_selection(ws, branch, name)?;
        let mut cur: Option<Selection> = None;
        let mut last_box = VoxelBox {
            min: [0, 0, 0],
            max: [0, 0, 0],
        };
        let mut last_mask = Vec::new();
        for op_step in &old.meta.ops {
            let (bb, m) = evaluate_selection_step(ws, branch, &man, cur.as_ref(), op_step)?;
            cur = Some(Selection::from_mask(
                name.to_string(),
                is_shared,
                (!is_shared).then(|| branch.to_string()),
                head,
                bb,
                &m,
                Vec::new(),
            ));
            last_box = bb;
            last_mask = m;
        }
        (last_box, last_mask, old.meta.ops)
    } else {
        let existing = if step.mode != SelectMode::Replace {
            load_selection(ws, branch, name).ok()
        } else {
            None
        };
        let (bb, m) = evaluate_selection_step(ws, branch, &man, existing.as_ref(), &step)?;
        let mut ops = existing.map(|e| e.meta.ops).unwrap_or_default();
        ops.push(step);
        (bb, m, ops)
    };

    let sel = Selection::from_mask(
        name.to_string(),
        is_shared,
        (!is_shared).then(|| branch.to_string()),
        head,
        bbox,
        &mask,
        ops,
    );
    save_selection(ws, branch, &sel)?;
    Ok(json!({
        "selection": sel.meta.name,
        "shared": sel.meta.shared,
        "revision": head,
        "count": sel.meta.count,
        "bbox": sel.meta.bbox,
        "centroid": sel.meta.centroid,
        "world_centroid_mm": sel.meta.centroid.map(|c| man.geometry.voxel_to_world(c)),
    }))
}

pub fn selections_list(ws: &Workspace, branch: &str) -> Result<Value> {
    let list = list_selections(ws, branch)?;
    Ok(json!({ "branch": branch, "selections": list }))
}

// --------------------------------------------------------------------------- Unified `scan`

#[allow(clippy::too_many_arguments)]
pub fn scan(
    ws: &Workspace,
    branch: &str,
    kind: Option<&str>,
    within: Option<&str>,
    box_ijk: Option<VoxelBox>,
    labels_spec: Option<&str>,
    axis_str: Option<&str>,
    min_jump: f32,
    max_jump: f32,
    min_run: usize,
    min_mm: f64,
    max_area_mm2: Option<f64>,
    min_voxels: Option<u64>,
    max_radius_mm: Option<f64>,
    image: Option<&str>,
    against: Option<u64>,
    ranges: [Option<[f32; 2]>; 2],
    min_thickness_mm: Option<f64>,
    limit: usize,
    reference_rev: Option<u64>,
    out_dir: Option<&Path>,
    rev: Option<u64>,
) -> Result<Value> {
    let r = ws.resolve_rev(branch, rev)?;
    let Some(kind) = kind else {
        return build_qa_report(ws, r, reference_rev, out_dir);
    };
    let man = ws.manifest(r)?;
    let labels = labels_spec.map(|s| ws.resolve_label_list(s)).transpose()?;
    let roi_box = if let Some(b) = box_ijk {
        Some(b)
    } else if let Some(sel_name) = within {
        load_selection(ws, branch, sel_name)?.meta.bbox
    } else {
        None
    };

    match kind.to_ascii_lowercase().as_str() {
        "jumps" => {
            let ax = match axis_str {
                None | Some("auto") => JumpAxis::Auto,
                Some(s) => JumpAxis::Axis(man.geometry.resolve_axis(s)?),
            };
            Ok(serde_json::to_value(scan_jumps(
                ws,
                branch,
                r,
                &man,
                labels.as_deref(),
                roi_box,
                ax,
                min_jump,
                max_jump,
                limit,
            )?)?)
        }
        "stairsteps" => {
            let ax = man.geometry.resolve_axis(axis_str.unwrap_or("z"))?;
            Ok(serde_json::to_value(scan_stairsteps(
                ws,
                branch,
                r,
                &man,
                labels.as_deref(),
                roi_box,
                ax,
                min_run,
                limit,
            )?)?)
        }
        "islands" | "components" => Ok(serde_json::to_value(scan_islands(
            ws,
            branch,
            r,
            &man,
            labels.as_deref(),
            roi_box,
            min_voxels,
            limit,
        )?)?),
        "cavities" => Ok(serde_json::to_value(scan_cavities(
            ws,
            branch,
            r,
            &man,
            labels.as_deref(),
            roi_box,
            limit,
        )?)?),
        "thin" => Ok(serde_json::to_value(scan_thin(
            ws,
            branch,
            r,
            &man,
            labels.as_deref(),
            roi_box,
            min_mm,
            limit,
        )?)?),
        "spikes" | "spurs" | "pinches" => Ok(serde_json::to_value(scan_spikes(
            ws,
            branch,
            r,
            &man,
            labels.as_deref(),
            roi_box,
            limit,
        )?)?),
        "necks" => Ok(serde_json::to_value(scan_necks(
            ws,
            branch,
            r,
            &man,
            labels.as_deref(),
            roi_box,
            max_area_mm2,
            min_voxels.unwrap_or(100) as usize,
            limit,
        )?)?),
        "openings" => Ok(serde_json::to_value(scan_openings(
            ws,
            branch,
            r,
            &man,
            labels.as_deref(),
            roi_box,
            max_radius_mm,
            image,
            against,
            limit,
        )?)?),
        "unwalled" => {
            let (Some(image), [Some(a), Some(b)]) = (image, ranges) else {
                return Err(MaskctlError::usage(
                    "scan unwalled needs --image, --range-a, and --range-b",
                ));
            };
            Ok(serde_json::to_value(scan_unwalled(
                ws,
                branch,
                r,
                &man,
                labels.as_deref(),
                roi_box,
                Materials {
                    image,
                    a,
                    b,
                    min_thickness_mm,
                },
                limit,
            )?)?)
        }
        "contacts" => Ok(serde_json::to_value(scan_contacts(
            ws, branch, r, &man, roi_box, limit,
        )?)?),
        "symmetry" => {
            let plane = estimate_symmetry_plane(ws, &man, labels.as_deref())?;
            Ok(json!({ "revision": r, "plane": plane }))
        }
        "asymmetry" => Ok(serde_json::to_value(scan_asymmetry(
            ws,
            branch,
            r,
            &man,
            labels.as_deref(),
            roi_box,
            limit,
        )?)?),
        other => Err(MaskctlError::usage(format!(
            "unknown scan kind {other:?}: use jumps, stairsteps, islands, cavities, thin, necks, openings, unwalled, spikes, contacts, symmetry, or asymmetry"
        ))),
    }
}

/// Name of the selection that holds the last route found by `path`.
const ROUTE_SELECTION: &str = "path.route";

/// `image` repeats the same search on a reference image: its name and the range of open values.
pub fn path(
    ws: &Workspace,
    branch: &str,
    spec: &PathSpec,
    image: Option<(&str, [f32; 2])>,
    rev: Option<u64>,
) -> Result<Value> {
    let started = Instant::now();
    let r = ws.resolve_rev(branch, rev)?;
    let man = ws.manifest(r)?;
    let res = find_path(ws, branch, &man, spec, Space::Labels)?;
    if let Some(route) = &res.route {
        save_scan_selection(ws, branch, r, ROUTE_SELECTION, &route.voxels)?;
    }
    let mut out = path_json(&man, &res);
    if let Some((name, [lo, hi])) = image {
        crate::images::load_image_meta(ws, name)?;
        // An endpoint can be closed in the image alone; that must not hide the labelmap's result.
        let mut side = match find_path(ws, branch, &man, spec, Space::Image { name, lo, hi }) {
            Ok(res) => {
                let mut side = path_json(&man, &res);
                side["no_data_voxels"] = json!(res.no_data);
                side
            }
            Err(e) => json!({ "error": e.to_string() }),
        };
        side["name"] = json!(name);
        side["open_range"] = json!([lo, hi]);
        out["image"] = side;
    }
    out["revision"] = json!(r);
    out["selection"] = json!(res.route.is_some().then_some(ROUTE_SELECTION));
    out["seconds"] = json!(started.elapsed().as_secs_f64());
    Ok(out)
}

// --------------------------------------------------------------------------- Saved checks

pub fn check_add(ws: &Workspace, branch: &str, name: &str, check: Check) -> Result<Value> {
    add_check(ws, branch, name, check)
}

pub fn check_list(ws: &Workspace) -> Result<Value> {
    list_checks(ws)
}

pub fn check_rm(ws: &Workspace, name: &str) -> Result<Value> {
    remove_check(ws, name)
}

pub fn check_run(
    ws: &Workspace,
    branch: &str,
    rev: Option<u64>,
    names: &[String],
    against: Option<u64>,
) -> Result<Value> {
    run_checks(ws, branch, rev, names, against)
}

// --------------------------------------------------------------------------- Edit lock & landmarks

pub fn lock_cmd(
    ws: &Workspace,
    branch: &str,
    max_deviation_mm: Option<f64>,
    reference: Option<u64>,
    protect_labels_spec: Vec<String>,
    protect_selections: Vec<String>,
    off: bool,
) -> Result<Value> {
    if off {
        clear_lock(ws)?;
        return Ok(json!({ "lock": null }));
    }
    if let Some(d) = max_deviation_mm {
        let mut lbls = Vec::new();
        for s in protect_labels_spec {
            lbls.extend(ws.resolve_label_list(&s)?);
        }
        let l = set_lock(ws, branch, d, reference, lbls, protect_selections)?;
        return Ok(json!({ "lock": l }));
    }
    if reference.is_some() || !protect_labels_spec.is_empty() || !protect_selections.is_empty() {
        return Err(MaskctlError::usage(
            "setting a lock needs --max-deviation-mm; nothing was locked",
        ));
    }
    let cfg = ws.config()?;
    Ok(json!({ "lock": cfg.lock }))
}

pub fn landmark_set(
    ws: &Workspace,
    branch: &str,
    name: &str,
    at_voxel: Option<[f64; 3]>,
    at_world: Option<[f64; 3]>,
    snap_radius: u32,
) -> Result<Value> {
    let head = ws.resolve_rev(branch, None)?;
    let vox = if let Some(v) = at_voxel {
        v
    } else if let Some(w) = at_world {
        ws.manifest(head)?.geometry.world_to_voxel(w)
    } else {
        return Err(MaskctlError::usage("give --at X Y Z or --at-world X Y Z"));
    };
    let lm = set_landmark(ws, head, name, vox, snap_radius)?;
    Ok(serde_json::to_value(lm)?)
}

pub fn landmark_list(ws: &Workspace) -> Result<Value> {
    Ok(json!({ "landmarks": load_landmarks(ws)? }))
}

pub fn landmark_rm(ws: &Workspace, name: &str) -> Result<Value> {
    remove_landmark(ws, name)?;
    Ok(json!({ "removed": name }))
}

pub fn landmark_measure(ws: &Workspace, between: Option<(&str, &str)>) -> Result<Value> {
    measure_landmarks(ws, between)
}

pub fn landmark_export(ws: &Workspace, output: &Path, coord_system: &str) -> Result<Value> {
    export_slicer_mrk(ws, output, coord_system)
}

// --------------------------------------------------------------------------- Reference images

pub fn image_add(
    ws: &Workspace,
    branch: &str,
    name: &str,
    file: &Path,
    no_data: Option<f32>,
) -> Result<Value> {
    let man = ws.manifest(ws.resolve_rev(branch, None)?)?;
    add_image(ws, &man.geometry, name, file, no_data)
}

pub fn image_list(ws: &Workspace, branch: &str) -> Result<Value> {
    let man = ws.manifest(ws.resolve_rev(branch, None)?)?;
    list_images(ws, &man.geometry)
}

pub fn image_rm(ws: &Workspace, name: &str) -> Result<Value> {
    remove_image(ws, name)
}

// --------------------------------------------------------------------------- Editing Operators

#[allow(clippy::too_many_arguments)]
pub fn destep(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    axis_str: &str,
    mut params: DestepParams,
    sweep: Option<&str>,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    if axis_str.eq_ignore_ascii_case("auto") {
        params.isotropic = true;
        params.axis = 2;
    } else {
        params.axis = man.geometry.resolve_axis(axis_str)?;
    }
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let pad = (params.sigma_axis * 3.5).ceil().max(10.0) as u32;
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
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let fg_orig: Vec<bool> = scope
        .roi
        .data
        .iter()
        .map(|&v| v == scope.target_label)
        .collect();
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let phi_orig = sdf_3d(&fg_orig, sz, sp);
    let (stair_before, _, _) = compute_stairstep_map(&fg_orig, sz, params.axis, 3);
    opts.verify_mode = RenderMode::Raking;
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![scope.target_label]);
    }

    if let Some(sw) = sweep {
        let (pname, vals) = parse_sweep_spec(sw)?;
        let max_shift_mm = if matches!(pname.as_str(), "max_shift" | "max-shift-mm") {
            vals.iter()
                .copied()
                .fold(params.max_shift_mm as f64, f64::max) as f32
        } else {
            params.max_shift_mm
        };
        let write_active = scope.writable_mask((max_shift_mm.abs() / min_sp).ceil() + 2.0);
        return run_parameter_sweep(
            ws,
            branch,
            head,
            &man,
            "destep",
            &pname,
            &vals,
            Some(scope.selection_box),
            RenderMode::Raking,
            opts.preview_slice_axis,
            opts.render_only_labels.as_deref(),
            |v| {
                let mut p = params.clone();
                match pname.as_str() {
                    "sigma_axis" | "sigma-axis" | "sigma" => p.sigma_axis = v as f32,
                    "sigma_ortho" | "sigma-ortho" => p.sigma_ortho = v as f32,
                    "max_shift" | "max-shift-mm" => p.max_shift_mm = v as f32,
                    "iterations" | "iters" => p.iterations = (v.round() as usize).max(1),
                    _ => {
                        return Err(MaskctlError::usage(format!(
                            "unsupported destep sweep param {pname:?} (use sigma_axis, sigma_ortho, max_shift, iterations)"
                        )));
                    }
                }
                let out_phi = destep_sdf(
                    &phi_orig,
                    &fg_orig,
                    &write_active,
                    scope.padded_box.min,
                    sz,
                    sp,
                    &p,
                );
                let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
                let (new_roi, next_man, stats) =
                    settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
                let committed_fg: Vec<bool> = new_roi
                    .data
                    .iter()
                    .map(|&lbl| lbl == scope.target_label)
                    .collect();
                let (stair_after, _, _) = compute_stairstep_map(&committed_fg, sz, p.axis, 3);
                let metrics = json!({
                    "stairstep_before": stair_before,
                    "stairstep_after": stair_after,
                });
                let sub = format!(
                    "st:{stair_before:.2}->{stair_after:.2} dv:{}",
                    stats.changed_voxels
                );
                let sum = format!("destep {pname}={v} on label {}", scope.target_label);
                Ok((next_man, stats, metrics, sub, sum))
            },
        );
    }

    let write_active = scope.writable_mask((params.max_shift_mm.abs() / min_sp).ceil() + 2.0);
    let out_phi = destep_sdf(
        &phi_orig,
        &fg_orig,
        &write_active,
        scope.padded_box.min,
        sz,
        sp,
        &params,
    );
    let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
    let (new_roi, next_man, stats) =
        settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    let committed_fg: Vec<bool> = new_roi
        .data
        .iter()
        .map(|&lbl| lbl == scope.target_label)
        .collect();
    let (stair_after, _, _) = compute_stairstep_map(&committed_fg, sz, params.axis, 3);
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "destep",
        serde_json::to_value(&params)?,
        format!(
            "destep label {} (stair {stair_before:.3} -> {stair_after:.3})",
            scope.target_label
        ),
        json!({
            "label": scope.target_label,
            "stairstep_before": stair_before,
            "stairstep_after": stair_after,
        }),
        &opts,
        started,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn dejump(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    axis_str: &str,
    mut params: DejumpParams,
    sweep: Option<&str>,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    params.axis = if axis_str.eq_ignore_ascii_case("auto") {
        JumpAxis::Auto
    } else {
        JumpAxis::Axis(man.geometry.resolve_axis(axis_str)?)
    };
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let scope = resolve_edit_scope(
        ws,
        branch,
        &man,
        selection_name,
        explicit_box,
        explicit_label,
        10,
    )?;
    let sz = scope.roi.size();
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let fg_orig: Vec<bool> = scope
        .roi
        .data
        .iter()
        .map(|&v| v == scope.target_label)
        .collect();
    opts.verify_mode = RenderMode::Jumps;
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![scope.target_label]);
    }

    if let Some(sw) = sweep {
        let (pname, vals) = parse_sweep_spec(sw)?;
        let max_shift_mm = if matches!(pname.as_str(), "max_shift" | "max-shift-mm") {
            vals.iter()
                .copied()
                .fold(params.max_shift_mm as f64, f64::max) as f32
        } else {
            params.max_shift_mm
        };
        let write_active = scope.writable_mask((max_shift_mm.abs() / min_sp).ceil() + 2.0);
        return run_parameter_sweep(
            ws,
            branch,
            head,
            &man,
            "dejump",
            &pname,
            &vals,
            Some(scope.selection_box),
            RenderMode::Jumps,
            opts.preview_slice_axis,
            opts.render_only_labels.as_deref(),
            |v| {
                let mut p = params.clone();
                match pname.as_str() {
                    "max_shift" | "max-shift-mm" => p.max_shift_mm = v as f32,
                    "passes" => p.passes = (v.round() as usize).max(1),
                    "window" | "window-vox" => p.window_vox = v as f32,
                    _ => {
                        return Err(MaskctlError::usage(format!(
                            "unsupported dejump sweep param {pname:?} (use max_shift, passes, window)"
                        )));
                    }
                }
                let (new_fg, m) = dejump_mask(&fg_orig, &write_active, sz, sp, &p);
                let (_, next_man, stats) =
                    settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
                let sub = format!(
                    "j:{}->{} dv:{}",
                    m.jumps_before, m.jumps_after, stats.changed_voxels
                );
                let sum = format!(
                    "dejump {pname}={v} (jumps {} -> {})",
                    m.jumps_before, m.jumps_after
                );
                Ok((next_man, stats, serde_json::to_value(&m)?, sub, sum))
            },
        );
    }

    let write_active = scope.writable_mask((params.max_shift_mm.abs() / min_sp).ceil() + 2.0);
    let (new_fg, metrics) = dejump_mask(&fg_orig, &write_active, sz, sp, &params);
    let (_, next_man, stats) = settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "dejump",
        json!({ "axis": axis_str, "max_step": params.max_step, "mode": params.mode }),
        format!(
            "dejump label {} (jumps {} -> {})",
            scope.target_label, metrics.jumps_before, metrics.jumps_after
        ),
        serde_json::to_value(&metrics)?,
        &opts,
        started,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn smooth(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    params: SmoothParams,
    sweep: Option<&str>,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let scope = resolve_edit_scope(
        ws,
        branch,
        &man,
        selection_name,
        explicit_box,
        explicit_label,
        10,
    )?;
    let sz = scope.roi.size();
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let fg_orig: Vec<bool> = scope
        .roi
        .data
        .iter()
        .map(|&v| v == scope.target_label)
        .collect();
    let phi_orig = sdf_3d(&fg_orig, sz, sp);
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![scope.target_label]);
    }

    if let Some(sw) = sweep {
        let (pname, vals) = parse_sweep_spec(sw)?;
        let max_shift_mm = if matches!(pname.as_str(), "max_shift" | "max-shift-mm") {
            vals.iter()
                .copied()
                .fold(params.max_shift_mm as f64, f64::max) as f32
        } else {
            params.max_shift_mm
        };
        let write_active = scope.writable_mask((max_shift_mm.abs() / min_sp).ceil() + 2.0);
        return run_parameter_sweep(
            ws,
            branch,
            head,
            &man,
            "smooth",
            &pname,
            &vals,
            Some(scope.selection_box),
            RenderMode::Smooth,
            opts.preview_slice_axis,
            opts.render_only_labels.as_deref(),
            |v| {
                let mut p = params.clone();
                match pname.as_str() {
                    "sigma" | "sigma_mm" | "sigma-mm" => p.sigma_mm = v as f32,
                    "iterations" | "iters" => p.iterations = (v.round() as usize).max(1),
                    "max_shift" | "max-shift-mm" => p.max_shift_mm = v as f32,
                    _ => {
                        return Err(MaskctlError::usage(format!(
                            "unsupported smooth sweep param {pname:?}"
                        )));
                    }
                }
                let out_phi = smooth_sdf(&phi_orig, &fg_orig, &write_active, sz, sp, &p);
                let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
                let (_, next_man, stats) =
                    settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
                Ok((
                    next_man,
                    stats.clone(),
                    json!({ pname.clone(): v }),
                    format!("dv:{}", stats.changed_voxels),
                    format!("smooth {pname}={v}"),
                ))
            },
        );
    }

    let write_active = scope.writable_mask((params.max_shift_mm.abs() / min_sp).ceil() + 2.0);
    let out_phi = smooth_sdf(&phi_orig, &fg_orig, &write_active, sz, sp, &params);
    let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
    let (_, next_man, stats) = settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "smooth",
        serde_json::to_value(&params)?,
        format!("smooth ({:?}) label {}", params.method, scope.target_label),
        json!({ "label": scope.target_label }),
        &opts,
        started,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sharpen(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    params: SharpenParams,
    sweep: Option<&str>,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let scope = resolve_edit_scope(
        ws,
        branch,
        &man,
        selection_name,
        explicit_box,
        explicit_label,
        10,
    )?;
    let sz = scope.roi.size();
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let fg_orig: Vec<bool> = scope
        .roi
        .data
        .iter()
        .map(|&v| v == scope.target_label)
        .collect();
    let phi_orig = sdf_3d(&fg_orig, sz, sp);
    let write_active = scope.writable_mask((params.max_shift_mm.abs() / min_sp).ceil() + 2.0);
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![scope.target_label]);
    }

    if let Some(sw) = sweep {
        let (pname, vals) = parse_sweep_spec(sw)?;
        return run_parameter_sweep(
            ws,
            branch,
            head,
            &man,
            "sharpen",
            &pname,
            &vals,
            Some(scope.selection_box),
            RenderMode::Smooth,
            opts.preview_slice_axis,
            opts.render_only_labels.as_deref(),
            |v| {
                let mut p = params.clone();
                match pname.as_str() {
                    "strength" => p.strength = v as f32,
                    "radius" | "radius_mm" | "radius-mm" => p.radius_mm = v as f32,
                    "crevice" | "crevice_boost" | "crevice-boost" => p.crevice_boost = v as f32,
                    "ridge" | "ridge_boost" | "ridge-boost" => p.ridge_boost = v as f32,
                    _ => {
                        return Err(MaskctlError::usage(format!(
                            "unsupported sharpen sweep param {pname:?} (use strength, radius, crevice, ridge)"
                        )));
                    }
                }
                let out_phi = sharpen_sdf(&phi_orig, &fg_orig, &write_active, sz, sp, &p);
                let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
                let (_, next_man, stats) =
                    settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
                Ok((
                    next_man,
                    stats.clone(),
                    json!({ pname.clone(): v, "added": stats.added, "removed": stats.removed }),
                    format!("+{} -{}", stats.added, stats.removed),
                    format!("sharpen {pname}={v} on label {}", scope.target_label),
                ))
            },
        );
    }

    let out_phi = sharpen_sdf(&phi_orig, &fg_orig, &write_active, sz, sp, &params);
    let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
    let (_, next_man, stats) = settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "sharpen",
        serde_json::to_value(&params)?,
        format!(
            "sharpen ({:?}, strength={}) label {}",
            params.mode, params.strength, scope.target_label
        ),
        json!({ "label": scope.target_label }),
        &opts,
        started,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn straighten(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    plane_axis_at: Option<(&str, f64)>,
    plane_origin_normal: Option<([f64; 3], [f64; 3])>,
    plane_points: Option<([f64; 3], [f64; 3], [f64; 3])>,
    use_symmetry: bool,
    mut params: StraightenParams,
    sweep: Option<&str>,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let pad = ((params.search_band_mm / min_sp).ceil() as u32 + 4).max(12);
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
    let write_active = scope.writable_mask((params.search_band_mm / min_sp).ceil() + 3.0);
    let phi_orig = sdf_3d(&fg_orig, sz, sp);

    let (orig, nrm) = if let Some((ax_s, pos)) = plane_axis_at {
        let ax = man.geometry.resolve_axis(ax_s)?;
        let mut o = scope.selection_box.center();
        o[ax] = pos;
        let mut n = [0.0; 3];
        n[ax] = 1.0;
        (o, n)
    } else if let Some((o, n)) = plane_origin_normal {
        (o, n)
    } else if let Some((p1, p2, p3)) = plane_points {
        plane_from_3_points(p1, p2, p3)?
    } else if use_symmetry {
        let sym = estimate_symmetry_plane(ws, &man, Some(&[scope.target_label]))?;
        (sym.origin_voxel, sym.normal_voxel)
    } else {
        fit_plane_pca(&fg_orig, &write_active, scope.padded_box.min, sz)?
    };
    params.origin_voxel = orig;
    params.normal_voxel = nrm;
    // A coronal slice preview shows wall straightening most clearly.
    if opts.preview_slice_axis.is_none() {
        opts.preview_slice_axis = Some(man.geometry.voxel_axis_for_world(1).0);
    }

    if let Some(sw) = sweep {
        let (pname, vals) = parse_sweep_spec(sw)?;
        return run_parameter_sweep(
            ws,
            branch,
            head,
            &man,
            "straighten",
            &pname,
            &vals,
            Some(scope.selection_box),
            RenderMode::Smooth,
            opts.preview_slice_axis,
            None,
            |v| {
                let mut p = params.clone();
                match pname.as_str() {
                    "strength" => p.strength = v as f32,
                    "feather" | "feather_mm" | "feather-mm" => p.feather_mm = v as f32,
                    "thickness" | "thickness_mm" | "thickness-mm" => p.thickness_mm = v as f32,
                    _ => {
                        return Err(MaskctlError::usage(format!(
                            "unsupported straighten sweep param {pname:?}"
                        )));
                    }
                }
                let (out_phi, m) = straighten_sdf(
                    &phi_orig,
                    &fg_orig,
                    &write_active,
                    scope.padded_box.min,
                    sz,
                    sp,
                    &p,
                );
                let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
                let (_, next_man, stats) =
                    settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
                let sub = format!(
                    "dev:{:.2}->{:.2}mm",
                    m.mean_deviation_before_mm, m.mean_deviation_after_mm
                );
                let sum = format!(
                    "straighten {pname}={v} (dev {:.2}->{:.2}mm)",
                    m.mean_deviation_before_mm, m.mean_deviation_after_mm
                );
                Ok((next_man, stats, serde_json::to_value(&m)?, sub, sum))
            },
        );
    }

    let (out_phi, metrics) = straighten_sdf(
        &phi_orig,
        &fg_orig,
        &write_active,
        scope.padded_box.min,
        sz,
        sp,
        &params,
    );
    let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
    let (_, next_man, stats) = settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "straighten",
        serde_json::to_value(&params)?,
        format!(
            "straighten label {} (dev {:.2} -> {:.2} mm)",
            scope.target_label, metrics.mean_deviation_before_mm, metrics.mean_deviation_after_mm
        ),
        serde_json::to_value(&metrics)?,
        &opts,
        started,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn warp(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    handles: Option<Vec<WarpHandle>>,
    mirror_symmetry: bool,
    copy_pos_to_neg: bool,
    blend_vox: f64,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let scope = resolve_edit_scope(
        ws,
        branch,
        &man,
        selection_name,
        explicit_box,
        explicit_label,
        12,
    )?;
    let sz = scope.roi.size();
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let fg_orig: Vec<bool> = scope
        .roi
        .data
        .iter()
        .map(|&v| v == scope.target_label)
        .collect();
    let phi_orig = sdf_3d(&fg_orig, sz, sp);
    let write_active = if mirror_symmetry {
        scope.writable_air_in_box()
    } else if let Some(ref hs) = handles {
        let md = hs
            .iter()
            .map(|h| {
                let dx = h.to[0] - h.from[0];
                let dy = h.to[1] - h.from[1];
                let dz = h.to[2] - h.from[2];
                (dx * dx + dy * dy + dz * dz).sqrt() as f32
            })
            .fold(4.0f32, f32::max);
        scope.writable_mask(md.ceil() + 3.0)
    } else {
        scope.active.clone()
    };
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![scope.target_label]);
    }

    let out_phi = if mirror_symmetry {
        let sym = estimate_symmetry_plane(ws, &man, Some(&[scope.target_label]))?;
        mirror_sdf_plane(
            &phi_orig,
            &write_active,
            scope.padded_box.min,
            sz,
            sym.origin_voxel,
            sym.normal_voxel,
            copy_pos_to_neg,
            blend_vox,
        )
    } else if let Some(ref hs) = handles {
        warp_sdf_rbf(&phi_orig, &write_active, scope.padded_box.min, sz, hs)
    } else {
        return Err(MaskctlError::usage(
            "warp requires --file/--stdin handles JSON or --mirror-symmetry",
        ));
    };

    let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
    let (_, next_man, stats) = settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "warp",
        json!({ "mirror_symmetry": mirror_symmetry, "handles": handles.as_ref().map(Vec::len) }),
        format!("warp label {}", scope.target_label),
        json!({ "label": scope.target_label }),
        &opts,
        started,
    )
}

pub fn sculpt(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    prims: &[SculptPrim],
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let sel = selection_name
        .map(|s| load_selection(ws, branch, s))
        .transpose()?;
    let sel_box = sel.as_ref().and_then(|s| s.meta.bbox);
    let fallback_box = match (sel_box, explicit_box) {
        (Some(sb), Some(eb)) => sb.intersect(eb),
        (Some(sb), None) => Some(sb),
        (None, Some(eb)) => Some(eb),
        (None, None) => None,
    };
    let mut bb = batch_bbox(prims, fallback_box, man.geometry.dimensions)?;
    if let Some(eb) = explicit_box {
        bb = bb.intersect(eb).ok_or_else(|| {
            MaskctlError::rejected(
                "no_change",
                "sculpt primitives do not intersect --box; nothing modified",
                json!({}),
            )
        })?;
    }
    let old_roi = man.load_roi(&ws.objects_dir(), bb)?;
    let mut new_roi = old_roi.clone();
    let active_mask = sel.as_ref().map(|s| s.to_mask(bb));
    let default_label = match label_spec {
        Some(s) => ws.resolve_label(s)?,
        None => old_roi.data.iter().copied().find(|&v| v != 0).unwrap_or(1),
    };
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![default_label]);
    }
    let applied = apply_sculpt_batch(
        &mut new_roi,
        active_mask.as_deref(),
        default_label,
        &opts.write_policy,
        prims,
    )?;
    let (_, next_man, stats) = settle_edit(ws, &man, &old_roi, new_roi, default_label, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(bb),
        "sculpt",
        json!({ "primitives": applied, "label": default_label }),
        format!("sculpt ({applied} primitives) on label {default_label}"),
        json!({ "primitives_applied": applied, "label": default_label }),
        &opts,
        started,
    )
}

/// Write exact voxel lists as one revision, or refuse the whole edit.
pub fn sculpt_voxels(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    lists: &VoxelLists,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let label = ws.resolve_label(label_spec.ok_or_else(|| {
        MaskctlError::usage("--paint-voxels/--erase-voxels need --label: the label they write")
    })?)?;
    if label == 0 {
        return Err(MaskctlError::usage("--label must not be background"));
    }
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let dims = man.geometry.dimensions;
    // With no listed voxel inside the volume, any one-voxel box lets the refusals be reported.
    let bb = lists.bbox(dims).unwrap_or(VoxelBox {
        min: [0; 3],
        max: [0; 3],
    });
    let active = selection_name
        .map(|s| load_selection(ws, branch, s))
        .transpose()?
        .map(|s| s.to_mask(bb));
    let old_roi = man.load_roi(&ws.objects_dir(), bb)?;
    let mut new_roi = old_roi.clone();
    let already = apply_voxel_lists(
        &mut new_roi,
        dims,
        explicit_box,
        active.as_deref(),
        label,
        &opts.write_policy,
        lists,
    )?;
    if opts.keep_topology {
        refuse_topology_change(ws, &man, &old_roi, &new_roi, "listed voxels")?;
    }
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![label]);
    }
    let (_, next_man, stats) = settle_edit(ws, &man, &old_roi, new_roi, label, &opts)?;
    let (paint, erase) = (lists.paint.len(), lists.erase.len());
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(bb),
        "sculpt",
        json!({ "paint_voxels": paint, "erase_voxels": erase, "label": label }),
        format!("sculpt voxel lists ({paint} painted, {erase} erased) on label {label}"),
        json!({ "already_as_wanted": already, "label": label }),
        &opts,
        started,
    )
}

/// Commit the labels in a file as one revision, or refuse it as a whole.
pub fn import(
    ws: &Workspace,
    branch: &str,
    file: &Path,
    bbox: Option<VoxelBox>,
    labels: Option<&str>,
    opts: &EditOptions,
) -> Result<Value> {
    let only = labels.map(|s| ws.resolve_label_list(s)).transpose()?;
    import_labels(ws, branch, file, bbox, only.as_deref(), opts)
}

#[allow(clippy::too_many_arguments)]
pub fn clean(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    mut params: CleanParams,
    min_mm3: Option<f64>,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    if let Some(mm3) = min_mm3 {
        let vox = (mm3 / man.geometry.voxel_volume_mm3()).ceil().max(1.0) as u64;
        params.min_voxels = Some(vox);
    }
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let pad = if params.heal_holes {
        ((params.max_hole_mm / min_sp).ceil() as u32 + 2).max(4)
    } else {
        2
    };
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
    let write_active = if params.fill_cavities || params.heal_holes {
        scope.writable_air_in_box()
    } else if params.fix_pinches {
        scope.writable_mask(2.0)
    } else {
        scope.active.clone()
    };
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![scope.target_label]);
    }
    let (new_fg, metrics) = clean_mask(&fg_orig, &write_active, sz, sp, &params);
    let (_, next_man, stats) = settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "clean",
        serde_json::to_value(&metrics)?,
        format!(
            "clean label {} ({} changed voxels)",
            scope.target_label, stats.changed_voxels
        ),
        serde_json::to_value(&metrics)?,
        &opts,
        started,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn morph(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    op: MorphOp,
    radius_mm: f32,
    sweep: Option<&str>,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let pad = ((radius_mm / min_sp).ceil() as u32 + 4).max(8);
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
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![scope.target_label]);
    }

    if let Some(sw) = sweep {
        let (pname, vals) = parse_sweep_spec(sw)?;
        let max_r = vals.iter().copied().fold(radius_mm as f64, f64::max) as f32;
        let write_active = scope.writable_mask((max_r / min_sp).ceil() + 2.0);
        return run_parameter_sweep(
            ws,
            branch,
            head,
            &man,
            "morph",
            &pname,
            &vals,
            Some(scope.selection_box),
            RenderMode::Smooth,
            opts.preview_slice_axis,
            opts.render_only_labels.as_deref(),
            |v| {
                let new_fg = morph_mask(&fg_orig, sz, sp, op, v as f32);
                let (_, next_man, stats) =
                    settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
                Ok((
                    next_man,
                    stats.clone(),
                    json!({ "radius_mm": v }),
                    format!("dv:{}", stats.changed_voxels),
                    format!("morph {op:?} r={v}"),
                ))
            },
        );
    }

    let write_active = scope.writable_mask((radius_mm / min_sp).ceil() + 2.0);
    let new_fg = morph_mask(&fg_orig, sz, sp, op, radius_mm);
    let (_, next_man, stats) = settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "morph",
        json!({ "op": op, "radius_mm": radius_mm, "label": scope.target_label }),
        format!(
            "morph {op:?} (r={radius_mm:.2}mm) label {}",
            scope.target_label
        ),
        json!({ "op": op, "radius_mm": radius_mm }),
        &opts,
        started,
    )
}

pub fn labels_list(ws: &Workspace, branch: &str, rev: Option<u64>) -> Result<Value> {
    let r = ws.resolve_rev(branch, rev)?;
    let man = ws.manifest(r)?;
    let cfg = ws.config()?;
    let stats = man.label_stats(&ws.objects_dir())?;
    let vox_vol = man.geometry.voxel_volume_mm3();
    let mut rows = Vec::new();
    for (&id, info) in &cfg.labels {
        let (cnt, bb) = stats
            .get(&id)
            .map(|&(c, b)| (c, Some(b)))
            .unwrap_or((0, None));
        rows.push(json!({
            "id": id,
            "name": info.name,
            "color": info.color,
            "voxels": cnt,
            "volume_mm3": cnt as f64 * vox_vol,
            "bbox": bb,
        }));
    }
    Ok(json!({ "revision": r, "labels": rows }))
}

pub fn labels_create(ws: &Workspace, name: &str, id: Option<u16>) -> Result<Value> {
    Ok(serde_json::to_value(create_label(ws, name, id)?)?)
}

pub fn labels_rename(ws: &Workspace, id_or_name: &str, new_name: &str) -> Result<Value> {
    Ok(serde_json::to_value(rename_label(
        ws, id_or_name, new_name,
    )?)?)
}

pub fn labels_merge(
    ws: &Workspace,
    branch: &str,
    src: &str,
    dst: &str,
    opts: &EditOptions,
) -> Result<Value> {
    let s = ws.resolve_label(src)?;
    let d = ws.resolve_label(dst)?;
    merge_or_delete_label(ws, branch, s, d, opts)
}

pub fn labels_delete(
    ws: &Workspace,
    branch: &str,
    target: &str,
    opts: &EditOptions,
) -> Result<Value> {
    let s = ws.resolve_label(target)?;
    merge_or_delete_label(ws, branch, s, 0, opts)
}

pub fn labels_relabel(
    ws: &Workspace,
    branch: &str,
    selection: &str,
    from: Option<&str>,
    to: &str,
    opts: &EditOptions,
) -> Result<Value> {
    let fl = from.map(|s| ws.resolve_label(s)).transpose()?;
    let tl = ws.resolve_label(to)?;
    relabel_selection(ws, branch, selection, fl, tl, opts)
}

#[allow(clippy::too_many_arguments)]
pub fn labels_separate(
    ws: &Workspace,
    branch: &str,
    target: &str,
    seed_a: &str,
    seed_b: &str,
    label_a: &str,
    label_b: &str,
    gap_vox: u32,
    roi_selection: Option<&str>,
    opts: &EditOptions,
) -> Result<Value> {
    let tl = ws.resolve_label(target)?;
    let la = ws.resolve_label(label_a)?;
    let lb = ws.resolve_label(label_b)?;
    separate_label(
        ws,
        branch,
        tl,
        seed_a,
        seed_b,
        la,
        lb,
        gap_vox,
        roi_selection,
        opts,
    )
}

pub fn resample(ws: &Workspace, branch: &str, spacing_mm: f64, preview: bool) -> Result<Value> {
    resample_volume(ws, branch, spacing_mm, preview)
}

pub fn pipeline(
    ws: &Workspace,
    branch: &str,
    selection: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    steps: &[PipelineStep],
    opts: &EditOptions,
) -> Result<Value> {
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    run_pipeline(
        ws,
        branch,
        selection,
        explicit_box,
        explicit_label,
        steps,
        opts,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn exec_script(
    ws: &Workspace,
    branch: &str,
    selection: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    pad_vox: u32,
    with_sdf: bool,
    image: Option<&str>,
    cmd_args: &[String],
    opts: &EditOptions,
) -> Result<Value> {
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    run_exec(
        ws,
        branch,
        selection,
        explicit_box,
        explicit_label,
        pad_vox,
        with_sdf,
        image,
        cmd_args,
        opts,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn blend_seam(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    label_spec: Option<&str>,
    axis_planes: &[(String, f64)],
    explicit_planes: &[([f64; 3], [f64; 3])],
    seam_box: Option<[f64; 6]>,
    mut params: BlendSeamParams,
    sweep: Option<&str>,
    mut opts: EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let explicit_label = label_spec.map(|s| ws.resolve_label(s)).transpose()?;
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let min_sp = sp[0].min(sp[1]).min(sp[2]).max(1e-4);
    let pad = ((params.band_mm + params.sigma_normal_mm * 4.5) / min_sp)
        .ceil()
        .max(12.0) as u32;
    let scope = resolve_edit_scope(
        ws,
        branch,
        &man,
        selection_name,
        explicit_box,
        explicit_label,
        pad,
    )?;

    let mut planes = Vec::new();
    for (ax_s, pos) in axis_planes {
        let ax = man.geometry.resolve_axis(ax_s)?;
        let mut o = scope.selection_box.center();
        o[ax] = *pos;
        let mut n = [0.0; 3];
        n[ax] = 1.0;
        planes.push(SeamPlane {
            origin_voxel: o,
            normal_voxel: n,
            bounds_voxel: None,
        });
    }
    for &(o, n) in explicit_planes {
        planes.push(SeamPlane {
            origin_voxel: o,
            normal_voxel: n,
            bounds_voxel: None,
        });
    }
    if let Some([x0, y0, z0, x1, y1, z1]) = seam_box {
        let bmin = [x0.min(x1), y0.min(y1), z0.min(z1)];
        let bmax = [x0.max(x1), y0.max(y1), z0.max(z1)];
        let dims_f = [
            f64::from(man.geometry.dimensions[0]),
            f64::from(man.geometry.dimensions[1]),
            f64::from(man.geometry.dimensions[2]),
        ];
        // Add each face of the inner FOV box that lies strictly inside the volume.
        for ax in 0..3 {
            if bmin[ax] > 0.5 && bmin[ax] < dims_f[ax] - 1.5 {
                let mut fmin = bmin;
                let mut fmax = bmax;
                fmin[ax] = bmin[ax];
                fmax[ax] = bmin[ax];
                let mut n = [0.0; 3];
                n[ax] = 1.0;
                planes.push(SeamPlane {
                    origin_voxel: [
                        0.5 * (fmin[0] + fmax[0]),
                        0.5 * (fmin[1] + fmax[1]),
                        0.5 * (fmin[2] + fmax[2]),
                    ],
                    normal_voxel: n,
                    bounds_voxel: Some((fmin, fmax)),
                });
            }
            if bmax[ax] > 0.5 && bmax[ax] < dims_f[ax] - 1.5 {
                let mut fmin = bmin;
                let mut fmax = bmax;
                fmin[ax] = bmax[ax];
                fmax[ax] = bmax[ax];
                let mut n = [0.0; 3];
                n[ax] = 1.0;
                planes.push(SeamPlane {
                    origin_voxel: [
                        0.5 * (fmin[0] + fmax[0]),
                        0.5 * (fmin[1] + fmax[1]),
                        0.5 * (fmin[2] + fmax[2]),
                    ],
                    normal_voxel: n,
                    bounds_voxel: Some((fmin, fmax)),
                });
            }
        }
    }
    if planes.is_empty() {
        return Err(MaskctlError::usage(
            "blend-seam requires at least one --seam-box, --axis-plane AXIS COORD, or --plane OX OY OZ NX NY NZ",
        ));
    }
    params.planes = planes;

    let sz = scope.roi.size();
    let fg_orig: Vec<bool> = scope
        .roi
        .data
        .iter()
        .map(|&v| v == scope.target_label)
        .collect();
    let phi_orig = sdf_3d(&fg_orig, sz, sp);
    opts.verify_mode = RenderMode::Raking;
    if opts.render_only_labels.is_none() && ws.config()?.labels.len() > 1 {
        opts.render_only_labels = Some(vec![scope.target_label]);
    }

    if let Some(sw) = sweep {
        let (pname, vals) = parse_sweep_spec(sw)?;
        let max_shift_mm = if matches!(pname.as_str(), "max_shift" | "max-shift-mm") {
            vals.iter()
                .copied()
                .fold(params.max_shift_mm as f64, f64::max) as f32
        } else {
            params.max_shift_mm
        };
        let write_active = scope.writable_mask((max_shift_mm.abs() / min_sp).ceil() + 2.0);
        return run_parameter_sweep(
            ws,
            branch,
            head,
            &man,
            "blend-seam",
            &pname,
            &vals,
            Some(scope.selection_box),
            RenderMode::Raking,
            opts.preview_slice_axis,
            opts.render_only_labels.as_deref(),
            |v| {
                let mut p = params.clone();
                match pname.as_str() {
                    "band" | "band_mm" | "band-mm" => p.band_mm = v as f32,
                    "sigma_normal" | "sigma-normal" | "sigma" => p.sigma_normal_mm = v as f32,
                    "sigma_tangent" | "sigma-tangent" => p.sigma_tangent_mm = v as f32,
                    "max_shift" | "max-shift-mm" => p.max_shift_mm = v as f32,
                    _ => {
                        return Err(MaskctlError::usage(format!(
                            "unsupported blend-seam sweep param {pname:?} (use band, sigma_normal, sigma_tangent, max_shift)"
                        )));
                    }
                }
                let out_phi = blend_seam_sdf(
                    &phi_orig,
                    &fg_orig,
                    &write_active,
                    scope.padded_box.min,
                    sz,
                    sp,
                    &p,
                );
                let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
                let (_, next_man, stats) =
                    settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
                Ok((
                    next_man,
                    stats.clone(),
                    json!({ pname.clone(): v, "planes": p.planes.len() }),
                    format!("+{} -{}", stats.added, stats.removed),
                    format!("blend-seam {pname}={v} on label {}", scope.target_label),
                ))
            },
        );
    }

    let write_active = scope.writable_mask((params.max_shift_mm.abs() / min_sp).ceil() + 2.0);
    let out_phi = blend_seam_sdf(
        &phi_orig,
        &fg_orig,
        &write_active,
        scope.padded_box.min,
        sz,
        sp,
        &params,
    );
    let new_fg: Vec<bool> = out_phi.iter().map(|&x| x <= 0.0).collect();
    let (_, next_man, stats) = settle_binary_edit(ws, &man, &scope, &new_fg, &write_active, &opts)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "blend-seam",
        serde_json::to_value(&params)?,
        format!(
            "blend-seam ({} plane(s), band={:.1}mm) on label {}",
            params.planes.len(),
            params.band_mm,
            scope.target_label
        ),
        json!({ "label": scope.target_label, "planes": params.planes.len() }),
        &opts,
        started,
    )
}

pub fn commit_preview_cmd(
    ws: &Workspace,
    branch: &str,
    preview_id: &str,
    verify: bool,
) -> Result<Value> {
    commit_preview(ws, branch, preview_id, verify)
}

#[allow(dead_code)]
fn _keep_select_op(_: SelectOp) {}
