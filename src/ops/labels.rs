//! Multi-label CRUD (`create`, `rename`, `merge`, `delete`, `relabel`) and geodesic `separate`.

use std::time::Instant;

use serde_json::{Value, json};

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::math::topology::seeded_geodesic_separate;
use crate::ops::harness::{EditOptions, WritePolicy, finalize_edit};
use crate::selection::{label_bbox, load_selection};
use crate::store::workspace::{LabelInfo, Workspace, default_label_color};

pub fn create_label(ws: &Workspace, name: &str, requested_id: Option<u16>) -> Result<LabelInfo> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(MaskctlError::usage("label name cannot be empty"));
    }
    ws.with_lock(|| {
        let mut cfg = ws.config()?;
        if cfg
            .labels
            .values()
            .any(|l| l.name.eq_ignore_ascii_case(trimmed))
        {
            return Err(MaskctlError::usage(format!(
                "label name {trimmed:?} already exists"
            )));
        }
        let id = match requested_id {
            Some(0) => return Err(MaskctlError::usage("label 0 is reserved for background")),
            Some(id) => {
                if cfg.labels.contains_key(&id) {
                    return Err(MaskctlError::usage(format!("label ID {id} already exists")));
                }
                id
            }
            None => (1u16..=u16::MAX)
                .find(|id| !cfg.labels.contains_key(id))
                .ok_or_else(|| MaskctlError::Internal("no free label IDs".into()))?,
        };
        let info = LabelInfo {
            id,
            name: trimmed.to_string(),
            color: default_label_color(id),
        };
        cfg.labels.insert(id, info.clone());
        ws.save_config(&cfg)?;
        Ok(info)
    })
}

pub fn rename_label(ws: &Workspace, id_or_name: &str, new_name: &str) -> Result<LabelInfo> {
    let id = ws.resolve_label(id_or_name)?;
    if id == 0 {
        return Err(MaskctlError::usage("cannot rename background label 0"));
    }
    let trimmed = new_name.trim();
    if trimmed.is_empty() {
        return Err(MaskctlError::usage("new label name cannot be empty"));
    }
    ws.with_lock(|| {
        let mut cfg = ws.config()?;
        let entry = cfg.labels.entry(id).or_insert_with(|| LabelInfo {
            id,
            name: trimmed.to_string(),
            color: default_label_color(id),
        });
        entry.name = trimmed.to_string();
        let out = entry.clone();
        ws.save_config(&cfg)?;
        Ok(out)
    })
}

pub fn merge_or_delete_label(
    ws: &Workspace,
    branch: &str,
    src_id: u16,
    dst_id: u16,
    opts: &EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    if src_id == 0 {
        return Err(MaskctlError::usage(
            "cannot merge or delete background label 0",
        ));
    }
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let Some(bb) = label_bbox(&man, &[src_id]) else {
        return Err(MaskctlError::rejected(
            "no_change",
            format!("label {src_id} has 0 voxels"),
            json!({}),
        ));
    };
    let mut roi = man.load_roi(&ws.objects_dir(), bb)?;
    for v in &mut roi.data {
        if *v == src_id {
            *v = dst_id;
        }
    }
    let (next, stats) = man.apply_roi(&ws.objects_dir(), &roi)?;
    let cmd = if dst_id == 0 {
        "label-delete"
    } else {
        "label-merge"
    };
    let res = finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next,
        &stats,
        Some(bb),
        cmd,
        json!({ "src": src_id, "dst": dst_id }),
        format!("{cmd} {src_id} -> {dst_id}"),
        json!({ "src": src_id, "dst": dst_id }),
        opts,
        started,
    )?;
    if !opts.preview && dst_id == 0 {
        let _ = ws.with_lock(|| {
            let mut cfg = ws.config()?;
            cfg.labels.remove(&src_id);
            ws.save_config(&cfg)
        });
    }
    Ok(res)
}

pub fn relabel_selection(
    ws: &Workspace,
    branch: &str,
    selection_name: &str,
    from_label: Option<u16>,
    to_label: u16,
    opts: &EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let sel = load_selection(ws, branch, selection_name)?;
    let bb = sel
        .meta
        .bbox
        .ok_or_else(|| MaskctlError::usage(format!("selection {selection_name:?} is empty")))?;
    let mut roi = man.load_roi(&ws.objects_dir(), bb)?;
    let smask = sel.to_mask(bb);
    for (v, &m) in roi.data.iter_mut().zip(smask.iter()) {
        if !m {
            continue;
        }
        let matches = match from_label {
            Some(f) => *v == f,
            None => *v != 0,
        };
        if matches {
            *v = to_label;
        }
    }
    let (next, stats) = man.apply_roi(&ws.objects_dir(), &roi)?;
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next,
        &stats,
        Some(bb),
        "label-relabel",
        json!({ "selection": selection_name, "from": from_label, "to": to_label }),
        format!("relabel {selection_name} -> {to_label}"),
        json!({ "to": to_label }),
        opts,
        started,
    )
}

/// Separate a fused label into `label_a` and `label_b` using seeded multi-label geodesic watershed.
#[allow(clippy::too_many_arguments)]
pub fn separate_label(
    ws: &Workspace,
    branch: &str,
    target_label: u16,
    seed_a_name: &str,
    seed_b_name: &str,
    label_a: u16,
    label_b: u16,
    gap_vox: u32,
    roi_selection: Option<&str>,
    opts: &EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let sa = load_selection(ws, branch, seed_a_name)?;
    let sb = load_selection(ws, branch, seed_b_name)?;

    let work_box = if let Some(rs) = roi_selection {
        load_selection(ws, branch, rs)?
            .meta
            .bbox
            .ok_or_else(|| MaskctlError::usage("ROI selection is empty"))?
    } else {
        label_bbox(&man, &[target_label])
            .ok_or_else(|| MaskctlError::not_found(format!("label {target_label} has no voxels")))?
    };

    let roi = man.load_roi(&ws.objects_dir(), work_box)?;
    let sz = roi.size();
    let fg: Vec<bool> = roi.data.iter().map(|&v| v == target_label).collect();
    let ma = sa.to_mask(work_box);
    let mb = sb.to_mask(work_box);
    let sp = [
        man.geometry.spacing[0] as f32,
        man.geometry.spacing[1] as f32,
        man.geometry.spacing[2] as f32,
    ];
    let owner = seeded_geodesic_separate(&fg, &ma, &mb, sz, sp, gap_vox);

    let mut out_roi = roi.clone();
    let mut cnt_a = 0u64;
    let mut cnt_b = 0u64;
    let mut cnt_gap = 0u64;
    for i in 0..fg.len() {
        if !fg[i] {
            continue;
        }
        match owner[i] {
            1 => {
                out_roi.data[i] = label_a;
                cnt_a += 1;
            }
            2 => {
                out_roi.data[i] = label_b;
                cnt_b += 1;
            }
            _ => {
                out_roi.data[i] = 0;
                cnt_gap += 1;
            }
        }
    }

    let (next, stats) = man.apply_roi(&ws.objects_dir(), &out_roi)?;
    let mut sep_opts = opts.clone();
    sep_opts.write_policy = WritePolicy::OverwriteAll;
    let _ = VoxelBox::full(man.geometry.dimensions);
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next,
        &stats,
        Some(work_box),
        "label-separate",
        json!({
            "target": target_label,
            "seed_a": seed_a_name,
            "seed_b": seed_b_name,
            "label_a": label_a,
            "label_b": label_b,
            "gap_vox": gap_vox,
        }),
        format!("separate label {target_label} into {label_a}/{label_b} (gap={gap_vox})"),
        json!({
            "voxels_a": cnt_a,
            "voxels_b": cnt_b,
            "gap_voxels": cnt_gap,
        }),
        &sep_opts,
        started,
    )
}
