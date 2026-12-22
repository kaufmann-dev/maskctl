//! Sandboxed external script bridge (`maskctl exec [--with-sdf] -- <cmd> [args...]`).
//!
//! Exports the padded ROI as a C-order NumPy `.npy` (and optional float32 SDF `.npy`) plus
//! `meta.json`, invokes the agent's custom script (e.g. `python3 -c ...`), validates the returned
//! array, and commits ONLY modified chunks through the full claim/lock/label-protection gate.

use std::fs;
use std::process::Command;
use std::time::Instant;

use serde_json::{Value, json};

use crate::codecs::npy::{NpyArray3, read_npy, write_npy_f32, write_npy_u16};
use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::images::sample_image;
use crate::math::edt::sdf_3d;
use crate::ops::harness::{
    EditOptions, WritePolicy, check_structural_guards, finalize_edit, merge_binary_edit,
    resolve_edit_scope,
};
use crate::store::manifest::RoiVolume;
use crate::store::workspace::Workspace;

#[allow(clippy::too_many_arguments)]
pub fn run_exec(
    ws: &Workspace,
    branch: &str,
    selection_name: Option<&str>,
    explicit_box: Option<VoxelBox>,
    explicit_label: Option<u16>,
    pad_vox: u32,
    with_sdf: bool,
    image: Option<&str>,
    cmd_args: &[String],
    opts: &EditOptions,
) -> Result<Value> {
    if cmd_args.is_empty() {
        return Err(MaskctlError::usage(
            "exec requires a command after `--`, e.g. `maskctl exec -s roi -- python3 script.py`",
        ));
    }
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let scope = resolve_edit_scope(
        ws,
        branch,
        &man,
        selection_name,
        explicit_box,
        explicit_label,
        pad_vox,
    )?;
    let [sx, sy, sz] = scope.roi.size();
    let tmp = tempfile::tempdir()?;

    let roi_in_path = tmp.path().join("roi_in.npy");
    let roi_out_path = tmp.path().join("roi_out.npy");
    let active_path = tmp.path().join("active.npy");
    let meta_path = tmp.path().join("meta.json");
    let sdf_in_path = tmp.path().join("sdf_in.npy");
    let sdf_out_path = tmp.path().join("sdf_out.npy");

    // Convert Fortran order (x fastest) -> standard C-order (z fastest) for Python/NumPy `arr[x,y,z]`.
    let mut c_roi = vec![0u16; sx * sy * sz];
    let mut c_act = vec![0u8; sx * sy * sz];
    for x in 0..sx {
        for y in 0..sy {
            for z in 0..sz {
                let f_idx = x + sx * (y + sy * z);
                let c_idx = (x * sy + y) * sz + z;
                c_roi[c_idx] = scope.roi.data[f_idx];
                c_act[c_idx] = u8::from(scope.active[f_idx]);
            }
        }
    }
    write_npy_u16(&roi_in_path, [sx, sy, sz], &c_roi)?;
    crate::codecs::npy::write_npy_u8(&active_path, [sx, sy, sz], &c_act)?;

    if with_sdf {
        let fg: Vec<bool> = scope
            .roi
            .data
            .iter()
            .map(|&v| v == scope.target_label)
            .collect();
        let sp = [
            man.geometry.spacing[0] as f32,
            man.geometry.spacing[1] as f32,
            man.geometry.spacing[2] as f32,
        ];
        let phi = sdf_3d(&fg, [sx, sy, sz], sp);
        let mut c_phi = vec![0.0f32; sx * sy * sz];
        for x in 0..sx {
            for y in 0..sy {
                for z in 0..sz {
                    c_phi[(x * sy + y) * sz + z] = phi[x + sx * (y + sy * z)];
                }
            }
        }
        write_npy_f32(&sdf_in_path, [sx, sy, sz], &c_phi)?;
    }

    let image_path = tmp.path().join("image.npy");
    let covered_path = tmp.path().join("image_covered.npy");
    if let Some(name) = image {
        let vals = sample_image(ws, name, &man.geometry, scope.padded_box)?;
        let mut c_img = vec![0.0f32; vals.len()];
        for x in 0..sx {
            for y in 0..sy {
                for z in 0..sz {
                    c_img[(x * sy + y) * sz + z] = vals[x + sx * (y + sy * z)];
                }
            }
        }
        let covered: Vec<u8> = c_img.iter().map(|v| u8::from(!v.is_nan())).collect();
        write_npy_f32(&image_path, [sx, sy, sz], &c_img)?;
        crate::codecs::npy::write_npy_u8(&covered_path, [sx, sy, sz], &covered)?;
    }

    let meta = json!({
        "revision": head,
        "branch": branch,
        "origin_ijk": scope.padded_box.min,
        "selection_box": scope.selection_box,
        "padded_box": scope.padded_box,
        "shape": [sx, sy, sz],
        "spacing_mm": man.geometry.spacing,
        "index_to_world": man.geometry.index_to_world,
        "target_label": scope.target_label,
        "image": image,
        "labels": ws.label_names_map()?,
    });
    fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;

    let mut command = Command::new(&cmd_args[0]);
    command
        .args(&cmd_args[1..])
        .env("MASKCTL_ROI_IN", &roi_in_path)
        .env("MASKCTL_ROI_OUT", &roi_out_path)
        .env("MASKCTL_ACTIVE", &active_path)
        .env("MASKCTL_META", &meta_path);
    if with_sdf {
        command
            .env("MASKCTL_SDF_IN", &sdf_in_path)
            .env("MASKCTL_SDF_OUT", &sdf_out_path);
    }
    if image.is_some() {
        command
            .env("MASKCTL_IMAGE_IN", &image_path)
            .env("MASKCTL_IMAGE_COVERED", &covered_path);
    }

    let output = command
        .output()
        .map_err(|e| MaskctlError::usage(format!("failed to execute {:?}: {e}", cmd_args[0])))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(MaskctlError::rejected(
            "exec_failed",
            format!(
                "exec command exited with status {}: {}",
                output.status.code().unwrap_or(-1),
                stderr.trim()
            ),
            json!({ "stdout": stdout.trim(), "stderr": stderr.trim() }),
        ));
    }

    let new_roi = if roi_out_path.is_file() {
        let arr = read_npy(&roi_out_path)?;
        if arr.shape() != [sx, sy, sz] {
            return Err(MaskctlError::rejected(
                "shape_mismatch",
                format!(
                    "MASKCTL_ROI_OUT shape {:?} does not match expected {:?}",
                    arr.shape(),
                    [sx, sy, sz]
                ),
                json!({}),
            ));
        }
        let mut out = RoiVolume::empty(scope.padded_box);
        for x in 0..sx {
            for y in 0..sy {
                for z in 0..sz {
                    let f_idx = x + sx * (y + sy * z);
                    let c_idx = (x * sy + y) * sz + z;
                    let proposed = match &arr {
                        NpyArray3::U8 { data, .. } => u16::from(data[c_idx]),
                        NpyArray3::U16 { data, .. } => data[c_idx],
                        NpyArray3::F32 { data, .. } => {
                            if data[c_idx] <= 0.0 {
                                scope.target_label
                            } else {
                                0
                            }
                        }
                    };
                    let old_v = scope.roi.data[f_idx];
                    if !scope.active[f_idx] {
                        out.data[f_idx] = old_v;
                        continue;
                    }
                    let allowed = match &opts.write_policy {
                        WritePolicy::TargetOnly => {
                            (old_v == 0 || old_v == scope.target_label)
                                && (proposed == 0 || proposed == scope.target_label)
                        }
                        WritePolicy::OverwriteLabels(ls) => {
                            old_v == 0 || old_v == scope.target_label || ls.contains(&old_v)
                        }
                        WritePolicy::OverwriteAll => true,
                    };
                    out.data[f_idx] = if allowed { proposed } else { old_v };
                }
            }
        }
        out
    } else if with_sdf && sdf_out_path.is_file() {
        let arr = read_npy(&sdf_out_path)?;
        if arr.shape() != [sx, sy, sz] {
            return Err(MaskctlError::rejected(
                "shape_mismatch",
                format!(
                    "MASKCTL_SDF_OUT shape {:?} does not match expected {:?}",
                    arr.shape(),
                    [sx, sy, sz]
                ),
                json!({}),
            ));
        }
        let NpyArray3::F32 { data, .. } = arr else {
            return Err(MaskctlError::invalid_format(
                "MASKCTL_SDF_OUT must be a float32/float64 .npy array",
            ));
        };
        let mut new_fg = vec![false; sx * sy * sz];
        for x in 0..sx {
            for y in 0..sy {
                for z in 0..sz {
                    new_fg[x + sx * (y + sy * z)] = data[(x * sy + y) * sz + z] <= 0.0;
                }
            }
        }
        merge_binary_edit(
            &scope.roi,
            &new_fg,
            &scope.active,
            scope.target_label,
            &opts.write_policy,
        )
    } else {
        return Err(MaskctlError::rejected(
            "no_output",
            "exec command succeeded but wrote neither MASKCTL_ROI_OUT nor MASKCTL_SDF_OUT",
            json!({
                "stdout": String::from_utf8_lossy(&output.stdout).trim(),
            }),
        ));
    };

    check_structural_guards(
        &scope.roi,
        &new_roi,
        scope.target_label,
        man.geometry.spacing,
        opts,
    )?;
    let (next_man, stats) = man.apply_roi(&ws.objects_dir(), &new_roi)?;
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();

    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next_man,
        &stats,
        Some(scope.selection_box),
        "exec",
        json!({ "cmd": cmd_args, "with_sdf": with_sdf, "image": image }),
        format!(
            "exec {} ({} changed voxels)",
            cmd_args[0], stats.changed_voxels
        ),
        json!({ "stdout": stdout, "with_sdf": with_sdf }),
        opts,
        started,
    )
}
