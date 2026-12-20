//! Full QA overview report (cached per revision) and `--out DIR` QA package exporter.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use crate::analyze::diff::diff_revisions;
use crate::analyze::jumps::{JumpAxis, compute_jump_map, compute_stairstep_map};
use crate::error::Result;
use crate::math::topology::{
    connected_components_3d, detect_spurs_and_pinches, enclosed_cavities_3d,
};
use crate::store::workspace::Workspace;

pub fn build_qa_report(
    ws: &Workspace,
    rev: u64,
    reference_rev: Option<u64>,
    out_dir: Option<&Path>,
) -> Result<Value> {
    let manifest = ws.manifest(rev)?;
    let cached = ws.stats(rev)?.get("qa_core").cloned();

    let core = if let Some(c) = cached {
        c
    } else {
        let label_stats = manifest.label_stats(&ws.objects_dir())?;
        let vox_vol = manifest.geometry.voxel_volume_mm3();
        let sp = [
            manifest.geometry.spacing[0] as f32,
            manifest.geometry.spacing[1] as f32,
            manifest.geometry.spacing[2] as f32,
        ];
        let mut per_label = Vec::new();
        let mut total_fg = 0u64;
        let mut total_islands = 0usize;
        let mut total_cavities = 0u64;
        let mut total_jumps = 0u64;
        let mut total_spurs = 0usize;
        let mut total_pinches = 0usize;

        for (&lbl, &(cnt, bb)) in &label_stats {
            total_fg += cnt;
            let padded = bb.padded(1, manifest.geometry.dimensions);
            let roi = manifest.load_roi(&ws.objects_dir(), padded)?;
            let sz = roi.size();
            let fg: Vec<bool> = roi.data.iter().map(|&v| v == lbl).collect();
            let (_, cc_sizes) = connected_components_3d(&fg, sz, false);
            let cav = enclosed_cavities_3d(&fg, sz);
            let cav_vox = cav.iter().filter(|&&b| b).count() as u64;
            let (spurs, pinches) = detect_spurs_and_pinches(&fg, sz);
            let jmap = compute_jump_map(&fg, sz, sp, JumpAxis::Auto, 1.5, 6.5);
            let jump_vox = jmap.iter().filter(|&&v| v >= 1.5).count() as u64;
            let (stair_score, terrace_vox, _) = compute_stairstep_map(&fg, sz, 2, 3);

            total_islands += cc_sizes.len();
            total_cavities += cav_vox;
            total_jumps += jump_vox;
            total_spurs += spurs.len();
            total_pinches += pinches.len();

            per_label.push(json!({
                "label": lbl,
                "name": ws.label_name(lbl),
                "voxels": cnt,
                "volume_mm3": cnt as f64 * vox_vol,
                "bbox": bb,
                "components": cc_sizes.len(),
                "enclosed_cavity_voxels": cav_vox,
                "jump_voxels_gt1": jump_vox,
                "stairstep_score_z": stair_score,
                "terrace_voxels_z": terrace_vox,
                "spur_voxels": spurs.len(),
                "pinch_voxels": pinches.len(),
            }));
        }

        let built = json!({
            "dimensions": manifest.geometry.dimensions,
            "spacing_mm": manifest.geometry.spacing,
            "orientation": manifest.geometry.orientation_string(),
            "total_foreground_voxels": total_fg,
            "total_foreground_mm3": total_fg as f64 * vox_vol,
            "total_components": total_islands,
            "total_cavity_voxels": total_cavities,
            "total_jump_voxels_gt1": total_jumps,
            "total_spur_voxels": total_spurs,
            "total_pinch_voxels": total_pinches,
            "labels": per_label,
        });
        ws.update_stats(rev, "qa_core", built.clone())?;
        built
    };

    let ref_rev = reference_rev.or_else(|| (rev > 0).then_some(0));
    let deviation = match ref_rev {
        Some(r) if r != rev => Some(serde_json::to_value(diff_revisions(ws, r, rev, None)?)?),
        _ => None,
    };

    let mut report = json!({
        "revision": rev,
        "core": core,
        "deviation": deviation,
    });

    if let Some(dir) = out_dir {
        fs::create_dir_all(dir)?;
        let json_path = dir.join("report.json");
        let md_path = dir.join("report.md");
        fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
        let md = render_markdown(ws, rev, &report)?;
        fs::write(&md_path, md)?;
        report["qa_files"] = json!({
            "json": json_path.to_string_lossy(),
            "markdown": md_path.to_string_lossy(),
        });
    }

    Ok(report)
}

fn render_markdown(ws: &Workspace, rev: u64, report: &Value) -> Result<String> {
    let core = &report["core"];
    let mut md = String::new();
    md.push_str(&format!("# maskctl QA Report — Revision {rev}\n\n"));
    md.push_str(&format!(
        "- **Dimensions**: `{}`\n- **Spacing (mm)**: `{}`\n- **Orientation**: `{}`\n- **Foreground**: {} voxels ({:.1} mm³)\n- **Components**: {}\n- **Enclosed cavities**: {} voxels\n- **>1-voxel jumps (auto)**: {} voxels\n- **Spurs / Pinches**: {} / {} voxels\n\n",
        core["dimensions"],
        core["spacing_mm"],
        core["orientation"].as_str().unwrap_or(""),
        core["total_foreground_voxels"],
        core["total_foreground_mm3"].as_f64().unwrap_or(0.0),
        core["total_components"],
        core["total_cavity_voxels"],
        core["total_jump_voxels_gt1"],
        core["total_spur_voxels"],
        core["total_pinch_voxels"],
    ));

    md.push_str("## Per-Label Quality\n\n");
    md.push_str("| ID | Name | Voxels | Vol (mm³) | Components | Cavities | >1 Jumps | Stair-step Z | Spurs/Pinches |\n");
    md.push_str("|---:|---|---:|---:|---:|---:|---:|---:|---:|\n");
    if let Some(arr) = core["labels"].as_array() {
        for l in arr {
            md.push_str(&format!(
                "| {} | {} | {} | {:.1} | {} | {} | {} | {:.3} | {}/{} |\n",
                l["label"],
                l["name"].as_str().unwrap_or(""),
                l["voxels"],
                l["volume_mm3"].as_f64().unwrap_or(0.0),
                l["components"],
                l["enclosed_cavity_voxels"],
                l["jump_voxels_gt1"],
                l["stairstep_score_z"].as_f64().unwrap_or(0.0),
                l["spur_voxels"],
                l["pinch_voxels"],
            ));
        }
    }

    if let Some(dev) = report.get("deviation").filter(|v| !v.is_null()) {
        md.push_str(&format!(
            "\n## Deviation vs Revision {}\n\n- **Changed voxels**: {} (added {}, removed {}, relabeled {})\n- **Max surface shift**: {:.3} mm (p95: {:.3} mm, mean: {:.3} mm)\n",
            dev["rev_a"],
            dev["changed_voxels"],
            dev["added"],
            dev["removed"],
            dev["relabeled"],
            dev["max_surface_shift_mm"].as_f64().unwrap_or(0.0),
            dev["p95_surface_shift_mm"].as_f64().unwrap_or(0.0),
            dev["mean_surface_shift_mm"].as_f64().unwrap_or(0.0),
        ));
    }

    md.push_str("\n## Revision History\n\n| Rev | Branch | Command | Changed Voxels | Summary |\n|---:|---|---|---:|---|\n");
    for r in ws.primary_ancestors(rev)?.into_iter().rev() {
        let m = ws.meta(r)?;
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} |\n",
            m.rev, m.branch, m.command, m.changed_voxels, m.summary
        ));
    }
    Ok(md)
}
