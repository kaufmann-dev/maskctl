//! Edit lock: a ceiling on surface deviation plus labels and selections that must not change.

use serde_json::{Value, json};

use crate::analyze::diff::surface_shift_stats;
use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::selection::load_selection;
use crate::store::manifest::{ChangeStats, RevisionManifest};
use crate::store::workspace::{EditLock, Workspace};

pub fn set_lock(
    ws: &Workspace,
    branch: &str,
    max_deviation_mm: f64,
    reference: Option<u64>,
    protect_labels: Vec<u16>,
    protect_selections: Vec<String>,
) -> Result<EditLock> {
    if !max_deviation_mm.is_finite() || max_deviation_mm <= 0.0 {
        return Err(MaskctlError::usage("--max-deviation-mm must be positive"));
    }
    for s in &protect_selections {
        let _ = load_selection(ws, branch, s)?;
    }
    let ref_rev = ws.resolve_rev(branch, reference)?;
    let lock = EditLock {
        max_deviation_mm,
        reference_rev: ref_rev,
        protect_labels,
        protect_selections,
    };
    ws.with_lock(|| {
        let mut cfg = ws.config()?;
        cfg.lock = Some(lock.clone());
        ws.save_config(&cfg)?;
        Ok(lock)
    })
}

pub fn clear_lock(ws: &Workspace) -> Result<()> {
    ws.with_lock(|| {
        let mut cfg = ws.config()?;
        cfg.lock = None;
        ws.save_config(&cfg)?;
        Ok(())
    })
}

/// Verify that transitioning from `parent` to `candidate` respects the workspace edit lock.
pub fn verify_lock(
    ws: &Workspace,
    branch: &str,
    parent: &RevisionManifest,
    candidate: &RevisionManifest,
    stats: &ChangeStats,
    allowed_box: Option<VoxelBox>,
) -> Result<Option<Value>> {
    let cfg = ws.config()?;
    let Some(lock) = cfg.lock else {
        return Ok(None);
    };
    if stats.changed_voxels == 0 {
        return Ok(Some(json!({ "checked": true, "max_deviation_mm": 0.0 })));
    }

    // 1. Protected labels cannot be modified at all.
    let bad_labels: Vec<u16> = stats
        .touched_labels
        .iter()
        .copied()
        .filter(|l| lock.protect_labels.contains(l))
        .collect();
    if !bad_labels.is_empty() {
        return Err(MaskctlError::rejected(
            "protected_label",
            format!("rejected by edit lock: protected label(s) {bad_labels:?} would change"),
            json!({ "protected_labels": bad_labels }),
        ));
    }

    // 2. Protected selections cannot change any voxel.
    if let Some(cbb) = stats.changed_bbox {
        for sel_name in &lock.protect_selections {
            let sel = load_selection(ws, branch, sel_name)?;
            if let Some(sbb) = sel.meta.bbox
                && let Some(inter) = sbb.intersect(cbb)
            {
                let smask = sel.to_mask(inter);
                let rp = parent.load_roi(&ws.objects_dir(), inter)?;
                let rc = candidate.load_roi(&ws.objects_dir(), inter)?;
                let mut violations = 0u64;
                for (i, &m) in smask.iter().enumerate() {
                    if m && rp.data[i] != rc.data[i] {
                        violations += 1;
                    }
                }
                if violations > 0 {
                    return Err(MaskctlError::rejected(
                        "protected_selection",
                        format!(
                            "rejected by edit lock: {violations} voxels inside protected selection {sel_name:?} would change"
                        ),
                        json!({ "selection": sel_name, "violations": violations }),
                    ));
                }
            }
        }
    }

    // 3. Deviation check against reference revision outside exempt box (or across changed bbox).
    let ref_man = ws.manifest(lock.reference_rev)?;
    if let Some(cbb) = stats.changed_bbox {
        // If an allowed box completely contains the change, still report deviation; check strictly
        // when change exceeds allowed box or always enforce global ceiling against lock limit.
        let check_box = match allowed_box {
            Some(ab) if ab.contains(cbb.min) && ab.contains(cbb.max) => cbb,
            _ => cbb,
        };
        let (max_d, p95_d, _) =
            surface_shift_stats(&ref_man, candidate, &ws.objects_dir(), check_box, None)?;
        if max_d > lock.max_deviation_mm {
            return Err(MaskctlError::rejected(
                "deviation_exceeded",
                format!(
                    "rejected by edit lock: surface deviation {max_d:.3} mm exceeds limit {:.3} mm vs revision {}",
                    lock.max_deviation_mm, lock.reference_rev
                ),
                json!({
                    "max_deviation_mm": max_d,
                    "p95_deviation_mm": p95_d,
                    "limit_mm": lock.max_deviation_mm,
                    "reference_rev": lock.reference_rev,
                }),
            ));
        }
        return Ok(Some(json!({
            "reference_rev": lock.reference_rev,
            "max_deviation_mm": max_d,
            "limit_mm": lock.max_deviation_mm,
        })));
    }

    Ok(Some(json!({ "checked": true, "max_deviation_mm": 0.0 })))
}
