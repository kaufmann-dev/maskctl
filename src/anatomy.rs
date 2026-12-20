//! Anatomy lock (deviation & label/selection protection), craniometric landmarks, and 3D Slicer export.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::analyze::diff::surface_shift_stats;
use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::selection::load_selection;
use crate::store::manifest::{ChangeStats, RevisionManifest};
use crate::store::workspace::{AnatomyLock, Workspace, check_ref_name, write_json_atomic};

pub const STANDARD_LANDMARKS: &[&str] = &[
    "nasion",
    "glabella",
    "opisthocranion",
    "euryon_l",
    "euryon_r",
    "zygion_l",
    "zygion_r",
    "porion_l",
    "porion_r",
    "orbitale_l",
    "orbitale_r",
    "prosthion",
    "menton",
    "gonion_l",
    "gonion_r",
    "bregma",
    "lambda",
    "basion",
    "opisthion",
];

pub const STANDARD_MEASURES: &[(&str, &str, &str)] = &[
    ("cranial_length", "glabella", "opisthocranion"),
    ("cranial_breadth", "euryon_l", "euryon_r"),
    ("bizygomatic_breadth", "zygion_l", "zygion_r"),
    ("basion_bregma_height", "basion", "bregma"),
    ("upper_facial_height", "nasion", "prosthion"),
    ("total_facial_height", "nasion", "menton"),
    ("bigonial_breadth", "gonion_l", "gonion_r"),
    ("biporionic_breadth", "porion_l", "porion_r"),
    ("cranial_base_length", "basion", "nasion"),
    ("foramen_magnum_length", "basion", "opisthion"),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Landmark {
    pub name: String,
    pub voxel: [f64; 3],
    pub world_mm: [f64; 3],
    pub label: u16,
    pub snapped_mm: f64,
    pub revision: u64,
}

// --------------------------------------------------------------------------- Anatomy lock

pub fn set_lock(
    ws: &Workspace,
    branch: &str,
    max_deviation_mm: f64,
    reference: Option<u64>,
    protect_labels: Vec<u16>,
    protect_selections: Vec<String>,
) -> Result<AnatomyLock> {
    if !max_deviation_mm.is_finite() || max_deviation_mm <= 0.0 {
        return Err(MaskctlError::usage("--max-deviation-mm must be positive"));
    }
    for s in &protect_selections {
        let _ = load_selection(ws, branch, s)?;
    }
    let ref_rev = ws.resolve_rev(branch, reference)?;
    let lock = AnatomyLock {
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

/// Verify that transitioning from `parent` to `candidate` respects the workspace anatomy lock.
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
            format!("rejected by anatomy lock: protected label(s) {bad_labels:?} would change"),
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
                            "rejected by anatomy lock: {violations} voxels inside protected selection {sel_name:?} would change"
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
                    "rejected by anatomy lock: surface deviation {max_d:.3} mm exceeds limit {:.3} mm vs revision {}",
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

// --------------------------------------------------------------------------- Landmarks

pub fn load_landmarks(ws: &Workspace) -> Result<BTreeMap<String, Landmark>> {
    let p = ws.landmarks_path();
    if !p.is_file() {
        return Ok(BTreeMap::new());
    }
    Ok(serde_json::from_str(&fs::read_to_string(p)?)?)
}

pub fn set_landmark(
    ws: &Workspace,
    rev: u64,
    name: &str,
    at_voxel: [f64; 3],
    snap_radius_vox: u32,
) -> Result<Landmark> {
    check_ref_name(name, "landmark")?;
    let man = ws.manifest(rev)?;
    let dims = man.geometry.dimensions;
    let cx = at_voxel[0].round().clamp(0.0, (dims[0] - 1) as f64) as u32;
    let cy = at_voxel[1].round().clamp(0.0, (dims[1] - 1) as f64) as u32;
    let cz = at_voxel[2].round().clamp(0.0, (dims[2] - 1) as f64) as u32;

    let search = VoxelBox::new([cx, cy, cz], [cx, cy, cz])?.padded(snap_radius_vox, dims);
    let roi = man.load_roi(&ws.objects_dir(), search)?;
    let sz = roi.size();
    let target_w = DVec3::from_array(man.geometry.voxel_to_world(at_voxel));

    let mut best_d2 = f64::INFINITY;
    let mut best_vox = at_voxel;
    let mut best_w = target_w;
    let mut best_lbl = 0u16;

    for z in 0..sz[2] {
        for y in 0..sz[1] {
            for x in 0..sz[0] {
                let lbl = roi.get_local(x, y, z);
                if lbl == 0 {
                    continue;
                }
                // Prefer surface voxels.
                let is_surf = (x == 0 || roi.get_local(x - 1, y, z) == 0)
                    || (x + 1 == sz[0] || roi.get_local(x + 1, y, z) == 0)
                    || (y == 0 || roi.get_local(x, y - 1, z) == 0)
                    || (y + 1 == sz[1] || roi.get_local(x, y + 1, z) == 0)
                    || (z == 0 || roi.get_local(x, y, z - 1) == 0)
                    || (z + 1 == sz[2] || roi.get_local(x, y, z + 1) == 0);
                if !is_surf {
                    continue;
                }
                let v = [
                    f64::from(search.min[0] + x as u32),
                    f64::from(search.min[1] + y as u32),
                    f64::from(search.min[2] + z as u32),
                ];
                let w = DVec3::from_array(man.geometry.voxel_to_world(v));
                let d2 = (w - target_w).length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_vox = v;
                    best_w = w;
                    best_lbl = lbl;
                }
            }
        }
    }

    let snapped_mm = if best_d2.is_finite() {
        best_d2.sqrt()
    } else {
        0.0
    };
    let lm = Landmark {
        name: name.to_string(),
        voxel: best_vox,
        world_mm: best_w.to_array(),
        label: best_lbl,
        snapped_mm,
        revision: rev,
    };

    ws.with_lock(|| {
        let mut all = load_landmarks(ws)?;
        all.insert(name.to_string(), lm.clone());
        write_json_atomic(&ws.landmarks_path(), &all)?;
        Ok(lm)
    })
}

pub fn remove_landmark(ws: &Workspace, name: &str) -> Result<()> {
    ws.with_lock(|| {
        let mut all = load_landmarks(ws)?;
        if all.remove(name).is_none() {
            return Err(MaskctlError::not_found(format!(
                "landmark {name:?} does not exist"
            )));
        }
        write_json_atomic(&ws.landmarks_path(), &all)?;
        Ok(())
    })
}

pub fn measure_landmarks(ws: &Workspace, between: Option<(&str, &str)>) -> Result<Value> {
    let all = load_landmarks(ws)?;
    if let Some((a, b)) = between {
        let la = all
            .get(a)
            .ok_or_else(|| MaskctlError::not_found(format!("landmark {a:?} not set")))?;
        let lb = all
            .get(b)
            .ok_or_else(|| MaskctlError::not_found(format!("landmark {b:?} not set")))?;
        let d = (DVec3::from_array(la.world_mm) - DVec3::from_array(lb.world_mm)).length();
        return Ok(json!({
            "between": [a, b],
            "distance_mm": d,
        }));
    }

    let mut out = serde_json::Map::new();
    for &(key, a, b) in STANDARD_MEASURES {
        if let (Some(la), Some(lb)) = (all.get(a), all.get(b)) {
            let d = (DVec3::from_array(la.world_mm) - DVec3::from_array(lb.world_mm)).length();
            out.insert(
                key.to_string(),
                json!({ "between": [a, b], "distance_mm": d }),
            );
        }
    }
    Ok(json!({ "measurements": Value::Object(out) }))
}

pub fn export_slicer_mrk(ws: &Workspace, output: &Path, coord_system: &str) -> Result<Value> {
    let lps = match coord_system.to_ascii_uppercase().as_str() {
        "LPS" => true,
        "RAS" => false,
        other => {
            return Err(MaskctlError::usage(format!(
                "invalid coordinate system {other:?}: use LPS or RAS"
            )));
        }
    };
    let all = load_landmarks(ws)?;
    let control_points: Vec<Value> = all
        .values()
        .enumerate()
        .map(|(i, lm)| {
            let pos = if lps {
                [-lm.world_mm[0], -lm.world_mm[1], lm.world_mm[2]]
            } else {
                lm.world_mm
            };
            json!({
                "id": (i + 1).to_string(),
                "label": lm.name,
                "position": pos,
                "positionStatus": "defined",
            })
        })
        .collect();
    let doc = json!({
        "@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [{
            "type": "Fiducial",
            "coordinateSystem": if lps { "LPS" } else { "RAS" },
            "coordinateUnits": "mm",
            "controlPoints": control_points,
        }]
    });
    if let Some(p) = output.parent()
        && !p.as_os_str().is_empty()
    {
        fs::create_dir_all(p)?;
    }
    fs::write(output, serde_json::to_string_pretty(&doc)?)?;
    Ok(json!({
        "output": output.to_string_lossy(),
        "coordinate_system": if lps { "LPS" } else { "RAS" },
        "count": all.len(),
    }))
}
