//! Saved checks: facts about a labelmap that must stay true, re-tested together after edits.

use std::collections::BTreeMap;
use std::fs;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::analyze::diff::diff_revisions;
use crate::analyze::path::{PathSpec, Space, find_path, path_json};
use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::math::topology::connected_components_3d;
use crate::selection::label_bbox;
use crate::store::workspace::{Workspace, check_ref_name, write_json_atomic};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum Check {
    /// A path exists, optionally at least `min_radius_mm` wide.
    Connected {
        #[serde(flatten)]
        path: PathSpec,
        min_radius_mm: Option<f64>,
    },
    /// No path exists.
    Separated {
        #[serde(flatten)]
        path: PathSpec,
    },
    /// These labels are voxel-identical to revision `since`.
    LabelUnchanged { labels: Vec<u16>, since: u64 },
    /// These labels together form at most `max` face-connected pieces.
    MaxComponents { labels: Vec<u16>, max: usize },
    /// No voxel of `a` shares a face with a voxel of `b` (`0` = background).
    NoContact {
        a: Vec<u16>,
        b: Vec<u16>,
        bbox: Option<VoxelBox>,
    },
}

type Checks = BTreeMap<String, Check>;

fn load(ws: &Workspace) -> Result<Checks> {
    let path = ws.checks_path();
    if !path.is_file() {
        return Ok(Checks::new());
    }
    Ok(serde_json::from_str(&fs::read_to_string(path)?)?)
}

fn unknown(name: &str) -> MaskctlError {
    MaskctlError::not_found(format!("check {name:?} does not exist"))
}

/// Save a check after running it once, so a check that cannot run is refused right away.
pub fn add_check(ws: &Workspace, branch: &str, name: &str, check: Check) -> Result<Value> {
    check_ref_name(name, "check")?;
    let rev = ws.resolve_rev(branch, None)?;
    let (passed, details) = evaluate(ws, branch, rev, &check)?;
    let warnings = weak_spots(&check, &details);
    ws.with_lock(|| {
        let mut all = load(ws)?;
        all.insert(name.to_string(), check);
        write_json_atomic(&ws.checks_path(), &all)
    })?;
    Ok(json!({
        "added": name,
        "revision": rev,
        "passed": passed,
        "details": details,
        "warnings": warnings,
    }))
}

/// Ways in which a new check could keep passing although the opening it is meant for is damaged.
fn weak_spots(check: &Check, details: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Check::Connected {
        path,
        min_radius_mm,
    } = check
    {
        if path.via.is_empty() && details["only_way"].is_null() && details["radius_mm"].is_number()
        {
            out.push(format!(
                "the narrowest point {} is not in an opening closed all around, so this check may not test the opening you mean; name it with --via",
                details["narrowest_voxel"]
            ));
        }
        if details["only_way"] == false && path.via.is_empty() {
            out.push(format!(
                "another opening also connects these places, so this check passes even if the one at {} closes; name the opening with --via or limit the search with --within",
                details["narrowest_voxel"]
            ));
        }
        if min_radius_mm.is_none() && details["radius_mm"].is_number() {
            out.push(format!(
                "no --min-radius-mm: a much narrower opening would still pass; it is {:.2} mm now",
                details["radius_mm"].as_f64().unwrap_or_default()
            ));
        }
    }
    out
}

pub fn list_checks(ws: &Workspace) -> Result<Value> {
    Ok(json!({ "checks": load(ws)? }))
}

pub fn remove_check(ws: &Workspace, name: &str) -> Result<Value> {
    ws.with_lock(|| {
        let mut all = load(ws)?;
        all.remove(name).ok_or_else(|| unknown(name))?;
        write_json_atomic(&ws.checks_path(), &all)?;
        Ok(json!({ "removed": name }))
    })
}

/// Run all checks (or just `names`); any failure is an error so scripts can rely on the exit code.
pub fn run_checks(
    ws: &Workspace,
    branch: &str,
    rev: Option<u64>,
    names: &[String],
    against: Option<u64>,
) -> Result<Value> {
    let rev = ws.resolve_rev(branch, rev)?;
    let earlier = against.map(|r| ws.manifest(r)).transpose()?;
    let mut all = load(ws)?;
    if let Some(n) = names.iter().find(|n| !all.contains_key(*n)) {
        return Err(unknown(n));
    }
    if !names.is_empty() {
        all.retain(|k, _| names.contains(k));
    }
    if all.is_empty() {
        return Err(MaskctlError::usage(
            "no checks to run; add one with `maskctl check add NAME KIND ...`",
        ));
    }
    let mut results = Vec::new();
    let mut failed = Vec::new();
    let mut narrower = Vec::new();
    for (name, check) in &all {
        // A check that cannot run (say, its start point is now filled) has not been shown to hold.
        let (passed, mut details) = evaluate(ws, branch, rev, check)
            .unwrap_or_else(|e| (false, json!({ "error": e.to_string() })));
        if !passed {
            failed.push(name.clone());
        }
        if let Some(man) = &earlier
            && let Check::Connected { path, .. } = check
        {
            let then = find_path(ws, branch, man, path, Space::Labels)
                .map(|r| json!({ "connected": r.route.is_some(), "radius_mm": r.route.and_then(|r| r.radius_mm) }))
                .unwrap_or_else(|e| json!({ "error": e.to_string() }));
            if width(&details) + 1e-6 < width(&then) {
                narrower.push(json!({
                    "name": name,
                    "before_mm": then["radius_mm"],
                    "now_mm": details["radius_mm"],
                    "connected": details["connected"] == true,
                }));
            }
            details["against"] = then;
        }
        results.push(json!({ "name": name, "passed": passed, "details": details }));
    }
    let mut out = json!({ "revision": rev, "failed": failed, "results": results });
    if let Some(r) = against {
        out["against"] = json!(r);
        out["narrower"] = json!(narrower);
    }
    if failed.is_empty() {
        Ok(out)
    } else {
        Err(MaskctlError::rejected(
            "checks_failed",
            format!(
                "{} of {} checks failed on rev {rev}: {}",
                failed.len(),
                all.len(),
                failed.join(", ")
            ),
            out,
        ))
    }
}

/// How wide a measured way is. One without any solid voxel in range has no `radius_mm`.
fn width(way: &Value) -> f64 {
    match way["connected"] == true {
        true => way["radius_mm"].as_f64().unwrap_or(f64::INFINITY),
        false => 0.0,
    }
}

fn evaluate(ws: &Workspace, branch: &str, rev: u64, check: &Check) -> Result<(bool, Value)> {
    let man = ws.manifest(rev)?;
    match check {
        Check::Connected {
            path,
            min_radius_mm,
        } => {
            let res = find_path(ws, branch, &man, path, Space::Labels)?;
            // A route without any solid voxel in range is wider than any limit.
            let passed = res.route.as_ref().is_some_and(|r| {
                min_radius_mm.is_none_or(|min| r.radius_mm.is_none_or(|got| got + 1e-6 >= min))
            });
            Ok((passed, path_json(&man, &res)))
        }
        Check::Separated { path } => {
            let res = find_path(ws, branch, &man, path, Space::Labels)?;
            Ok((res.route.is_none(), path_json(&man, &res)))
        }
        Check::LabelUnchanged { labels, since } => {
            let mut changed = serde_json::Map::new();
            for &l in labels {
                let n = diff_revisions(ws, *since, rev, Some(l))?.changed_voxels;
                if n > 0 {
                    changed.insert(ws.label_name(l), json!(n));
                }
            }
            Ok((changed.is_empty(), json!({ "changed_voxels": changed })))
        }
        Check::MaxComponents { labels, max } => {
            let mut sizes = match label_bbox(&man, labels) {
                Some(b) => {
                    let roi = man.load_roi(&ws.objects_dir(), b)?;
                    let fg: Vec<bool> = roi.data.iter().map(|v| labels.contains(v)).collect();
                    connected_components_3d(&fg, roi.size(), false).1
                }
                None => Vec::new(),
            };
            sizes.sort_unstable_by(|a, b| b.cmp(a));
            Ok((
                sizes.len() <= *max,
                json!({ "components": sizes.len(), "largest": &sizes[..sizes.len().min(5)] }),
            ))
        }
        Check::NoContact { a, b, bbox } => {
            if let Some(l) = a.iter().find(|l| b.contains(l)) {
                return Err(MaskctlError::usage(format!(
                    "label {l} is on both sides of a no-contact check"
                )));
            }
            let dims = man.geometry.dimensions;
            // Contacts lie next to whichever side is not background.
            let solid = if a.contains(&0) { b } else { a };
            let area = label_bbox(&man, solid)
                .map(|s| s.padded(1, dims))
                .and_then(|s| bbox.map_or(Some(s), |b| s.intersect(b)));
            let Some(area) = area else {
                return Ok((true, json!({ "contact_faces": 0 })));
            };
            let roi = man.load_roi(&ws.objects_dir(), area)?;
            let sz = roi.size();
            let stride = [1, sz[0], sz[0] * sz[1]];
            let mut faces = 0u64;
            let mut first = None;
            for (i, v) in roi.data.iter().enumerate() {
                let p = [i % sz[0], i / sz[0] % sz[1], i / stride[2]];
                for axis in 0..3 {
                    if p[axis] + 1 == sz[axis] {
                        continue;
                    }
                    let w = &roi.data[i + stride[axis]];
                    if (a.contains(v) && b.contains(w)) || (a.contains(w) && b.contains(v)) {
                        faces += 1;
                        first.get_or_insert(p);
                    }
                }
            }
            let example: Option<[u32; 3]> =
                first.map(|p| std::array::from_fn(|k| area.min[k] + p[k] as u32));
            Ok((
                faces == 0,
                json!({ "contact_faces": faces, "example_voxel": example }),
            ))
        }
    }
}
