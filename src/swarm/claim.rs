//! Spatial and label leases (`claims`) for non-overlapping multi-agent `/swarm` edits.

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{MaskctlError, Result};
use crate::geometry::{VoxelBox, now_iso};
use crate::store::manifest::ChangeStats;
use crate::store::workspace::{Workspace, check_ref_name, write_json_atomic};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Claim {
    pub name: String,
    pub owner: String,
    pub box_ijk: Option<VoxelBox>,
    #[serde(default)]
    pub labels: Vec<u16>,
    #[serde(default)]
    pub allow_overlap: bool,
    pub created: String,
}

impl Claim {
    pub fn overlaps(&self, other: &Self) -> bool {
        let box_overlap = match (self.box_ijk, other.box_ijk) {
            (Some(a), Some(b)) => a.intersect(b).is_some(),
            _ => true, // None means full volume
        };
        if !box_overlap {
            return false;
        }
        if self.labels.is_empty() || other.labels.is_empty() {
            return true; // empty means all labels
        }
        self.labels.iter().any(|l| other.labels.contains(l))
    }

    pub fn allows_change(
        &self,
        changed_bbox: Option<VoxelBox>,
        touched_labels: &[u16],
    ) -> Option<String> {
        if let (Some(cbox), Some(edit_bb)) = (self.box_ijk, changed_bbox)
            && (edit_bb.min[0] < cbox.min[0]
                || edit_bb.min[1] < cbox.min[1]
                || edit_bb.min[2] < cbox.min[2]
                || edit_bb.max[0] > cbox.max[0]
                || edit_bb.max[1] > cbox.max[1]
                || edit_bb.max[2] > cbox.max[2])
        {
            return Some(format!(
                "edit changed voxels in {:?}..{:?}, outside claim {:?} box {:?}..{:?}",
                edit_bb.min, edit_bb.max, self.name, cbox.min, cbox.max
            ));
        }
        if !self.labels.is_empty() {
            let disallowed: Vec<u16> = touched_labels
                .iter()
                .copied()
                .filter(|l| *l != 0 && !self.labels.contains(l))
                .collect();
            if !disallowed.is_empty() {
                return Some(format!(
                    "edit touched labels {disallowed:?} outside claim {:?} labels {:?}",
                    self.name, self.labels
                ));
            }
        }
        None
    }
}

fn claim_path(ws: &Workspace, name: &str) -> PathBuf {
    ws.claims_dir().join(format!("{name}.json"))
}

pub fn list_claims(ws: &Workspace) -> Result<Vec<Claim>> {
    let dir = ws.claims_dir();
    let mut out: Vec<Claim> = Vec::new();
    if dir.is_dir() {
        for entry in fs::read_dir(dir)? {
            let p = entry?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                out.push(serde_json::from_str(&fs::read_to_string(&p)?)?);
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

pub fn load_claim(ws: &Workspace, name: &str) -> Result<Claim> {
    check_ref_name(name, "claim")?;
    let p = claim_path(ws, name);
    if !p.is_file() {
        return Err(MaskctlError::not_found(format!(
            "claim {name:?} does not exist"
        )));
    }
    Ok(serde_json::from_str(&fs::read_to_string(p)?)?)
}

pub fn set_claim(
    ws: &Workspace,
    name: &str,
    owner: String,
    box_ijk: Option<VoxelBox>,
    labels: Vec<u16>,
    allow_overlap: bool,
) -> Result<Claim> {
    check_ref_name(name, "claim")?;
    if box_ijk.is_none() && labels.is_empty() {
        return Err(MaskctlError::usage(
            "claim must restrict at least one of --box/--world-box or --labels",
        ));
    }
    ws.with_lock(|| {
        let new_claim = Claim {
            name: name.to_string(),
            owner,
            box_ijk,
            labels,
            allow_overlap,
            created: now_iso(),
        };
        if !allow_overlap {
            for existing in list_claims(ws)? {
                if existing.name == name || existing.allow_overlap {
                    continue;
                }
                if new_claim.overlaps(&existing) {
                    return Err(MaskctlError::rejected(
                        "claim_overlap",
                        format!(
                            "claim {name:?} overlaps active claim {:?} (owner {:?}); adjust bounds/labels or pass --allow-overlap",
                            existing.name, existing.owner
                        ),
                        json!({
                            "claim": name,
                            "conflicts_with": existing.name,
                            "other_owner": existing.owner,
                            "other_box": existing.box_ijk,
                            "other_labels": existing.labels,
                        }),
                    ));
                }
            }
        }
        write_json_atomic(&claim_path(ws, name), &new_claim)?;
        Ok(new_claim)
    })
}

pub fn release_claim(ws: &Workspace, name: &str) -> Result<()> {
    check_ref_name(name, "claim")?;
    ws.with_lock(|| {
        let p = claim_path(ws, name);
        if !p.is_file() {
            return Err(MaskctlError::not_found(format!(
                "claim {name:?} does not exist"
            )));
        }
        fs::remove_file(p)?;
        // Detach from any branches referencing it.
        for mut b in ws.list_branch_refs()? {
            if b.claim.as_deref() == Some(name) {
                b.claim = None;
                ws.save_branch_ref(&b)?;
            }
        }
        Ok(())
    })
}

/// Pre-commit gate: verify `stats` respects the branch's assigned claim (and does not trespass into
/// another active non-overlapping claim).
pub fn verify_claim(ws: &Workspace, branch: &str, stats: &ChangeStats) -> Result<()> {
    if stats.changed_voxels == 0 {
        return Ok(());
    }
    let bref = ws.branch_ref(branch)?;
    let all_claims = list_claims(ws)?;

    if let Some(ref cname) = bref.claim
        && let Some(my_claim) = all_claims.iter().find(|c| &c.name == cname)
        && let Some(reason) = my_claim.allows_change(stats.changed_bbox, &stats.touched_labels)
    {
        return Err(MaskctlError::rejected(
            "claim_violation",
            reason,
            json!({
                "branch": branch,
                "claim": my_claim.name,
                "claim_box": my_claim.box_ijk,
                "claim_labels": my_claim.labels,
                "changed_bbox": stats.changed_bbox,
                "touched_labels": stats.touched_labels,
            }),
        ));
    }

    // Also block trespassing into *another* worker's exclusive claim (when branch does not own it).
    let Some(edit_bb) = stats.changed_bbox else {
        return Ok(());
    };
    for other in &all_claims {
        if bref.claim.as_deref() == Some(other.name.as_str()) || other.allow_overlap {
            continue;
        }
        // Only enforce foreign-claim protection on worker branches (or when owner differs).
        if bref.owner.is_some() && bref.owner.as_deref() == Some(other.owner.as_str()) {
            continue;
        }
        if branch == "main" && bref.claim.is_none() {
            continue;
        }
        let box_hit = other
            .box_ijk
            .map(|cb| cb.intersect(edit_bb).is_some())
            .unwrap_or(true);
        let label_hit = other.labels.is_empty()
            || stats
                .touched_labels
                .iter()
                .any(|l| other.labels.contains(l));
        if box_hit && label_hit {
            return Err(MaskctlError::rejected(
                "foreign_claim_violation",
                format!(
                    "branch {branch:?} attempted to modify voxels inside active claim {:?} (owner {:?})",
                    other.name, other.owner
                ),
                json!({
                    "branch": branch,
                    "other_claim": other.name,
                    "other_owner": other.owner,
                    "other_box": other.box_ijk,
                    "other_labels": other.labels,
                    "changed_bbox": edit_bb,
                }),
            ));
        }
    }
    Ok(())
}
