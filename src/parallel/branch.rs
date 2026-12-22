//! Lightweight worker branches and their live overlap status.

use std::collections::{BTreeMap, HashSet};
use std::fs;

use serde::Serialize;

use crate::error::{MaskctlError, Result};
use crate::geometry::now_iso;
use crate::parallel::claim::{Claim, list_claims};
use crate::store::workspace::{BranchRef, DEFAULT_BRANCH, Workspace, check_ref_name};

#[derive(Clone, Debug, Serialize)]
pub struct BranchSummary {
    pub name: String,
    pub head: u64,
    pub base: u64,
    pub owner: Option<String>,
    pub claim: Option<String>,
    pub dirty_chunks: usize,
    pub is_default: bool,
    pub updated: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct BranchOverlap {
    pub branch_a: String,
    pub branch_b: String,
    pub shared_dirty_chunks: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkspaceStatus {
    pub active_branch: String,
    pub head: u64,
    pub lock_active: bool,
    pub branches: Vec<BranchSummary>,
    pub claims: Vec<Claim>,
    pub dirty_chunk_overlaps: Vec<BranchOverlap>,
}

pub fn create_branch(
    ws: &Workspace,
    name: &str,
    from: Option<&str>,
    owner: Option<String>,
    claim: Option<String>,
) -> Result<BranchRef> {
    check_ref_name(name, "branch")?;
    ws.with_lock(|| {
        if ws.branch_path(name).is_file() {
            return Err(MaskctlError::usage(format!(
                "branch {name:?} already exists"
            )));
        }
        if let Some(ref c) = claim
            && !ws.claims_dir().join(format!("{c}.json")).is_file()
        {
            return Err(MaskctlError::not_found(format!(
                "claim {c:?} does not exist (create it with `maskctl claim set {c} ...`)"
            )));
        }
        let base_rev = match from {
            None => ws.branch_ref(&ws.default_branch()?)?.head,
            Some(spec) => {
                if let Ok(r) = spec.parse::<u64>() {
                    let _ = ws.meta(r)?;
                    r
                } else {
                    ws.branch_ref(spec)?.head
                }
            }
        };
        let bref = BranchRef {
            name: name.to_string(),
            head: base_rev,
            redo: Vec::new(),
            base: base_rev,
            owner,
            claim,
            updated: now_iso(),
        };
        ws.save_branch_ref(&bref)?;
        Ok(bref)
    })
}

pub fn delete_branch(ws: &Workspace, name: &str) -> Result<()> {
    check_ref_name(name, "branch")?;
    if name == DEFAULT_BRANCH {
        return Err(MaskctlError::usage("cannot delete the main branch"));
    }
    ws.with_lock(|| {
        let p = ws.branch_path(name);
        if !p.is_file() {
            return Err(MaskctlError::not_found(format!(
                "branch {name:?} does not exist"
            )));
        }
        if ws.default_branch()? == name {
            ws.set_default_branch(DEFAULT_BRANCH)?;
        }
        fs::remove_file(p)?;
        Ok(())
    })
}

fn dirty_chunk_set(ws: &Workspace, rev_a: u64, rev_b: u64) -> Result<HashSet<usize>> {
    if rev_a == rev_b {
        return Ok(HashSet::new());
    }
    let ma = ws.manifest(rev_a)?;
    let mb = ws.manifest(rev_b)?;
    if ma.chunks.len() != mb.chunks.len() {
        return Ok((0..mb.chunks.len()).collect());
    }
    Ok(ma
        .chunks
        .iter()
        .zip(mb.chunks.iter())
        .enumerate()
        .filter_map(|(i, (a, b))| (!a.eq_content(b)).then_some(i))
        .collect())
}

pub fn list_branches(ws: &Workspace) -> Result<Vec<BranchSummary>> {
    let default_b = ws.default_branch()?;
    let refs = ws.list_branch_refs()?;
    let mut out = Vec::with_capacity(refs.len());
    for b in refs {
        let dirty = dirty_chunk_set(ws, b.base, b.head)?.len();
        out.push(BranchSummary {
            is_default: b.name == default_b,
            name: b.name,
            head: b.head,
            base: b.base,
            owner: b.owner,
            claim: b.claim,
            dirty_chunks: dirty,
            updated: b.updated,
        });
    }
    Ok(out)
}

pub fn workspace_status(ws: &Workspace, active_branch: &str) -> Result<WorkspaceStatus> {
    let bref = ws.branch_ref(active_branch)?;
    let cfg = ws.config()?;
    let branches = list_branches(ws)?;
    let claims = list_claims(ws)?;

    // Compute dirty chunks since LCA with main (or base) for every non-main branch to warn early.
    let main_head = ws.branch_ref(DEFAULT_BRANCH).map(|b| b.head).unwrap_or(0);
    let mut dirty_by_branch: BTreeMap<String, HashSet<usize>> = BTreeMap::new();
    for b in &branches {
        if b.name == DEFAULT_BRANCH {
            continue;
        }
        let lca = ws.lca(main_head, b.head).unwrap_or(b.base);
        let d = dirty_chunk_set(ws, lca, b.head)?;
        if !d.is_empty() {
            dirty_by_branch.insert(b.name.clone(), d);
        }
    }

    let names: Vec<&String> = dirty_by_branch.keys().collect();
    let mut overlaps = Vec::new();
    for i in 0..names.len() {
        for j in (i + 1)..names.len() {
            let sa = &dirty_by_branch[names[i]];
            let sb = &dirty_by_branch[names[j]];
            let shared = sa.intersection(sb).count();
            if shared > 0 {
                overlaps.push(BranchOverlap {
                    branch_a: names[i].clone(),
                    branch_b: names[j].clone(),
                    shared_dirty_chunks: shared,
                });
            }
        }
    }

    Ok(WorkspaceStatus {
        active_branch: active_branch.to_string(),
        head: bref.head,
        lock_active: cfg.lock.is_some(),
        branches,
        claims,
        dirty_chunk_overlaps: overlaps,
    })
}
