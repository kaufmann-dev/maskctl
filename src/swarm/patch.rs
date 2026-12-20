//! Portable LZ4 sparse delta `.maskpatch` files for isolated Antigravity `/swarm` workspaces.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::store::chunk::{CHUNK_SIZE, CHUNK_VOXELS, ChunkData, hash_to_hex, write_object};
use crate::store::manifest::{ChangeStats, ManifestChunk, RevisionManifest};
use crate::store::workspace::Workspace;
use crate::swarm::merge::MergeStrategy;

const PATCH_MAGIC: &[u8; 4] = b"MKP1";

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ChunkDelta {
    chunk_idx: usize,
    /// Sparse `(local_idx, old_label, new_label)` entries.
    edits: Vec<(u16, u16, u16)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MaskPatchFile {
    version: u32,
    dimensions: [u32; 3],
    base_tree_hash: String,
    source_tree_hash: String,
    from_rev: u64,
    to_rev: u64,
    branch: String,
    label_names: BTreeMap<u16, String>,
    deltas: Vec<ChunkDelta>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PatchExportResult {
    pub output: String,
    pub from_rev: u64,
    pub to_rev: u64,
    pub base_tree_hash: String,
    pub source_tree_hash: String,
    pub changed_chunks: usize,
    pub changed_voxels: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PatchApplyResult {
    pub applied: bool,
    pub dry_run: bool,
    pub branch: String,
    pub new_rev: Option<u64>,
    pub changed_chunks: usize,
    pub changed_voxels: u64,
    pub conflict_voxels: u64,
    pub conflict_bbox: Option<VoxelBox>,
    pub conflict_coords: Vec<[u32; 3]>,
}

pub fn export_patch(
    ws: &Workspace,
    branch: &str,
    from_rev: u64,
    to_rev: u64,
    output: &Path,
) -> Result<PatchExportResult> {
    let base = ws.manifest(from_rev)?;
    let target = ws.manifest(to_rev)?;
    if base.geometry.dimensions != target.geometry.dimensions {
        return Err(MaskctlError::rejected(
            "grid_mismatch",
            "cannot export patch across revisions with different grid dimensions",
            json!({}),
        ));
    }

    let objects_dir = ws.objects_dir();
    let mut deltas = Vec::new();
    let mut total_voxels = 0u64;

    for cidx in 0..base.chunks.len() {
        if base.chunks[cidx].eq_content(&target.chunks[cidx]) {
            continue;
        }
        let bd = base.load_chunk(&objects_dir, cidx)?;
        let td = target.load_chunk(&objects_dir, cidx)?;
        let [cx, cy, cz] = base.chunk_coords(cidx);
        let [vx, vy, vz] = base.valid_chunk_size(cx, cy, cz);
        let mut edits = Vec::new();
        for lz in 0..vz {
            for ly in 0..vy {
                let row = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                for lx in 0..vx {
                    let old_v = bd.get(lx, ly, lz);
                    let new_v = td.get(lx, ly, lz);
                    if old_v != new_v {
                        edits.push(((row + lx) as u16, old_v, new_v));
                    }
                }
            }
        }
        if !edits.is_empty() {
            total_voxels += edits.len() as u64;
            deltas.push(ChunkDelta {
                chunk_idx: cidx,
                edits,
            });
        }
    }

    let patch = MaskPatchFile {
        version: 1,
        dimensions: base.geometry.dimensions,
        base_tree_hash: hash_to_hex(&base.tree_hash),
        source_tree_hash: hash_to_hex(&target.tree_hash),
        from_rev,
        to_rev,
        branch: branch.to_string(),
        label_names: ws.label_names_map()?,
        deltas,
    };

    let json_bytes = serde_json::to_vec(&patch)?;
    let compressed = lz4_flex::compress_prepend_size(&json_bytes);
    if let Some(p) = output.parent()
        && !p.as_os_str().is_empty()
    {
        fs::create_dir_all(p)?;
    }
    let mut f = fs::File::create(output)?;
    f.write_all(PATCH_MAGIC)?;
    f.write_all(&compressed)?;
    f.flush()?;
    let bytes = fs::metadata(output)?.len();

    Ok(PatchExportResult {
        output: fs::canonicalize(output)
            .unwrap_or_else(|_| output.to_path_buf())
            .to_string_lossy()
            .to_string(),
        from_rev,
        to_rev,
        base_tree_hash: patch.base_tree_hash,
        source_tree_hash: patch.source_tree_hash,
        changed_chunks: patch.deltas.len(),
        changed_voxels: total_voxels,
        bytes,
    })
}

pub fn apply_patch(
    ws: &Workspace,
    branch: &str,
    patch_path: &Path,
    strategy: MergeStrategy,
    dry_run: bool,
) -> Result<PatchApplyResult> {
    let raw = fs::read(patch_path)?;
    if raw.len() < 4 || &raw[0..4] != PATCH_MAGIC {
        return Err(MaskctlError::invalid_format(
            "invalid .maskpatch magic header",
        ));
    }
    let json_bytes = lz4_flex::decompress_size_prepended(&raw[4..])
        .map_err(|e| MaskctlError::invalid_format(format!("corrupt .maskpatch LZ4: {e}")))?;
    let patch: MaskPatchFile = serde_json::from_slice(&json_bytes)?;

    let head_rev = ws.branch_ref(branch)?.head;
    let cur = ws.manifest(head_rev)?;
    if cur.geometry.dimensions != patch.dimensions {
        return Err(MaskctlError::rejected(
            "grid_mismatch",
            format!(
                "patch dimensions {:?} do not match workspace dimensions {:?}",
                patch.dimensions, cur.geometry.dimensions
            ),
            json!({}),
        ));
    }

    let objects_dir = ws.objects_dir();
    let mut out_chunks = cur.chunks.clone();
    let mut stats = ChangeStats::default();
    let mut conflict_voxels = 0u64;
    let mut cf_min = [u32::MAX; 3];
    let mut cf_max = [0u32; 3];
    let mut conflict_coords = Vec::new();

    for cd in &patch.deltas {
        if cd.chunk_idx >= cur.chunks.len() {
            return Err(MaskctlError::invalid_format("patch chunk_idx out of range"));
        }
        let existing = cur.load_chunk(&objects_dir, cd.chunk_idx)?;
        let mut buf = existing.to_dense_u16();
        let [cx, cy, cz] = cur.chunk_coords(cd.chunk_idx);
        let [vx, vy, vz] = cur.valid_chunk_size(cx, cy, cz);
        let x0 = cx * CHUNK_SIZE as u32;
        let y0 = cy * CHUNK_SIZE as u32;
        let z0 = cz * CHUNK_SIZE as u32;
        let mut chunk_changed = 0u64;

        for &(li, old_v, new_v) in &cd.edits {
            let idx = usize::from(li);
            if idx >= CHUNK_VOXELS {
                continue;
            }
            let cur_v = buf[idx];
            let lx = (idx % CHUNK_SIZE) as u32;
            let ly = ((idx / CHUNK_SIZE) % CHUNK_SIZE) as u32;
            let lz = (idx / (CHUNK_SIZE * CHUNK_SIZE)) as u32;
            let p = [x0 + lx, y0 + ly, z0 + lz];

            let chosen = if cur_v == old_v || cur_v == new_v {
                new_v
            } else {
                conflict_voxels += 1;
                for a in 0..3 {
                    cf_min[a] = cf_min[a].min(p[a]);
                    cf_max[a] = cf_max[a].max(p[a]);
                }
                if conflict_coords.len() < 100_000 {
                    conflict_coords.push(p);
                }
                match strategy {
                    MergeStrategy::Fail | MergeStrategy::Ours => cur_v,
                    MergeStrategy::Theirs => new_v,
                    MergeStrategy::Union => {
                        if new_v != 0 {
                            new_v
                        } else {
                            cur_v
                        }
                    }
                    MergeStrategy::LabelPriority => cur_v.max(new_v),
                }
            };

            if chosen != cur_v {
                buf[idx] = chosen;
                chunk_changed += 1;
                stats.changed_voxels += 1;
                if cur_v == 0 {
                    stats.added += 1;
                } else if chosen == 0 {
                    stats.removed += 1;
                } else {
                    stats.relabeled += 1;
                }
                if cur_v != 0 {
                    *stats.label_deltas.entry(cur_v).or_insert(0) -= 1;
                }
                if chosen != 0 {
                    *stats.label_deltas.entry(chosen).or_insert(0) += 1;
                }
                let bb = VoxelBox { min: p, max: p };
                stats.changed_bbox = Some(match stats.changed_bbox {
                    None => bb,
                    Some(prev) => prev.union(bb),
                });
            }
        }

        if chunk_changed > 0 {
            let (data, summary) = ChunkData::from_u16_array(&buf, [vx, vy, vz]);
            out_chunks[cd.chunk_idx] = match (data, summary) {
                (ChunkData::Uniform(v), _) => ManifestChunk::Uniform(v),
                (dense, Some(summary)) => {
                    let hash = write_object(&objects_dir, &dense)?;
                    ManifestChunk::Object { hash, summary }
                }
                _ => unreachable!(),
            };
            stats.changed_chunks += 1;
        }
    }
    stats.label_deltas.retain(|_, v| *v != 0);

    let conflict_bbox = (conflict_voxels > 0).then_some(VoxelBox {
        min: cf_min,
        max: cf_max,
    });

    if conflict_voxels > 0 && strategy == MergeStrategy::Fail {
        return Ok(PatchApplyResult {
            applied: false,
            dry_run,
            branch: branch.to_string(),
            new_rev: None,
            changed_chunks: stats.changed_chunks,
            changed_voxels: stats.changed_voxels,
            conflict_voxels,
            conflict_bbox,
            conflict_coords,
        });
    }

    let next_man = RevisionManifest::new(cur.geometry.clone(), out_chunks);
    let new_rev = if dry_run || stats.changed_chunks == 0 {
        None
    } else {
        let meta = ws.commit_manifest(
            branch,
            head_rev,
            &[],
            &next_man,
            &stats,
            "patch-apply",
            json!({"patch": patch_path.to_string_lossy(), "source_branch": patch.branch}),
            format!(
                "apply patch from {} ({} changed voxels)",
                patch_path.display(),
                stats.changed_voxels
            ),
            json!({"conflict_voxels": conflict_voxels}),
        )?;
        Some(meta.rev)
    };

    Ok(PatchApplyResult {
        applied: true,
        dry_run,
        branch: branch.to_string(),
        new_rev,
        changed_chunks: stats.changed_chunks,
        changed_voxels: stats.changed_voxels,
        conflict_voxels,
        conflict_bbox,
        conflict_coords,
    })
}
