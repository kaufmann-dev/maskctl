//! Exact O(changed-chunks) voxel-level 3-way merge for `/swarm` branches.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::store::chunk::{CHUNK_SIZE, CHUNK_VOXELS, ChunkData, write_object};
use crate::store::manifest::{ChangeStats, ManifestChunk, RevisionManifest};
use crate::store::workspace::Workspace;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MergeStrategy {
    Fail,
    Ours,
    Theirs,
    Union,
    LabelPriority,
}

#[derive(Clone, Debug, Serialize)]
pub struct MergeResult {
    pub merged: bool,
    pub dry_run: bool,
    pub target_branch: String,
    pub source_branch: String,
    pub base_rev: u64,
    pub target_rev: u64,
    pub source_rev: u64,
    pub new_rev: Option<u64>,
    pub fast_path_chunks: usize,
    pub voxel_merged_chunks: usize,
    pub changed_chunks: usize,
    pub changed_voxels: u64,
    pub conflict_voxels: u64,
    pub conflict_bbox: Option<VoxelBox>,
    pub conflict_coords: Vec<[u32; 3]>,
    pub strategy: MergeStrategy,
}

pub fn merge_branch(
    ws: &Workspace,
    source_branch: &str,
    target_branch: &str,
    strategy: MergeStrategy,
    dry_run: bool,
) -> Result<MergeResult> {
    if source_branch == target_branch {
        return Err(MaskctlError::usage(format!(
            "cannot merge branch {source_branch:?} into itself"
        )));
    }
    let src_ref = ws.branch_ref(source_branch)?;
    let tgt_ref = ws.branch_ref(target_branch)?;
    let base_rev = ws.lca(tgt_ref.head, src_ref.head)?;

    let base_man = ws.manifest(base_rev)?;
    let tgt_man = ws.manifest(tgt_ref.head)?;
    let src_man = ws.manifest(src_ref.head)?;

    if base_man.geometry.dimensions != tgt_man.geometry.dimensions
        || base_man.geometry.dimensions != src_man.geometry.dimensions
    {
        return Err(MaskctlError::rejected(
            "grid_mismatch",
            "cannot 3-way merge branches with different voxel grid dimensions (e.g. after resample)",
            json!({
                "base_dims": base_man.geometry.dimensions,
                "target_dims": tgt_man.geometry.dimensions,
                "source_dims": src_man.geometry.dimensions,
            }),
        ));
    }

    let (
        merged_manifest,
        stats,
        fast_chunks,
        voxel_chunks,
        conflict_voxels,
        conflict_bbox,
        conflict_coords,
    ) = merge_manifests(ws, &base_man, &tgt_man, &src_man, strategy)?;

    if conflict_voxels > 0 && strategy == MergeStrategy::Fail {
        return Ok(MergeResult {
            merged: false,
            dry_run,
            target_branch: target_branch.to_string(),
            source_branch: source_branch.to_string(),
            base_rev,
            target_rev: tgt_ref.head,
            source_rev: src_ref.head,
            new_rev: None,
            fast_path_chunks: fast_chunks,
            voxel_merged_chunks: voxel_chunks,
            changed_chunks: stats.changed_chunks,
            changed_voxels: stats.changed_voxels,
            conflict_voxels,
            conflict_bbox,
            conflict_coords,
            strategy,
        });
    }

    let new_rev = if dry_run || stats.changed_chunks == 0 {
        None
    } else {
        let meta = ws.commit_manifest(
            target_branch,
            tgt_ref.head,
            &[src_ref.head],
            &merged_manifest,
            &stats,
            "merge",
            json!({
                "source": source_branch,
                "target": target_branch,
                "base_rev": base_rev,
                "strategy": strategy,
            }),
            format!(
                "merge {source_branch} (rev {}) into {target_branch} ({} changed voxels)",
                src_ref.head, stats.changed_voxels
            ),
            json!({
                "source_rev": src_ref.head,
                "base_rev": base_rev,
                "conflict_voxels": conflict_voxels,
            }),
        )?;
        Some(meta.rev)
    };

    Ok(MergeResult {
        merged: true,
        dry_run,
        target_branch: target_branch.to_string(),
        source_branch: source_branch.to_string(),
        base_rev,
        target_rev: tgt_ref.head,
        source_rev: src_ref.head,
        new_rev,
        fast_path_chunks: fast_chunks,
        voxel_merged_chunks: voxel_chunks,
        changed_chunks: stats.changed_chunks,
        changed_voxels: stats.changed_voxels,
        conflict_voxels,
        conflict_bbox,
        conflict_coords,
        strategy,
    })
}

#[allow(clippy::type_complexity)]
pub fn merge_manifests(
    ws: &Workspace,
    base: &RevisionManifest,
    target: &RevisionManifest,
    source: &RevisionManifest,
    strategy: MergeStrategy,
) -> Result<(
    RevisionManifest,
    ChangeStats,
    usize,
    usize,
    u64,
    Option<VoxelBox>,
    Vec<[u32; 3]>,
)> {
    let objects_dir = ws.objects_dir();
    let n = target.chunks.len();

    struct PerChunk {
        chunk: ManifestChunk,
        fast_path: bool,
        voxel_merged: bool,
        changed: bool,
        changed_voxels: u64,
        added: u64,
        removed: u64,
        relabeled: u64,
        changed_bbox: Option<VoxelBox>,
        label_deltas: BTreeMap<u16, i64>,
        conflicts: u64,
        conflict_bbox: Option<VoxelBox>,
        conflict_sample: Vec<[u32; 3]>,
    }

    let results: Result<Vec<PerChunk>> = (0..n)
        .into_par_iter()
        .map(|cidx| {
            let bc = &base.chunks[cidx];
            let tc = &target.chunks[cidx];
            let sc = &source.chunks[cidx];

            // O(1) fast paths!
            if sc.eq_content(bc) || tc.eq_content(sc) {
                return Ok(PerChunk {
                    chunk: tc.clone(),
                    fast_path: true,
                    voxel_merged: false,
                    changed: false,
                    changed_voxels: 0,
                    added: 0,
                    removed: 0,
                    relabeled: 0,
                    changed_bbox: None,
                    label_deltas: BTreeMap::new(),
                    conflicts: 0,
                    conflict_bbox: None,
                    conflict_sample: Vec::new(),
                });
            }

            let [cx, cy, cz] = target.chunk_coords(cidx);
            let [vx, vy, vz] = target.valid_chunk_size(cx, cy, cz);
            let x0 = cx * CHUNK_SIZE as u32;
            let y0 = cy * CHUNK_SIZE as u32;
            let z0 = cz * CHUNK_SIZE as u32;

            if tc.eq_content(bc) {
                // Only source changed this chunk: take source chunk directly, compute stats from diff.
                let td = target.load_chunk(&objects_dir, cidx)?;
                let sd = source.load_chunk(&objects_dir, cidx)?;
                let mut changed_voxels = 0u64;
                let mut added = 0u64;
                let mut removed = 0u64;
                let mut relabeled = 0u64;
                let mut cmin = [u32::MAX; 3];
                let mut cmax = [0u32; 3];
                let mut deltas: BTreeMap<u16, i64> = BTreeMap::new();
                for lz in 0..vz {
                    for ly in 0..vy {
                        for lx in 0..vx {
                            let tv = td.get(lx, ly, lz);
                            let sv = sd.get(lx, ly, lz);
                            if tv != sv {
                                changed_voxels += 1;
                                if tv == 0 {
                                    added += 1;
                                } else if sv == 0 {
                                    removed += 1;
                                } else {
                                    relabeled += 1;
                                }
                                if tv != 0 {
                                    *deltas.entry(tv).or_insert(0) -= 1;
                                }
                                if sv != 0 {
                                    *deltas.entry(sv).or_insert(0) += 1;
                                }
                                let p = [x0 + lx as u32, y0 + ly as u32, z0 + lz as u32];
                                for a in 0..3 {
                                    cmin[a] = cmin[a].min(p[a]);
                                    cmax[a] = cmax[a].max(p[a]);
                                }
                            }
                        }
                    }
                }
                return Ok(PerChunk {
                    chunk: sc.clone(),
                    fast_path: true,
                    voxel_merged: false,
                    changed: true,
                    changed_voxels,
                    added,
                    removed,
                    relabeled,
                    changed_bbox: (changed_voxels > 0).then_some(VoxelBox {
                        min: cmin,
                        max: cmax,
                    }),
                    label_deltas: deltas,
                    conflicts: 0,
                    conflict_bbox: None,
                    conflict_sample: Vec::new(),
                });
            }

            // Both branches modified this chunk: exact per-voxel 3-way merge.
            let bd = base.load_chunk(&objects_dir, cidx)?;
            let td = target.load_chunk(&objects_dir, cidx)?;
            let sd = source.load_chunk(&objects_dir, cidx)?;
            let mut out_buf = [0u16; CHUNK_VOXELS];
            let mut changed_voxels = 0u64;
            let mut added = 0u64;
            let mut removed = 0u64;
            let mut relabeled = 0u64;
            let mut cmin = [u32::MAX; 3];
            let mut cmax = [0u32; 3];
            let mut deltas: BTreeMap<u16, i64> = BTreeMap::new();
            let mut conflicts = 0u64;
            let mut cf_min = [u32::MAX; 3];
            let mut cf_max = [0u32; 3];
            let mut cf_sample = Vec::new();

            for lz in 0..vz {
                for ly in 0..vy {
                    let row = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                    for lx in 0..vx {
                        let bv = bd.get(lx, ly, lz);
                        let tv = td.get(lx, ly, lz);
                        let sv = sd.get(lx, ly, lz);
                        let mv = if tv == bv {
                            sv
                        } else if sv == bv || tv == sv {
                            tv
                        } else {
                            // True voxel conflict!
                            conflicts += 1;
                            let p = [x0 + lx as u32, y0 + ly as u32, z0 + lz as u32];
                            for a in 0..3 {
                                cf_min[a] = cf_min[a].min(p[a]);
                                cf_max[a] = cf_max[a].max(p[a]);
                            }
                            if cf_sample.len() < 4096 {
                                cf_sample.push(p);
                            }
                            match strategy {
                                MergeStrategy::Fail | MergeStrategy::Ours => tv,
                                MergeStrategy::Theirs => sv,
                                MergeStrategy::Union => {
                                    if sv != 0 {
                                        sv
                                    } else {
                                        tv
                                    }
                                }
                                MergeStrategy::LabelPriority => tv.max(sv),
                            }
                        };
                        out_buf[row + lx] = mv;
                        if mv != tv {
                            changed_voxels += 1;
                            if tv == 0 {
                                added += 1;
                            } else if mv == 0 {
                                removed += 1;
                            } else {
                                relabeled += 1;
                            }
                            if tv != 0 {
                                *deltas.entry(tv).or_insert(0) -= 1;
                            }
                            if mv != 0 {
                                *deltas.entry(mv).or_insert(0) += 1;
                            }
                            let p = [x0 + lx as u32, y0 + ly as u32, z0 + lz as u32];
                            for a in 0..3 {
                                cmin[a] = cmin[a].min(p[a]);
                                cmax[a] = cmax[a].max(p[a]);
                            }
                        }
                    }
                }
            }

            let new_chunk = if changed_voxels == 0 {
                tc.clone()
            } else {
                let (data, summary) = ChunkData::from_u16_array(&out_buf, [vx, vy, vz]);
                match (data, summary) {
                    (ChunkData::Uniform(v), _) => ManifestChunk::Uniform(v),
                    (dense, Some(summary)) => {
                        let hash = write_object(&objects_dir, &dense)?;
                        ManifestChunk::Object { hash, summary }
                    }
                    _ => unreachable!(),
                }
            };

            Ok(PerChunk {
                chunk: new_chunk,
                fast_path: false,
                voxel_merged: true,
                changed: changed_voxels > 0,
                changed_voxels,
                added,
                removed,
                relabeled,
                changed_bbox: (changed_voxels > 0).then_some(VoxelBox {
                    min: cmin,
                    max: cmax,
                }),
                label_deltas: deltas,
                conflicts,
                conflict_bbox: (conflicts > 0).then_some(VoxelBox {
                    min: cf_min,
                    max: cf_max,
                }),
                conflict_sample: cf_sample,
            })
        })
        .collect();

    let mut out_chunks = Vec::with_capacity(n);
    let mut stats = ChangeStats::default();
    let mut fast_chunks = 0usize;
    let mut voxel_chunks = 0usize;
    let mut conflict_voxels = 0u64;
    let mut conflict_bbox: Option<VoxelBox> = None;
    let mut conflict_coords = Vec::new();

    for r in results? {
        out_chunks.push(r.chunk);
        if r.fast_path {
            fast_chunks += 1;
        }
        if r.voxel_merged {
            voxel_chunks += 1;
        }
        if r.changed {
            stats.changed_chunks += 1;
            stats.changed_voxels += r.changed_voxels;
            stats.added += r.added;
            stats.removed += r.removed;
            stats.relabeled += r.relabeled;
            if let Some(bb) = r.changed_bbox {
                stats.changed_bbox = Some(match stats.changed_bbox {
                    None => bb,
                    Some(prev) => prev.union(bb),
                });
            }
            for (lbl, d) in r.label_deltas {
                *stats.label_deltas.entry(lbl).or_insert(0) += d;
            }
        }
        if r.conflicts > 0 {
            conflict_voxels += r.conflicts;
            if let Some(cbb) = r.conflict_bbox {
                conflict_bbox = Some(match conflict_bbox {
                    None => cbb,
                    Some(prev) => prev.union(cbb),
                });
            }
            if conflict_coords.len() < 100_000 {
                conflict_coords.extend(r.conflict_sample);
            }
        }
    }
    stats.label_deltas.retain(|_, v| *v != 0);
    let merged = RevisionManifest::new(target.geometry.clone(), out_chunks);
    Ok((
        merged,
        stats,
        fast_chunks,
        voxel_chunks,
        conflict_voxels,
        conflict_bbox,
        conflict_coords,
    ))
}
