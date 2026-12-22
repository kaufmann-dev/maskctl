//! Commit labels from a file: the counterpart of `export`. Everything in the file is written as one
//! revision, or nothing is.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use glam::DVec3;
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::codecs::npy::{NpyArray3, read_npy};
use crate::codecs::{VoxelBuffer, load_volume};
use crate::error::{MaskctlError, Result};
use crate::geometry::{VolumeGeometry, VoxelBox};
use crate::ops::harness::{EditOptions, finalize_edit, refuse_topology_change, settle_edit};
use crate::store::chunk::CHUNK_SIZE;
use crate::store::manifest::RoiVolume;
use crate::store::workspace::Workspace;

/// Label values addressed by voxel index of the workspace grid.
struct Source {
    values: VoxelBuffer,
    origin: [u32; 3],
    stride: [usize; 3],
}

impl Source {
    fn at(&self, v: [u32; 3]) -> u16 {
        let i = (0..3)
            .map(|a| (v[a] - self.origin[a]) as usize * self.stride[a])
            .sum();
        self.values.get_linear(i)
    }
}

fn read_source(path: &Path, grid: &VolumeGeometry, area: VoxelBox) -> Result<Source> {
    let is_npy = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("npy"));
    if is_npy {
        if !path.is_file() {
            return Err(MaskctlError::not_found(format!(
                "input array not found: {}",
                path.display()
            )));
        }
        let arr = read_npy(path)?;
        let (shape, want) = (arr.shape(), area.size().map(|n| n as usize));
        if shape != want {
            return Err(MaskctlError::rejected(
                "shape_mismatch",
                format!(
                    "the array is {shape:?}, but {:?}..={:?} is {want:?}; pass the --box it was exported with",
                    area.min, area.max
                ),
                json!({ "shape": shape, "expected": want }),
            ));
        }
        let values = match arr {
            NpyArray3::U8 { data, .. } => VoxelBuffer::U8(data),
            NpyArray3::U16 { data, .. } => VoxelBuffer::U16(data),
            NpyArray3::F32 { .. } => {
                return Err(MaskctlError::invalid_format(
                    "label arrays must hold integers, not floats",
                ));
            }
        };
        return Ok(Source {
            values,
            origin: area.min,
            stride: [shape[1] * shape[2], shape[2], 1],
        });
    }
    let vol = load_volume(path)?;
    let dims = grid.dimensions;
    if vol.geometry.dimensions != dims {
        return Err(MaskctlError::rejected(
            "shape_mismatch",
            format!(
                "the file has {:?} voxels, the workspace {dims:?}",
                vol.geometry.dimensions
            ),
            json!({ "shape": vol.geometry.dimensions, "expected": dims }),
        ));
    }
    // Affines are often stored as f32, so compare where they put the corners, not their bits.
    let unit = grid.spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let off = (0..8)
        .map(|c| {
            let v = std::array::from_fn(|a| f64::from((c >> a & 1) * (dims[a] - 1)));
            let [a, b] = [grid, &vol.geometry].map(|g| DVec3::from_array(g.voxel_to_world(v)));
            (a - b).length()
        })
        .fold(0.0, f64::max);
    if off > 0.01 * unit || vol.geometry.units != grid.units {
        return Err(MaskctlError::rejected(
            "affine_mismatch",
            format!(
                "the file's affine places voxels up to {off:.3} {} away from the workspace grid",
                grid.units
            ),
            json!({ "max_offset": off }),
        ));
    }
    Ok(Source {
        values: vol.voxels,
        origin: [0; 3],
        stride: [1, dims[0] as usize, dims[0] as usize * dims[1] as usize],
    })
}

/// Replace the labels in `bbox` (default: the whole volume) with those in `path`. With `only`, the
/// file may not change any other label.
pub fn import_labels(
    ws: &Workspace,
    branch: &str,
    path: &Path,
    bbox: Option<VoxelBox>,
    only: Option<&[u16]>,
    opts: &EditOptions,
) -> Result<Value> {
    let started = Instant::now();
    let head = ws.resolve_rev(branch, None)?;
    let man = ws.manifest(head)?;
    let dims = man.geometry.dimensions;
    let full = VoxelBox::full(dims);
    let area = bbox.unwrap_or(full);
    if area.intersect(full) != Some(area) {
        return Err(MaskctlError::usage(format!(
            "--box reaches outside the volume {dims:?}"
        )));
    }
    let source = read_source(path, &man.geometry, area)?;

    // Changed voxels per `(old, new)` label pair, with one example each.
    type Pairs = BTreeMap<(u16, u16), (u64, [u32; 3])>;
    let objects = ws.objects_dir();
    let per_chunk: Vec<(Pairs, Option<VoxelBox>)> = (0..man.chunks.len())
        .into_par_iter()
        .map(|idx| {
            let mut pairs = Pairs::new();
            let mut changed: Option<VoxelBox> = None;
            let min = man.chunk_coords(idx).map(|c| c * CHUNK_SIZE as u32);
            let max = min.map(|m| m + CHUNK_SIZE as u32 - 1);
            let Some(part) = (VoxelBox { min, max }).intersect(area) else {
                return Ok((pairs, changed));
            };
            let old = man.load_chunk(&objects, idx)?;
            for z in part.min[2]..=part.max[2] {
                for y in part.min[1]..=part.max[1] {
                    for x in part.min[0]..=part.max[0] {
                        let v = [x, y, z];
                        let [lx, ly, lz] = std::array::from_fn(|a| (v[a] - min[a]) as usize);
                        let pair = (old.get(lx, ly, lz), source.at(v));
                        if pair.0 != pair.1 {
                            pairs.entry(pair).or_insert((0, v)).0 += 1;
                            let one = VoxelBox { min: v, max: v };
                            changed = Some(changed.map_or(one, |c| c.union(one)));
                        }
                    }
                }
            }
            Ok((pairs, changed))
        })
        .collect::<Result<_>>()?;
    let mut pairs = Pairs::new();
    let mut changed: Option<VoxelBox> = None;
    for (more, part) in per_chunk {
        for (pair, (n, example)) in more {
            pairs.entry(pair).or_insert((0, example)).0 += n;
        }
        changed = match (changed, part) {
            (Some(a), Some(b)) => Some(a.union(b)),
            (a, b) => a.or(b),
        };
    }

    let known = ws.config()?.labels;
    let unknown: BTreeSet<u16> = pairs
        .keys()
        .map(|p| p.1)
        .filter(|l| *l != 0 && !known.contains_key(l))
        .collect();
    if !unknown.is_empty() {
        return Err(MaskctlError::rejected(
            "unknown_labels",
            format!(
                "the file uses labels that do not exist here: {unknown:?}; add them first with `maskctl labels create NAME --id ID`"
            ),
            json!({ "unknown_labels": unknown }),
        ));
    }
    if let Some(only) = only {
        let outside: Vec<Value> = pairs
            .iter()
            .filter(|((a, b), _)| [a, b].iter().any(|l| **l != 0 && !only.contains(l)))
            .map(|((a, b), (n, example))| {
                json!({ "from": ws.label_name(*a), "to": ws.label_name(*b), "voxels": n, "example": example })
            })
            .collect();
        if !outside.is_empty() {
            return Err(MaskctlError::rejected(
                "other_labels_changed",
                "the file also changes labels not named in --labels; nothing modified",
                json!({ "changes": outside }),
            ));
        }
    }
    let Some(changed) = changed else {
        return Err(MaskctlError::rejected(
            "no_change",
            "the file matches the current labels; nothing committed",
            json!({}),
        ));
    };

    let old_roi = man.load_roi(&objects, changed)?;
    let mut new_roi = RoiVolume::empty(changed);
    let [nx, ny, _] = new_roi.size();
    new_roi
        .data
        .par_chunks_mut(nx * ny)
        .enumerate()
        .for_each(|(z, plane)| {
            for (i, out) in plane.iter_mut().enumerate() {
                let p = [i % nx, i / nx, z];
                *out = source.at(std::array::from_fn(|a| changed.min[a] + p[a] as u32));
            }
        });
    drop(source);
    if opts.keep_topology {
        refuse_topology_change(ws, &man, &old_roi, &new_roi, "voxels in the file")?;
    }
    let (_, next, stats) = settle_edit(ws, &man, &old_roi, new_roi, 0, opts)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    finalize_edit(
        ws,
        branch,
        head,
        &man,
        &next,
        &stats,
        Some(area),
        "import",
        json!({ "file": name, "box": bbox, "labels": only }),
        format!("import {name} ({} changed voxels)", stats.changed_voxels),
        json!({}),
        opts,
        started,
    )
}
