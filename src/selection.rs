//! Named voxel selections stored compactly as LZ4-compressed X-run spans + replayable query ops.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{MaskctlError, Result};
use crate::geometry::{VoxelBox, now_iso};
use crate::images::sample_image;
use crate::math::edt::{edt_3d_sq, sdf_3d};
use crate::math::sdf::{estimate_thickness_3d, gaussian_blur_3d, gradient_normals_3d};
use crate::math::topology::connected_components_3d;
use crate::store::chunk::CHUNK_SIZE;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::{Workspace, check_ref_name, write_json_atomic};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SelectMode {
    Replace,
    Add,
    Subtract,
    Intersect,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum SelectOp {
    Box {
        min: [u32; 3],
        max: [u32; 3],
    },
    WorldBox {
        min: [f64; 3],
        max: [f64; 3],
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
    },
    WorldSphere {
        center: [f64; 3],
        radius_mm: f64,
    },
    Slab {
        axis: usize,
        lo: u32,
        hi: u32,
    },
    Halfspace {
        normal: [f64; 3],
        origin: [f64; 3],
    },
    Labels {
        labels: Vec<u16>,
    },
    Component {
        seed: [u32; 3],
        conn26: bool,
    },
    Contact {
        label_a: u16,
        label_b: u16,
        radius_vox: u32,
    },
    From {
        name: String,
    },
    All,
    Coords,
    Found,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectStep {
    pub mode: SelectMode,
    pub op: SelectOp,
    #[serde(default)]
    pub surface_depth: Option<u32>,
    #[serde(default)]
    pub thin_max_mm: Option<f64>,
    #[serde(default)]
    pub facing: Option<[f64; 4]>,
    #[serde(default)]
    pub dilate_vox: u32,
    #[serde(default)]
    pub erode_vox: u32,
    #[serde(default)]
    pub filter_labels: Vec<u16>,
    #[serde(default)]
    pub intensity: Option<IntensityFilter>,
}

/// Keep only voxels whose value in a reference image lies in `lo..=hi` ("no data" never matches).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntensityFilter {
    pub image: String,
    pub lo: f32,
    pub hi: f32,
}

/// A compact X-run `(x0, y, z, len)` representing voxels `[x0 .. x0+len)` at `(y, z)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelRun {
    pub x0: u32,
    pub y: u32,
    pub z: u32,
    pub len: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelectionMeta {
    pub name: String,
    pub shared: bool,
    pub branch: Option<String>,
    pub revision: u64,
    pub count: u64,
    pub bbox: Option<VoxelBox>,
    pub centroid: Option<[f64; 3]>,
    pub ops: Vec<SelectStep>,
    pub updated: String,
}

#[derive(Clone, Debug)]
pub struct Selection {
    pub meta: SelectionMeta,
    pub runs: Vec<VoxelRun>,
}

impl Selection {
    pub fn from_mask(
        name: String,
        shared: bool,
        branch: Option<String>,
        revision: u64,
        bbox: VoxelBox,
        mask: &[bool],
        ops: Vec<SelectStep>,
    ) -> Self {
        let [sx, sy, sz] = {
            let s = bbox.size();
            [s[0] as usize, s[1] as usize, s[2] as usize]
        };
        let mut runs = Vec::new();
        let mut count = 0u64;
        let mut sum = [0.0f64; 3];
        let mut lo = [u32::MAX; 3];
        let mut hi = [0u32; 3];

        for lz in 0..sz {
            let gz = bbox.min[2] + lz as u32;
            for ly in 0..sy {
                let gy = bbox.min[1] + ly as u32;
                let row = sx * (ly + sy * lz);
                let mut lx = 0usize;
                while lx < sx {
                    if !mask[row + lx] {
                        lx += 1;
                        continue;
                    }
                    let start = lx;
                    while lx < sx && mask[row + lx] {
                        lx += 1;
                    }
                    let len = (lx - start) as u32;
                    let gx0 = bbox.min[0] + start as u32;
                    let gx1 = gx0 + len - 1;
                    runs.push(VoxelRun {
                        x0: gx0,
                        y: gy,
                        z: gz,
                        len,
                    });
                    let lf = f64::from(len);
                    count += u64::from(len);
                    sum[0] += 0.5 * f64::from(gx0 + gx1) * lf;
                    sum[1] += f64::from(gy) * lf;
                    sum[2] += f64::from(gz) * lf;
                    lo[0] = lo[0].min(gx0);
                    lo[1] = lo[1].min(gy);
                    lo[2] = lo[2].min(gz);
                    hi[0] = hi[0].max(gx1);
                    hi[1] = hi[1].max(gy);
                    hi[2] = hi[2].max(gz);
                }
            }
        }

        let (tight_bbox, centroid) = if count > 0 {
            (
                Some(VoxelBox { min: lo, max: hi }),
                Some([
                    sum[0] / count as f64,
                    sum[1] / count as f64,
                    sum[2] / count as f64,
                ]),
            )
        } else {
            (None, None)
        };

        Self {
            meta: SelectionMeta {
                name,
                shared,
                branch,
                revision,
                count,
                bbox: tight_bbox,
                centroid,
                ops,
                updated: now_iso(),
            },
            runs,
        }
    }

    pub fn from_coords(
        name: String,
        shared: bool,
        branch: Option<String>,
        revision: u64,
        coords: &[[u32; 3]],
        ops: Vec<SelectStep>,
    ) -> Self {
        if coords.is_empty() {
            return Self {
                meta: SelectionMeta {
                    name,
                    shared,
                    branch,
                    revision,
                    count: 0,
                    bbox: None,
                    centroid: None,
                    ops,
                    updated: now_iso(),
                },
                runs: Vec::new(),
            };
        }
        let mut sorted = coords.to_vec();
        sorted.sort_unstable_by_key(|p| (p[2], p[1], p[0]));
        sorted.dedup();
        let mut runs = Vec::new();
        let mut lo = [u32::MAX; 3];
        let mut hi = [0u32; 3];
        let mut sum = [0.0f64; 3];
        let mut i = 0usize;
        while i < sorted.len() {
            let p = sorted[i];
            let mut len = 1u32;
            while i + (len as usize) < sorted.len() {
                let q = sorted[i + len as usize];
                if q[2] == p[2] && q[1] == p[1] && q[0] == p[0] + len {
                    len += 1;
                } else {
                    break;
                }
            }
            runs.push(VoxelRun {
                x0: p[0],
                y: p[1],
                z: p[2],
                len,
            });
            let x1 = p[0] + len - 1;
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            lo[2] = lo[2].min(p[2]);
            hi[0] = hi[0].max(x1);
            hi[1] = hi[1].max(p[1]);
            hi[2] = hi[2].max(p[2]);
            let lf = f64::from(len);
            sum[0] += 0.5 * f64::from(p[0] + x1) * lf;
            sum[1] += f64::from(p[1]) * lf;
            sum[2] += f64::from(p[2]) * lf;
            i += len as usize;
        }
        let count = sorted.len() as u64;
        Self {
            meta: SelectionMeta {
                name,
                shared,
                branch,
                revision,
                count,
                bbox: Some(VoxelBox { min: lo, max: hi }),
                centroid: Some([
                    sum[0] / count as f64,
                    sum[1] / count as f64,
                    sum[2] / count as f64,
                ]),
                ops,
                updated: now_iso(),
            },
            runs,
        }
    }

    /// Rasterize this selection's runs into a dense boolean mask over `target_box`.
    pub fn to_mask(&self, target_box: VoxelBox) -> Vec<bool> {
        let s = target_box.size();
        let sx = s[0] as usize;
        let sy = s[1] as usize;
        let sz = s[2] as usize;
        let mut mask = vec![false; sx * sy * sz];
        for r in &self.runs {
            if r.z < target_box.min[2]
                || r.z > target_box.max[2]
                || r.y < target_box.min[1]
                || r.y > target_box.max[1]
            {
                continue;
            }
            let x_lo = r.x0.max(target_box.min[0]);
            let x_hi = (r.x0 + r.len - 1).min(target_box.max[0]);
            if x_lo > x_hi {
                continue;
            }
            let ly = (r.y - target_box.min[1]) as usize;
            let lz = (r.z - target_box.min[2]) as usize;
            let base = sx * (ly + sy * lz);
            let a = (x_lo - target_box.min[0]) as usize;
            let b = (x_hi - target_box.min[0]) as usize;
            mask[base + a..=base + b].fill(true);
        }
        mask
    }

    pub fn sample_coords(&self, limit: usize) -> Vec<[u32; 3]> {
        let mut out = Vec::with_capacity(limit.min(self.meta.count as usize));
        'outer: for r in &self.runs {
            for dx in 0..r.len {
                out.push([r.x0 + dx, r.y, r.z]);
                if out.len() >= limit {
                    break 'outer;
                }
            }
        }
        out
    }
}

fn sel_paths(ws: &Workspace, branch: &str, name: &str, shared: bool) -> (PathBuf, PathBuf) {
    let dir = if shared || name.starts_with("region.") {
        ws.shared_selections_dir()
    } else {
        ws.branch_selections_dir(branch)
    };
    (
        dir.join(format!("{name}.json")),
        dir.join(format!("{name}.runs.lz4")),
    )
}

pub fn save_selection(ws: &Workspace, branch: &str, sel: &Selection) -> Result<()> {
    check_ref_name(&sel.meta.name, "selection")?;
    let is_shared = sel.meta.shared || sel.meta.name.starts_with("region.");
    let (meta_p, runs_p) = sel_paths(ws, branch, &sel.meta.name, is_shared);
    write_json_atomic(&meta_p, &sel.meta)?;

    let mut raw = Vec::with_capacity(sel.runs.len() * 16);
    for r in &sel.runs {
        raw.extend_from_slice(&r.x0.to_le_bytes());
        raw.extend_from_slice(&r.y.to_le_bytes());
        raw.extend_from_slice(&r.z.to_le_bytes());
        raw.extend_from_slice(&r.len.to_le_bytes());
    }
    let compressed = lz4_flex::compress_prepend_size(&raw);
    let parent = runs_p.parent().unwrap();
    let mut tmp = tempfile::Builder::new()
        .prefix(".tmp-sel-")
        .tempfile_in(parent)?;
    tmp.write_all(&compressed)?;
    tmp.flush()?;
    tmp.persist(&runs_p)
        .map_err(|e| MaskctlError::Io(e.error))?;
    Ok(())
}

pub fn load_selection(ws: &Workspace, branch: &str, name: &str) -> Result<Selection> {
    check_ref_name(name, "selection")?;
    let (bp, br) = sel_paths(ws, branch, name, false);
    let (sp, sr) = sel_paths(ws, branch, name, true);
    let (meta_p, runs_p) = if bp.is_file() {
        (bp, br)
    } else if sp.is_file() {
        (sp, sr)
    } else {
        return Err(MaskctlError::not_found(format!(
            "selection {name:?} does not exist on branch {branch:?} or in shared regions"
        )));
    };
    let meta: SelectionMeta = serde_json::from_str(&fs::read_to_string(meta_p)?)?;
    let runs = if runs_p.is_file() {
        let compressed = fs::read(runs_p)?;
        let raw = lz4_flex::decompress_size_prepended(&compressed)
            .map_err(|e| MaskctlError::invalid_format(format!("corrupt selection runs: {e}")))?;
        let mut out = Vec::with_capacity(raw.len() / 16);
        for c in raw.as_chunks::<16>().0 {
            out.push(VoxelRun {
                x0: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                y: u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                z: u32::from_le_bytes([c[8], c[9], c[10], c[11]]),
                len: u32::from_le_bytes([c[12], c[13], c[14], c[15]]),
            });
        }
        out
    } else {
        Vec::new()
    };
    Ok(Selection { meta, runs })
}

pub fn list_selections(ws: &Workspace, branch: &str) -> Result<Vec<SelectionMeta>> {
    let mut map: BTreeMap<String, SelectionMeta> = BTreeMap::new();
    for dir in [ws.shared_selections_dir(), ws.branch_selections_dir(branch)] {
        if !dir.is_dir() {
            continue;
        }
        for entry in fs::read_dir(dir)? {
            let p = entry?.path();
            if p.extension().and_then(|s| s.to_str()) == Some("json")
                && let Ok(text) = fs::read_to_string(&p)
                && let Ok(meta) = serde_json::from_str::<SelectionMeta>(&text)
            {
                map.insert(meta.name.clone(), meta);
            }
        }
    }
    Ok(map.into_values().collect())
}

/// Evaluate a single `SelectStep` and combine it with an existing selection (if `mode != Replace`).
pub fn evaluate_selection_step(
    ws: &Workspace,
    branch: &str,
    manifest: &RevisionManifest,
    current: Option<&Selection>,
    step: &SelectStep,
) -> Result<(VoxelBox, Vec<bool>)> {
    let dims = manifest.geometry.dimensions;
    let objects_dir = ws.objects_dir();

    // 1. Determine tight candidate bounding box + initial mask for `step.op`.
    let (step_box, mut step_mask) = match &step.op {
        SelectOp::Box { min, max } => {
            let bb = VoxelBox::new(*min, *max)?
                .clamped(dims)
                .ok_or_else(|| MaskctlError::usage("box is completely outside volume bounds"))?;
            let m = vec![true; bb.voxel_count() as usize];
            (bb, m)
        }
        SelectOp::WorldBox { min, max } => {
            let bb = manifest
                .geometry
                .world_bounds_to_voxel_box(*min, *max)
                .ok_or_else(|| {
                    MaskctlError::usage("world box is completely outside volume bounds")
                })?;
            let m = vec![true; bb.voxel_count() as usize];
            (bb, m)
        }
        SelectOp::Sphere { center, radius } => {
            if *radius <= 0.0 {
                return Err(MaskctlError::usage("sphere radius must be positive"));
            }
            let lo = [
                (center[0] - radius).floor().max(0.0) as u32,
                (center[1] - radius).floor().max(0.0) as u32,
                (center[2] - radius).floor().max(0.0) as u32,
            ];
            let hi = [
                (center[0] + radius).ceil().min((dims[0] - 1) as f64) as u32,
                (center[1] + radius).ceil().min((dims[1] - 1) as f64) as u32,
                (center[2] + radius).ceil().min((dims[2] - 1) as f64) as u32,
            ];
            let bb = VoxelBox::new(lo, hi)?;
            let s = bb.size();
            let (sx, sy, sz) = (s[0] as usize, s[1] as usize, s[2] as usize);
            let r2 = radius * radius;
            let mut m = vec![false; sx * sy * sz];
            for lz in 0..sz {
                let dz = (bb.min[2] as f64 + lz as f64) - center[2];
                for ly in 0..sy {
                    let dy = (bb.min[1] as f64 + ly as f64) - center[1];
                    for lx in 0..sx {
                        let dx = (bb.min[0] as f64 + lx as f64) - center[0];
                        if dx * dx + dy * dy + dz * dz <= r2 {
                            m[lx + sx * (ly + sy * lz)] = true;
                        }
                    }
                }
            }
            (bb, m)
        }
        SelectOp::WorldSphere { center, radius_mm } => {
            if *radius_mm <= 0.0 {
                return Err(MaskctlError::usage("world sphere radius must be positive"));
            }
            let wmin = [
                center[0] - radius_mm,
                center[1] - radius_mm,
                center[2] - radius_mm,
            ];
            let wmax = [
                center[0] + radius_mm,
                center[1] + radius_mm,
                center[2] + radius_mm,
            ];
            let bb = manifest
                .geometry
                .world_bounds_to_voxel_box(wmin, wmax)
                .ok_or_else(|| MaskctlError::usage("world sphere is outside volume bounds"))?;
            let s = bb.size();
            let (sx, sy, sz) = (s[0] as usize, s[1] as usize, s[2] as usize);
            let r2 = radius_mm * radius_mm;
            let mut m = vec![false; sx * sy * sz];
            for lz in 0..sz {
                for ly in 0..sy {
                    for lx in 0..sx {
                        let w = manifest.geometry.voxel_to_world([
                            (bb.min[0] + lx as u32) as f64,
                            (bb.min[1] + ly as u32) as f64,
                            (bb.min[2] + lz as u32) as f64,
                        ]);
                        let dx = w[0] - center[0];
                        let dy = w[1] - center[1];
                        let dz = w[2] - center[2];
                        if dx * dx + dy * dy + dz * dz <= r2 {
                            m[lx + sx * (ly + sy * lz)] = true;
                        }
                    }
                }
            }
            (bb, m)
        }
        SelectOp::Slab { axis, lo, hi } => {
            if *axis > 2 || lo > hi || *hi >= dims[*axis] {
                return Err(MaskctlError::usage(format!(
                    "invalid slab range {lo}..={hi} on axis {axis}"
                )));
            }
            let fg = manifest
                .foreground_bbox()
                .unwrap_or_else(|| VoxelBox::full(dims));
            let mut min = fg.min;
            let mut max = fg.max;
            min[*axis] = *lo;
            max[*axis] = *hi;
            let bb = VoxelBox::new(min, max)?;
            let m = vec![true; bb.voxel_count() as usize];
            (bb, m)
        }
        SelectOp::Halfspace { normal, origin } => {
            let fg = manifest
                .foreground_bbox()
                .unwrap_or_else(|| VoxelBox::full(dims));
            let s = fg.size();
            let (sx, sy, sz) = (s[0] as usize, s[1] as usize, s[2] as usize);
            let mut m = vec![false; sx * sy * sz];
            for lz in 0..sz {
                let dz = (fg.min[2] + lz as u32) as f64 - origin[2];
                for ly in 0..sy {
                    let dy = (fg.min[1] + ly as u32) as f64 - origin[1];
                    for lx in 0..sx {
                        let dx = (fg.min[0] + lx as u32) as f64 - origin[0];
                        if dx * normal[0] + dy * normal[1] + dz * normal[2] >= 0.0 {
                            m[lx + sx * (ly + sy * lz)] = true;
                        }
                    }
                }
            }
            (fg, m)
        }
        SelectOp::Labels { labels } => {
            let bb = label_bbox(manifest, labels).ok_or_else(|| {
                MaskctlError::not_found("none of the requested labels have voxels")
            })?;
            let roi = manifest.load_roi(&objects_dir, bb)?;
            let m: Vec<bool> = roi.data.iter().map(|v| labels.contains(v)).collect();
            (bb, m)
        }
        SelectOp::Component { seed, conn26 } => {
            let seed_roi = manifest.load_roi(&objects_dir, VoxelBox::new(*seed, *seed)?)?;
            let target_lbl = seed_roi.data[0];
            if target_lbl == 0 {
                return Err(MaskctlError::usage(format!(
                    "component seed {seed:?} is background (label 0)"
                )));
            }
            let bb = label_bbox(manifest, &[target_lbl]).unwrap_or_else(|| VoxelBox::full(dims));
            let roi = manifest.load_roi(&objects_dir, bb)?;
            let fg: Vec<bool> = roi.data.iter().map(|&v| v == target_lbl).collect();
            let sz = roi.size();
            let (cc, _) = connected_components_3d(&fg, sz, *conn26);
            let seed_i = roi.idx(
                (seed[0] - bb.min[0]) as usize,
                (seed[1] - bb.min[1]) as usize,
                (seed[2] - bb.min[2]) as usize,
            );
            let target_cc = cc[seed_i];
            let m: Vec<bool> = cc.into_iter().map(|c| c == target_cc && c != 0).collect();
            (bb, m)
        }
        SelectOp::Contact {
            label_a,
            label_b,
            radius_vox,
        } => {
            let ba = label_bbox(manifest, &[*label_a])
                .ok_or_else(|| MaskctlError::not_found(format!("label {label_a} is empty")))?;
            let bb_b = label_bbox(manifest, &[*label_b])
                .ok_or_else(|| MaskctlError::not_found(format!("label {label_b} is empty")))?;
            let pad = (*radius_vox).max(2) + 1;
            let inter = ba
                .padded(pad, dims)
                .intersect(bb_b.padded(pad, dims))
                .ok_or_else(|| {
                    MaskctlError::not_found(format!(
                        "labels {label_a} and {label_b} are not within {radius_vox} voxels"
                    ))
                })?;
            let roi = manifest.load_roi(&objects_dir, inter)?;
            let sz = roi.size();
            let ma: Vec<bool> = roi.data.iter().map(|&v| v == *label_a).collect();
            let mb: Vec<bool> = roi.data.iter().map(|&v| v == *label_b).collect();
            let da = edt_3d_sq(&ma, sz, [1.0, 1.0, 1.0]);
            let db = edt_3d_sq(&mb, sz, [1.0, 1.0, 1.0]);
            let r = (*radius_vox as f32).max(1.0);
            let r2 = r * r + 0.01;
            let m: Vec<bool> = (0..roi.data.len())
                .map(|i| (ma[i] && db[i] <= r2) || (mb[i] && da[i] <= r2))
                .collect();
            (inter, m)
        }
        SelectOp::From { name } => {
            let other = load_selection(ws, branch, name)?;
            let bb = other.meta.bbox.unwrap_or(VoxelBox {
                min: [0, 0, 0],
                max: [0, 0, 0],
            });
            let m = other.to_mask(bb);
            (bb, m)
        }
        SelectOp::All => {
            let bb = manifest
                .foreground_bbox()
                .unwrap_or_else(|| VoxelBox::full(dims));
            let roi = manifest.load_roi(&objects_dir, bb)?;
            let m: Vec<bool> = roi.data.iter().map(|&v| v != 0).collect();
            (bb, m)
        }
        SelectOp::Coords | SelectOp::Found => {
            return Err(MaskctlError::usage(
                "cannot rerun a coordinate or scan-generated selection; re-run `scan` instead",
            ));
        }
    };

    // 2. Apply label filter if specified (or needed by surface/thin/facing).
    let needs_vol = !step.filter_labels.is_empty()
        || step.surface_depth.is_some()
        || step.thin_max_mm.is_some()
        || step.facing.is_some();

    if needs_vol {
        let pad = 6u32;
        let pbox = step_box.padded(pad, dims);
        let roi = manifest.load_roi(&objects_dir, pbox)?;
        let psz = roi.size();
        let fg: Vec<bool> = if step.filter_labels.is_empty() {
            roi.data.iter().map(|&v| v != 0).collect()
        } else {
            roi.data
                .iter()
                .map(|v| step.filter_labels.contains(v))
                .collect()
        };

        let s = step_box.size();
        let (sx, sy, sz) = (s[0] as usize, s[1] as usize, s[2] as usize);
        let ox = (step_box.min[0] - pbox.min[0]) as usize;
        let oy = (step_box.min[1] - pbox.min[1]) as usize;
        let oz = (step_box.min[2] - pbox.min[2]) as usize;

        if !step.filter_labels.is_empty() {
            for lz in 0..sz {
                for ly in 0..sy {
                    for lx in 0..sx {
                        let gi = roi.idx(ox + lx, oy + ly, oz + lz);
                        if !fg[gi] {
                            step_mask[lx + sx * (ly + sy * lz)] = false;
                        }
                    }
                }
            }
        }

        if let Some(depth) = step.surface_depth {
            let bg: Vec<bool> = fg.iter().map(|&b| !b).collect();
            let d_sq = edt_3d_sq(&bg, psz, [1.0, 1.0, 1.0]);
            let max_d2 = (depth.max(1) as f32).powi(2) + 0.01;
            for lz in 0..sz {
                for ly in 0..sy {
                    for lx in 0..sx {
                        let gi = roi.idx(ox + lx, oy + ly, oz + lz);
                        if !fg[gi] || d_sq[gi] > max_d2 {
                            step_mask[lx + sx * (ly + sy * lz)] = false;
                        }
                    }
                }
            }
        }

        if step.thin_max_mm.is_some() || step.facing.is_some() {
            let sp = [
                manifest.geometry.spacing[0] as f32,
                manifest.geometry.spacing[1] as f32,
                manifest.geometry.spacing[2] as f32,
            ];
            let phi = sdf_3d(&fg, psz, sp);

            if let Some(max_mm) = step.thin_max_mm {
                let thick = estimate_thickness_3d(&fg, &phi, psz, sp, max_mm as f32 + 2.0);
                for lz in 0..sz {
                    for ly in 0..sy {
                        for lx in 0..sx {
                            let gi = roi.idx(ox + lx, oy + ly, oz + lz);
                            if !fg[gi] || thick[gi] > max_mm as f32 {
                                step_mask[lx + sx * (ly + sy * lz)] = false;
                            }
                        }
                    }
                }
            }

            if let Some([dx, dy, dz, deg]) = step.facing {
                let smooth_phi = gaussian_blur_3d(&phi, psz, [1.0, 1.0, 1.0]);
                let normals = gradient_normals_3d(&smooth_phi, psz, sp);
                let len = (dx * dx + dy * dy + dz * dz).sqrt();
                if len < 1e-9 || deg <= 0.0 || deg > 180.0 {
                    return Err(MaskctlError::usage(
                        "--facing needs nonzero direction and 0 < DEG <= 180",
                    ));
                }
                let dir = [(dx / len) as f32, (dy / len) as f32, (dz / len) as f32];
                let cos_min = deg.to_radians().cos() as f32;
                for lz in 0..sz {
                    for ly in 0..sy {
                        for lx in 0..sx {
                            let gi = roi.idx(ox + lx, oy + ly, oz + lz);
                            let n = normals[gi];
                            let dot = n[0] * dir[0] + n[1] * dir[1] + n[2] * dir[2];
                            if !fg[gi] || dot < cos_min {
                                step_mask[lx + sx * (ly + sy * lz)] = false;
                            }
                        }
                    }
                }
            }
        }
    }

    if let Some(f) = &step.intensity {
        // Slab by slab: a whole-volume float image may not fit in memory.
        let [sx, sy, _] = step_box.size().map(|d| d as usize);
        let mut z = step_box.min[2];
        while z <= step_box.max[2] {
            let z1 = (z + 31).min(step_box.max[2]);
            let slab = VoxelBox {
                min: [step_box.min[0], step_box.min[1], z],
                max: [step_box.max[0], step_box.max[1], z1],
            };
            let vals = sample_image(ws, &f.image, &manifest.geometry, slab)?;
            let off = sx * sy * (z - step_box.min[2]) as usize;
            for (m, v) in step_mask[off..].iter_mut().zip(vals) {
                *m = *m && v >= f.lo && v <= f.hi;
            }
            z = z1 + 1;
        }
    }

    // 3. Optional morphological dilate / erode on the step mask.
    let (step_box, step_mask) = if step.dilate_vox > 0 || step.erode_vox > 0 {
        let mut cur_box = step_box;
        let mut cur_mask = step_mask;
        if step.dilate_vox > 0 {
            let pbox = cur_box.padded(step.dilate_vox, dims);
            let ps = pbox.size();
            let (px, py, pz) = (ps[0] as usize, ps[1] as usize, ps[2] as usize);
            let mut padded = vec![false; px * py * pz];
            let s = cur_box.size();
            let (sx, sy, sz) = (s[0] as usize, s[1] as usize, s[2] as usize);
            let ox = (cur_box.min[0] - pbox.min[0]) as usize;
            let oy = (cur_box.min[1] - pbox.min[1]) as usize;
            let oz = (cur_box.min[2] - pbox.min[2]) as usize;
            for lz in 0..sz {
                for ly in 0..sy {
                    for lx in 0..sx {
                        padded[(ox + lx) + px * ((oy + ly) + py * (oz + lz))] =
                            cur_mask[lx + sx * (ly + sy * lz)];
                    }
                }
            }
            let d2 = edt_3d_sq(&padded, [px, py, pz], [1.0, 1.0, 1.0]);
            let r2 = (step.dilate_vox as f32).powi(2) + 0.01;
            cur_box = pbox;
            cur_mask = d2.into_iter().map(|v| v <= r2).collect();
        }
        if step.erode_vox > 0 {
            let s = cur_box.size();
            let dims_loc = [s[0] as usize, s[1] as usize, s[2] as usize];
            let inv: Vec<bool> = cur_mask.iter().map(|&b| !b).collect();
            let d2 = edt_3d_sq(&inv, dims_loc, [1.0, 1.0, 1.0]);
            let r2 = (step.erode_vox as f32).powi(2) + 0.01;
            cur_mask = d2.into_iter().map(|v| v > r2).collect();
        }
        (cur_box, cur_mask)
    } else {
        (step_box, step_mask)
    };

    // 4. Boolean combination with existing selection.
    if step.mode == SelectMode::Replace || current.is_none() {
        return Ok((step_box, step_mask));
    }
    let prev = current.unwrap();
    let Some(prev_box) = prev.meta.bbox else {
        return match step.mode {
            SelectMode::Add | SelectMode::Replace => Ok((step_box, step_mask)),
            SelectMode::Subtract | SelectMode::Intersect => {
                Ok((step_box, vec![false; step_mask.len()]))
            }
        };
    };

    let combined_box = prev_box.union(step_box);
    let mut a = prev.to_mask(combined_box);
    let cs = combined_box.size();
    let (cx, cy) = (cs[0] as usize, cs[1] as usize);
    let ss = step_box.size();
    let (sx, sy, sz) = (ss[0] as usize, ss[1] as usize, ss[2] as usize);
    let ox = (step_box.min[0] - combined_box.min[0]) as usize;
    let oy = (step_box.min[1] - combined_box.min[1]) as usize;
    let oz = (step_box.min[2] - combined_box.min[2]) as usize;

    let mut b = vec![false; a.len()];
    for lz in 0..sz {
        for ly in 0..sy {
            for lx in 0..sx {
                b[(ox + lx) + cx * ((oy + ly) + cy * (oz + lz))] =
                    step_mask[lx + sx * (ly + sy * lz)];
            }
        }
    }

    for i in 0..a.len() {
        a[i] = match step.mode {
            SelectMode::Replace => b[i],
            SelectMode::Add => a[i] || b[i],
            SelectMode::Subtract => a[i] && !b[i],
            SelectMode::Intersect => a[i] && b[i],
        };
    }
    Ok((combined_box, a))
}

/// Fast bounding box of chunks containing any label in `labels` (tightened to manifest summaries).
pub fn label_bbox(manifest: &RevisionManifest, labels: &[u16]) -> Option<VoxelBox> {
    let mut out: Option<VoxelBox> = None;
    for (cidx, c) in manifest.chunks.iter().enumerate() {
        if !labels.iter().any(|&l| c.has_label(l)) {
            continue;
        }
        let [cx, cy, cz] = manifest.chunk_coords(cidx);
        let [vx, vy, vz] = manifest.valid_chunk_size(cx, cy, cz);
        let x0 = cx * CHUNK_SIZE as u32;
        let y0 = cy * CHUNK_SIZE as u32;
        let z0 = cz * CHUNK_SIZE as u32;
        let bb = VoxelBox {
            min: [x0, y0, z0],
            max: [x0 + vx as u32 - 1, y0 + vy as u32 - 1, z0 + vz as u32 - 1],
        };
        out = Some(match out {
            None => bb,
            Some(prev) => prev.union(bb),
        });
    }
    out
}
