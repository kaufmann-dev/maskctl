//! Reference images: grey-value volumes kept next to the labelmap and sampled onto its grid.
//!
//! An image is stored on its own grid and resampled (trilinear) on demand through both affines, so
//! it stays aligned after `resample`. Voxels the image does not cover are `NaN` ("no data"), never
//! a low value, so "outside the scan" cannot be mistaken for "dark".

use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::codecs::{load_intensities, npy::read_npy_intensities};
use crate::error::{MaskctlError, Result};
use crate::geometry::{VolumeGeometry, VoxelBox, now_iso};
use crate::store::workspace::{Workspace, check_ref_name, write_json_atomic};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum PixelType {
    I16,
    F32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageMeta {
    pub name: String,
    pub source: String,
    pub added: String,
    pub geometry: VolumeGeometry,
    pixel_type: PixelType,
    /// Padding value given on import, and how many voxels it marked as "not measured".
    pub no_data: Option<f32>,
    pub no_data_voxels: u64,
    /// Value that stands for "not measured" in the stored copy; `None` when that is `NaN`.
    marker: Option<i16>,
    pub min: f32,
    pub max: f32,
}

fn paths(ws: &Workspace, name: &str) -> (PathBuf, PathBuf) {
    let dir = ws.images_dir();
    (
        dir.join(format!("{name}.json")),
        dir.join(format!("{name}.raw")),
    )
}

pub fn load_image_meta(ws: &Workspace, name: &str) -> Result<ImageMeta> {
    check_ref_name(name, "image")?;
    let (meta, _) = paths(ws, name);
    if !meta.is_file() {
        return Err(MaskctlError::not_found(format!(
            "image {name:?} does not exist (add it with `maskctl image add {name} FILE`)"
        )));
    }
    Ok(serde_json::from_str(&fs::read_to_string(meta)?)?)
}

fn summary(meta: &ImageMeta, grid: &VolumeGeometry) -> Value {
    let (lo, hi) = meta.geometry.world_bounds();
    json!({
        "name": meta.name,
        "source": meta.source,
        "dimensions": meta.geometry.dimensions,
        "spacing_mm": meta.geometry.spacing,
        "no_data": meta.no_data,
        "no_data_voxels": meta.no_data_voxels,
        "min": meta.min,
        "max": meta.max,
        "covered_box": grid.world_bounds_to_voxel_box(lo, hi),
    })
}

/// Replace padding with `NaN`: voxels holding `value` that reach the image border through others
/// like them. The same value deeper inside is a measurement.
fn drop_padding(values: &mut [f32], dims: [usize; 3], value: f32) -> u64 {
    let stride = [1, dims[0], dims[0] * dims[1]];
    let mut stack = Vec::new();
    let mut dropped = 0;
    let mut drop_at = |i: usize, values: &mut [f32], stack: &mut Vec<usize>| {
        if values[i] == value {
            values[i] = f32::NAN;
            dropped += 1;
            stack.push(i);
        }
    };
    let axes = |i: usize| [i % dims[0], i / dims[0] % dims[1], i / stride[2]];
    for i in 0..values.len() {
        let p = axes(i);
        if (0..3).any(|a| p[a] == 0 || p[a] + 1 == dims[a]) {
            drop_at(i, values, &mut stack);
        }
    }
    while let Some(i) = stack.pop() {
        let p = axes(i);
        for a in 0..3 {
            if p[a] > 0 {
                drop_at(i - stride[a], values, &mut stack);
            }
            if p[a] + 1 < dims[a] {
                drop_at(i + stride[a], values, &mut stack);
            }
        }
    }
    dropped
}

pub fn add_image(
    ws: &Workspace,
    grid: &VolumeGeometry,
    name: &str,
    file: &Path,
    no_data: Option<f32>,
) -> Result<Value> {
    check_ref_name(name, "image")?;
    let is_npy = file
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("npy"));
    let (geometry, mut values) = if is_npy {
        let (shape, values) = read_npy_intensities(file)?;
        let want = grid.dimensions.map(|d| d as usize);
        if shape != want {
            return Err(MaskctlError::usage(format!(
                "a .npy image has no affine, so its shape {shape:?} must equal the workspace grid {want:?}"
            )));
        }
        (grid.clone(), values)
    } else {
        load_intensities(file)?
    };
    if geometry.units != grid.units {
        return Err(MaskctlError::usage(format!(
            "image units {:?} differ from workspace units {:?}",
            geometry.units, grid.units
        )));
    }
    let no_data_voxels = no_data.map_or(0, |v| {
        drop_padding(&mut values, geometry.dimensions.map(|d| d as usize), v)
    });
    let (min, max) = values
        .par_iter()
        .filter(|v| v.is_finite())
        .fold(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |(lo, hi), &v| (lo.min(v), hi.max(v)),
        )
        .reduce(
            || (f32::INFINITY, f32::NEG_INFINITY),
            |a, b| (a.0.min(b.0), a.1.max(b.1)),
        );
    if min > max {
        return Err(MaskctlError::usage("image has no measured voxels"));
    }
    let fits_i16 = |v: f32| v.fract() == 0.0 && (-32768.0..=32767.0).contains(&v);
    let whole = values.par_iter().all(|&v| v.is_nan() || fits_i16(v));
    // Whole numbers take half the space if one of them is free to stand for "not measured".
    let marker = [i16::MIN, i16::MAX]
        .into_iter()
        .find(|&m| f32::from(m) < min || f32::from(m) > max);
    let (pixel_type, marker) = match marker {
        Some(m) if whole => (PixelType::I16, Some(m)),
        _ => (PixelType::F32, None),
    };
    let meta = ImageMeta {
        name: name.to_string(),
        source: fs::canonicalize(file)
            .unwrap_or_else(|_| file.to_path_buf())
            .to_string_lossy()
            .into(),
        added: now_iso(),
        geometry,
        pixel_type,
        no_data,
        no_data_voxels,
        marker,
        min,
        max,
    };
    let out = summary(&meta, grid);
    if out["covered_box"].is_null() {
        return Err(MaskctlError::usage(
            "image does not overlap the workspace grid; check its affine",
        ));
    }

    // The source may be private, and a workspace is often under version control.
    fs::write(ws.images_dir().join(".gitignore"), "*\n")?;
    let (meta_path, raw_path) = paths(ws, name);
    let mut tmp = tempfile::Builder::new()
        .prefix(".tmp-image-")
        .tempfile_in(ws.images_dir())?;
    {
        let mut w = BufWriter::with_capacity(1 << 20, tmp.as_file_mut());
        for &v in &values {
            match pixel_type {
                PixelType::I16 => {
                    let v = if v.is_nan() {
                        marker.unwrap_or(0)
                    } else {
                        v as i16
                    };
                    w.write_all(&v.to_le_bytes())?;
                }
                PixelType::F32 => w.write_all(&v.to_le_bytes())?,
            }
        }
        w.flush()?;
    }
    ws.with_lock(|| {
        tmp.persist(&raw_path)
            .map_err(|e| MaskctlError::Io(e.error))?;
        write_json_atomic(&meta_path, &meta)
    })?;
    Ok(out)
}

pub fn list_images(ws: &Workspace, grid: &VolumeGeometry) -> Result<Value> {
    let mut names = Vec::new();
    for entry in fs::read_dir(ws.images_dir())? {
        let p = entry?.path();
        if p.extension().is_some_and(|e| e == "json")
            && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
        {
            names.push(stem.to_string());
        }
    }
    names.sort();
    let images = names
        .iter()
        .map(|n| Ok(summary(&load_image_meta(ws, n)?, grid)))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({ "images": images }))
}

pub fn remove_image(ws: &Workspace, name: &str) -> Result<Value> {
    load_image_meta(ws, name)?;
    let (meta, raw) = paths(ws, name);
    ws.with_lock(|| {
        fs::remove_file(meta)?;
        fs::remove_file(raw)?;
        Ok(json!({ "removed": name }))
    })
}

/// Consecutive source z-planes `[z0, z0 + planes)` held in memory.
struct Planes {
    z0: usize,
    values: Vec<f32>,
}

fn read_planes(ws: &Workspace, meta: &ImageMeta, z0: usize, z1: usize) -> Result<Planes> {
    let [nx, ny, _] = meta.geometry.dimensions.map(|d| d as usize);
    let size = match meta.pixel_type {
        PixelType::I16 => 2,
        PixelType::F32 => 4,
    };
    let mut f = File::open(paths(ws, &meta.name).1)?;
    f.seek(SeekFrom::Start((nx * ny * z0 * size) as u64))?;
    let mut raw = vec![0u8; nx * ny * (z1 - z0 + 1) * size];
    f.read_exact(&mut raw)?;
    let values = match meta.pixel_type {
        PixelType::I16 => raw
            .as_chunks::<2>()
            .0
            .par_iter()
            .map(|&b| match i16::from_le_bytes(b) {
                v if Some(v) == meta.marker => f32::NAN,
                v => f32::from(v),
            })
            .collect(),
        PixelType::F32 => raw
            .as_chunks::<4>()
            .0
            .par_iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
    };
    Ok(Planes { z0, values })
}

/// Sample image `name` at every voxel of `bbox` on `grid` (x fastest). `NaN` marks "no data".
pub fn sample_image(
    ws: &Workspace,
    name: &str,
    grid: &VolumeGeometry,
    bbox: VoxelBox,
) -> Result<Vec<f32>> {
    let meta = load_image_meta(ws, name)?;
    let src = &meta.geometry;
    let dims = src.dimensions.map(|d| d as usize);
    let [sx, sy, sz] = bbox.size().map(|d| d as usize);

    // Voxel-to-voxel map is affine: evaluate it once per axis step.
    let at = |i: f64, j: f64, k: f64| {
        src.world_to_voxel(grid.voxel_to_world([
            f64::from(bbox.min[0]) + i,
            f64::from(bbox.min[1]) + j,
            f64::from(bbox.min[2]) + k,
        ]))
    };
    let o = at(0.0, 0.0, 0.0);
    let step = [at(1.0, 0.0, 0.0), at(0.0, 1.0, 0.0), at(0.0, 0.0, 1.0)]
        .map(|p| [p[0] - o[0], p[1] - o[1], p[2] - o[2]]);

    let (mut lo, mut hi) = (o[2], o[2]);
    for (s, n) in step.iter().zip([sx, sy, sz]) {
        let d = s[2] * (n - 1) as f64;
        lo += d.min(0.0);
        hi += d.max(0.0);
    }
    let top = (dims[2] - 1) as f64;
    let mut out = vec![f32::NAN; sx * sy * sz];
    if hi < -0.5 || lo > top + 0.5 {
        return Ok(out);
    }
    let z0 = (lo - 1e-3).floor().clamp(0.0, top) as usize;
    let z1 = (hi + 1e-3).ceil().clamp(0.0, top) as usize;
    let planes = read_planes(ws, &meta, z0, z1)?;

    out.par_chunks_mut(sx * sy).enumerate().for_each(|(k, pl)| {
        for j in 0..sy {
            for i in 0..sx {
                let p: [f64; 3] = std::array::from_fn(|a| {
                    o[a] + i as f64 * step[0][a] + j as f64 * step[1][a] + k as f64 * step[2][a]
                });
                pl[i + sx * j] = trilinear(&planes, dims, p);
            }
        }
    });
    Ok(out)
}

/// Interpolate at source index `p`; `NaN` beyond the outer voxel faces or next to missing values.
fn trilinear(planes: &Planes, dims: [usize; 3], p: [f64; 3]) -> f32 {
    let mut base = [0usize; 3];
    let mut frac = [0f32; 3];
    for a in 0..3 {
        let last = (dims[a] - 1) as f64;
        if p[a] < -0.5 - 1e-4 || p[a] > last + 0.5 + 1e-4 {
            return f32::NAN;
        }
        // Affines are often stored as f32: treat near-integer positions as exact.
        let near = p[a].round();
        let q = if (p[a] - near).abs() < 1e-3 {
            near
        } else {
            p[a]
        }
        .clamp(0.0, last);
        base[a] = q.floor() as usize;
        frac[a] = (q - q.floor()) as f32;
    }
    let mut sum = 0.0f32;
    for corner in 0..8usize {
        let mut w = 1.0f32;
        let mut idx = base;
        for a in 0..3 {
            if corner >> a & 1 == 1 {
                w *= frac[a];
                idx[a] += 1;
            } else {
                w *= 1.0 - frac[a];
            }
        }
        if w > 0.0 {
            sum += w * planes.values[idx[0] + dims[0] * (idx[1] + dims[1] * (idx[2] - planes.z0))];
        }
    }
    sum
}
