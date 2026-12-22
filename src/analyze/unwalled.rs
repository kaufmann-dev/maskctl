//! Places where two materials of a reference image touch with no label between them: a missing
//! partition, a shell with a hole, a wall that was never labelled.

use std::cmp::Reverse;

use rayon::prelude::*;
use serde_json::json;

use super::openings::open_voxels;
use super::path::Grid;
use super::{ScanItem, ScanResult, coords_stats, save_scan_selection};
use crate::error::{MaskctlError, Result};
use crate::geometry::{VolumeGeometry, VoxelBox};
use crate::images::sample_image;
use crate::math::edt::edt_3d_sq;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

/// Blur puts up to this many steps of in-between values where two materials meet.
const REACH: i32 = 3;
/// Planes classified at a time, so that the image values never fill the memory.
const SLAB: u32 = 64;

const OPEN: u8 = 1;
const A: u8 = 2;
const B: u8 = 4;
const NO_DATA: u8 = 8;

/// The two materials: unlabelled voxels with an image value in one of these inclusive ranges.
#[derive(Clone, Copy, Debug)]
pub struct Materials<'a> {
    pub image: &'a str,
    pub a: [f32; 2],
    pub b: [f32; 2],
    /// Thinner parts of either material are ignored (default 3 voxels).
    pub min_thickness_mm: Option<f64>,
}

impl Materials<'_> {
    fn check(&self) -> Result<()> {
        for (name, [lo, hi]) in [("--range-a", self.a), ("--range-b", self.b)] {
            if lo.is_nan() || hi.is_nan() || lo > hi {
                return Err(MaskctlError::usage(format!(
                    "{name} needs LO <= HI, got {lo} {hi}"
                )));
            }
        }
        if self.a[0] <= self.b[1] && self.b[0] <= self.a[1] {
            return Err(MaskctlError::usage(
                "--range-a and --range-b overlap; a voxel can only be one material".to_string(),
            ));
        }
        Ok(())
    }
}

/// A step from a voxel of A to one of B, with every voxel the straight line touches.
struct Line {
    to: [i32; 3],
    through: Vec<[i32; 3]>,
}

/// All steps within `REACH` finest voxels, shortest first. Direct neighbors always count.
fn lines(spacing: [f64; 3]) -> Vec<Line> {
    let unit = spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let length = |o: [i32; 3]| -> f64 {
        (0..3)
            .map(|a| (f64::from(o[a]) * spacing[a] / unit).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let around = || {
        let r = -REACH..=REACH;
        r.clone().flat_map(move |z| {
            let r = -REACH..=REACH;
            r.clone()
                .flat_map(move |y| (-REACH..=REACH).map(move |x| [x, y, z]))
        })
    };
    let mut out: Vec<Line> = around()
        .filter(|&o| o != [0; 3])
        .filter(|&o| {
            length(o) <= f64::from(REACH) + 1e-3 || o.iter().map(|c| c.abs()).sum::<i32>() == 1
        })
        .map(|to| Line {
            to,
            through: around()
                .filter(|&v| v != [0; 3] && v != to && touches(to, v))
                .collect(),
        })
        .collect();
    out.sort_by(|p, q| length(p.to).total_cmp(&length(q.to)));
    out
}

/// Whether the line from the center of voxel 0 to that of voxel `to` touches voxel `v`.
fn touches(to: [i32; 3], v: [i32; 3]) -> bool {
    let (mut enter, mut leave) = (0.0f64, 1.0f64);
    for a in 0..3 {
        let (d, c) = (f64::from(to[a]), f64::from(v[a]));
        if d == 0.0 {
            if c != 0.0 {
                return false;
            }
            continue;
        }
        let (p, q) = ((c - 0.5) / d, (c + 0.5) / d);
        enter = enter.max(p.min(q));
        leave = leave.min(p.max(q));
    }
    enter <= leave + 1e-9
}

/// What every voxel of `grid` is: open, material A or B, or without an image value.
fn classify(
    ws: &Workspace,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    materials: &Materials,
    grid: &Grid,
) -> Result<Vec<u8>> {
    let open = open_voxels(ws, manifest, labels, grid)?;
    let mut class: Vec<u8> = open.par_iter().map(|&o| if o { OPEN } else { 0 }).collect();
    drop(open);
    let plane = grid.size[0] * grid.size[1];
    let bbox = grid.bbox;
    let within = |v: f32, r: [f32; 2]| r[0] <= v && v <= r[1];
    let mut z = bbox.min[2];
    while z <= bbox.max[2] {
        let mut slab = bbox;
        slab.min[2] = z;
        slab.max[2] = bbox.max[2].min(z + SLAB - 1);
        let values = sample_image(ws, materials.image, &manifest.geometry, slab)?;
        let first = (z - bbox.min[2]) as usize * plane;
        class[first..first + values.len()]
            .par_iter_mut()
            .zip(values)
            .for_each(|(c, v)| {
                if v.is_nan() {
                    *c |= NO_DATA;
                } else if *c == OPEN && within(v, materials.a) {
                    *c |= A;
                } else if *c == OPEN && within(v, materials.b) {
                    *c |= B;
                }
            });
        z = slab.max[2] + 1;
    }
    Ok(class)
}

/// Remove every part of material `which` that is thinner than `thickness` (in finest voxels).
fn drop_thin(class: &mut [u8], which: u8, grid: &Grid, scale: [f32; 3], thickness: f64) {
    // A plate of n voxels reaches (n + 1) / 2 steps from its center to the first voxel outside.
    let core = ((thickness + 1.0) / 2.0 - 1e-3).powi(2) as f32;
    let back = ((thickness + 1.0) / 2.0 + 1e-3).powi(2) as f32;
    let outside: Vec<bool> = class.par_iter().map(|c| c & which == 0).collect();
    let d2 = edt_3d_sq(&outside, grid.size, scale);
    drop(outside);
    let core: Vec<bool> = (d2.par_iter().zip(&*class))
        .map(|(&d, c)| c & which != 0 && d >= core)
        .collect();
    drop(d2);
    if !core.par_iter().any(|&c| c) {
        class.par_iter_mut().for_each(|c| *c &= !which);
        return;
    }
    let d2 = edt_3d_sq(&core, grid.size, scale);
    class.par_iter_mut().zip(d2).for_each(|(c, d)| {
        if d > back {
            *c &= !which;
        }
    });
}

/// The place a line leads to, or `None` outside the grid.
fn step(grid: &Grid, p: [usize; 3], o: [i32; 3]) -> Option<usize> {
    let mut q = [0usize; 3];
    for a in 0..3 {
        q[a] = p[a].checked_add_signed(o[a] as isize)?;
        if q[a] >= grid.size[a] {
            return None;
        }
    }
    Some(q[0] + grid.size[0] * (q[1] + grid.size[1] * q[2]))
}

/// Voxels of A that see B, and the open voxels between them. With these labelled, none is left.
fn contacts(class: &[u8], grid: &Grid, spacing: [f64; 3]) -> Vec<u32> {
    let lines = lines(spacing);
    let mut found: Vec<u32> = (0..class.len())
        .into_par_iter()
        .filter(|&i| class[i] & A != 0)
        .fold(Vec::new, |mut out: Vec<u32>, i| {
            let p = grid.local(i);
            let inside = (0..3).all(|a| {
                [-1, 1].into_iter().all(|s| {
                    let mut to = [0; 3];
                    to[a] = s;
                    step(grid, p, to).is_none_or(|j| class[j] & A != 0)
                })
            });
            if inside {
                return out;
            }
            let clear = lines.iter().find(|l| {
                step(grid, p, l.to).is_some_and(|j| class[j] & B != 0)
                    && (l.through.iter())
                        .all(|&v| step(grid, p, v).is_none_or(|j| class[j] & OPEN != 0))
            });
            if let Some(l) = clear {
                out.push(i as u32);
                let between = l.through.iter().filter_map(|&v| step(grid, p, v));
                out.extend(between.filter(|&j| class[j] & B == 0).map(|j| j as u32));
            }
            out
        })
        .reduce(Vec::new, |mut a, b| {
            a.extend(b);
            a
        });
    found.par_sort_unstable();
    found.dedup();
    found
}

/// Connected groups of `voxels` (sorted), corners included, largest first.
fn groups(voxels: &[u32], grid: &Grid) -> Vec<Vec<u32>> {
    let mut left = vec![false; grid.size.iter().product()];
    for &i in voxels {
        left[i as usize] = true;
    }
    let mut out = Vec::new();
    for &start in voxels {
        if !std::mem::take(&mut left[start as usize]) {
            continue;
        }
        let mut group = vec![start];
        let mut next = 0;
        while next < group.len() {
            grid.neighbors(group[next] as usize, |_, j| {
                if std::mem::take(&mut left[j]) {
                    group.push(j as u32);
                }
            });
            next += 1;
        }
        out.push(group);
    }
    out.sort_by_key(|g| Reverse(g.len()));
    out
}

#[allow(clippy::too_many_arguments)]
pub fn scan_unwalled(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    materials: Materials,
    limit: usize,
) -> Result<ScanResult> {
    materials.check()?;
    let geom: &VolumeGeometry = &manifest.geometry;
    let unit = geom.spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let thickness_mm = materials.min_thickness_mm.unwrap_or(3.0 * unit);
    if thickness_mm.is_nan() || thickness_mm < 0.0 {
        return Err(MaskctlError::usage(
            "--min-thickness-mm must not be negative".to_string(),
        ));
    }
    let walls = match labels {
        Some(ls) => crate::selection::label_bbox(manifest, ls),
        None => manifest.foreground_bbox(),
    };
    let area = walls.and_then(|b| {
        let b = b.padded(REACH as u32, geom.dimensions);
        roi_box.map_or(Some(b), |r| r.intersect(b))
    });
    let mut items = Vec::new();
    let mut total = 0;
    if let Some(area) = area {
        // Far enough out that the edge of the search does not make a material look thin.
        let pad = (thickness_mm / unit).ceil() as u32 + REACH as u32 + 1;
        let grid = Grid::new(area.padded(pad, geom.dimensions), true);
        let mut class = classify(ws, manifest, labels, &materials, &grid)?;
        let scale = geom.spacing.map(|s| (s / unit) as f32);
        for which in [A, B] {
            drop_thin(&mut class, which, &grid, scale, thickness_mm / unit);
        }
        let mut voxels = contacts(&class, &grid, geom.spacing);
        voxels.retain(|&i| area.contains(grid.voxel(i as usize)));
        let places = groups(&voxels, &grid);
        total = places.len();
        for (idx, place) in places.iter().take(limit).enumerate() {
            let n = idx + 1;
            let coords: Vec<[u32; 3]> = place.iter().map(|&i| grid.voxel(i as usize)).collect();
            let name = format!("scan.unwalled.{n}");
            save_scan_selection(ws, branch, rev, &name, &coords)?;
            let (bbox, c, wc) = coords_stats(&coords, manifest);
            let border = place.iter().any(|&i| {
                let mut at = false;
                grid.neighbors(i as usize, |_, j| at |= class[j] & NO_DATA != 0);
                let v = grid.voxel(i as usize);
                at || (0..3).any(|a| v[a] == 0 || v[a] + 1 == geom.dimensions[a])
            });
            items.push(ScanItem {
                n,
                kind: "unwalled".into(),
                selection: Some(name),
                count: coords.len() as u64,
                centroid: c,
                world_centroid: wc,
                bbox,
                metrics: json!({ "at_image_border": border }),
                next: None,
            });
        }
    }
    Ok(ScanResult {
        kind: "unwalled".into(),
        revision: rev,
        total_found: total,
        returned: items.len(),
        items,
        summary: json!({
            "image": materials.image,
            "range_a": materials.a,
            "range_b": materials.b,
            "min_thickness_mm": thickness_mm,
        }),
    })
}
