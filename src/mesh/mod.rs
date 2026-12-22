//! Labels to one smooth, closed triangle surface.

mod bvh;
mod fair;
mod net;
mod reduce;
pub mod stl;
mod voxels;

use glam::{DMat4, DVec3};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::json;

use crate::error::{MaskctlError, Result};
use crate::store::manifest::RoiVolume;
use bvh::{Aabb, Bvh};
use net::Net;
use voxels::{Grid, PAD};

/// Points and the three corners of each face, counter-clockwise seen from outside.
pub type Triangles = (Vec<[f32; 3]>, Vec<[u32; 3]>);

/// Triangle reduction error if none is given, as a share of the smallest voxel edge.
const DEFAULT_ERROR: f64 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Smoothing {
    /// Strong on broad, even surfaces and light around small detail.
    Auto,
    Light,
    Strong,
}

#[derive(Clone, Copy, Debug)]
pub struct MeshParams {
    pub smoothing: Smoothing,
    /// Largest surface error when removing triangles; 0 keeps them all.
    pub max_error_mm: Option<f64>,
    pub close_slits: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct MeshReport {
    pub faces: usize,
    pub points: usize,
    pub pieces: usize,
    pub cavities: usize,
    pub through_holes: i64,
    pub volume_mm3: f64,
    pub label_volume_mm3: f64,
    pub bounds_mm: [[f32; 3]; 2],
    /// Distance of the smoothed points from the voxel surface.
    pub moved_mm: Moved,
    /// Average share of the strong smoothing, 0 to 1.
    pub strong_share: f32,
    /// Voxels changed for this mesh only; the labels stay as they are.
    pub voxels: VoxelChanges,
    pub reduction: Reduction,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Moved {
    pub median: f64,
    pub p999: f64,
    pub max: f64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct VoxelChanges {
    /// Added and removed where voxels touched only along an edge or at a corner.
    pub pinches_added: usize,
    pub pinches_removed: usize,
    pub slits_filled: usize,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Reduction {
    pub faces_before: usize,
    pub allowed_mm: f64,
    /// Largest distance from a point of the full surface to the reduced one.
    pub error_mm: f64,
}

/// Mesh every voxel of `roi` whose label is in `labels`. `to_world` maps volume indices to the
/// output frame. Returns the binary STL.
pub fn mesh_labels(
    roi: RoiVolume,
    labels: &[u16],
    to_world: DMat4,
    params: MeshParams,
) -> Result<(Vec<u8>, MeshReport)> {
    let origin = roi.bbox.min.map(|v| f64::from(v) - PAD as f64);
    let to_world = to_world * DMat4::from_translation(DVec3::from_array(origin));
    let axes = [to_world.x_axis, to_world.y_axis, to_world.z_axis].map(|c| c.truncate());
    let voxel_volume = axes[0].cross(axes[1]).dot(axes[2]);
    let edge = axes
        .iter()
        .map(|a| a.length())
        .fold(f64::INFINITY, f64::min);
    let allowed = params.max_error_mm.unwrap_or(DEFAULT_ERROR * edge);

    let mut grid = padded_grid(roi, labels);
    let mut report = MeshReport {
        label_volume_mm3: grid.solid.iter().filter(|&&s| s).count() as f64 * voxel_volume.abs(),
        ..MeshReport::default()
    };
    if params.close_slits {
        report.voxels.slits_filled = grid.close_slits();
    }
    let flips = grid.remove_pinches();
    report.voxels.pinches_added = flips.added;
    report.voxels.pinches_removed = flips.removed;
    let net = net::surface_net(&grid);
    drop(grid);
    if net.quads.is_empty() {
        return Err(MaskctlError::rejected(
            "empty_mesh",
            "nothing is left to mesh: the labels hold no solid part",
            json!({}),
        ));
    }

    let light = fair::light(&net);
    let mut points = match params.smoothing {
        Smoothing::Light => light.clone(),
        Smoothing::Strong => fair::strong(&net),
        Smoothing::Auto => {
            let (points, share) = fair::auto(&net, &light);
            report.strong_share = share;
            points
        }
    };
    if params.smoothing == Smoothing::Strong {
        report.strong_share = 1.0;
    }
    let place = |points: &[[f32; 3]]| -> Vec<[f32; 3]> {
        points
            .par_iter()
            .map(|p| {
                let p = DVec3::from_array(p.map(f64::from));
                to_world.transform_point3(p).to_array().map(|v| v as f32)
            })
            .collect()
    };
    let (world, faces) = uncross(&net, &light, &mut points, &place, voxel_volume < 0.0)?;
    report.moved_mm = moved(&net.points, &points, axes);
    drop(points);
    drop(light);
    drop(net);

    report.reduction = Reduction {
        faces_before: faces.len(),
        allowed_mm: allowed,
        error_mm: 0.0,
    };
    let reduced = if allowed > 0.0 {
        reduce_safely(&world, &faces, allowed, edge)
    } else {
        None
    };
    if let Some(((points, faces), error)) = reduced
        && let Ok(done) = finish(&points, &faces, &mut report)
    {
        report.reduction.error_mm = error;
        return Ok((done, report));
    }
    let done = finish(&world, &faces, &mut report)?;
    Ok((done, report))
}

fn padded_grid(roi: RoiVolume, labels: &[u16]) -> Grid {
    let size = roi.size();
    let dims = size.map(|s| s + 2 * PAD);
    let mut grid = Grid {
        dims,
        solid: vec![false; dims.iter().product()],
        blocked: vec![false; dims.iter().product()],
    };
    let [_, sy, sz] = grid.stride();
    for z in 0..size[2] {
        for y in 0..size[1] {
            let to = PAD + sy * (y + PAD) + sz * (z + PAD);
            for (x, &v) in roi.data[roi.idx(0, y, z)..][..size[0]].iter().enumerate() {
                let i = to + x;
                if labels.contains(&v) {
                    grid.solid[i] = true;
                } else if v != 0 {
                    for n in [i, i - 1, i + 1, i - sy, i + sy, i - sz, i + sz] {
                        grid.blocked[n] = true;
                    }
                }
            }
        }
    }
    grid
}

/// Return faces that cross to the light result, and if even that does not help, to the voxel
/// surface, which never crosses itself.
fn uncross(
    net: &Net,
    light: &[[f32; 3]],
    points: &mut Vec<[f32; 3]>,
    place: &impl Fn(&[[f32; 3]]) -> Vec<[f32; 3]>,
    mirrored: bool,
) -> Result<Triangles> {
    for round in 0..16 {
        let world = place(points);
        let faces = triangles(&world, &net.quads, mirrored);
        let crossing = Bvh::new(&world, &faces).crossing();
        if crossing.is_empty() {
            return Ok((world, faces));
        }
        let mut calm = vec![0f32; points.len()];
        for f in crossing {
            for v in faces[f as usize] {
                calm[v as usize] = 1.0;
            }
        }
        for _ in 0..8 {
            calm = (net.links.near.par_iter().zip(&calm))
                .map(|(near, &c)| {
                    let near = near.iter().filter_map(|&n| calm.get(n as usize));
                    near.fold(c, |m, &n| m.max(n))
                })
                .collect();
        }
        let calm = fair::spread(&calm, &net.links, 5);
        let safe = if round < 6 { light } else { &net.points };
        *points = fair::mix(points, safe, &calm);
    }
    Err(MaskctlError::rejected(
        "crossing_faces",
        "the smoothed surface still cuts through itself",
        json!({}),
    ))
}

/// Split every quad along its shorter diagonal.
fn triangles(points: &[[f32; 3]], quads: &[[u32; 4]], mirrored: bool) -> Vec<[u32; 3]> {
    quads
        .par_iter()
        .flat_map_iter(|&[a, b, c, d]| {
            let gap = |i: u32, j: u32| -> f32 {
                let (p, q) = (points[i as usize], points[j as usize]);
                (0..3).map(|k| (p[k] - q[k]).powi(2)).sum()
            };
            let pair = if gap(a, c) <= gap(b, d) {
                [[a, b, c], [a, c, d]]
            } else {
                [[a, b, d], [b, c, d]]
            };
            pair.map(|[p, q, r]| if mirrored { [p, r, q] } else { [p, q, r] })
        })
        .collect()
}

fn moved(start: &[[f32; 3]], end: &[[f32; 3]], axes: [DVec3; 3]) -> Moved {
    let mut by: Vec<f64> = (start.par_iter().zip(end))
        .map(|(p, q)| {
            (0..3)
                .map(|a| axes[a] * f64::from(q[a] - p[a]))
                .sum::<DVec3>()
                .length()
        })
        .collect();
    by.par_sort_unstable_by(f64::total_cmp);
    let at = |share: f64| by[((by.len() - 1) as f64 * share) as usize];
    Moved {
        median: at(0.5),
        p999: at(0.999),
        max: at(1.0),
    }
}

/// Reduce, look for damage, and repeat with the damaged places locked. Also returns the largest
/// distance from the full surface; `None` if damage remains.
fn reduce_safely(
    points: &[[f32; 3]],
    faces: &[[u32; 3]],
    allowed: f64,
    edge: f64,
) -> Option<(Triangles, f64)> {
    let mut locked = vec![false; points.len()];
    for round in 1..=6 {
        let (p, f) = reduce::reduce(points, faces, &locked, allowed, edge);
        let tree = Bvh::new(&p, &f);
        let crossing = tree.crossing();
        let off: Vec<f64> = points
            .par_iter()
            .map(|q| tree.distance(DVec3::from_array(q.map(f64::from)), 2.0 * allowed))
            .collect();
        let error = off.iter().copied().fold(0.0, f64::max);
        if crossing.is_empty() && error <= allowed {
            return Some(((p, f), error));
        }
        let reach = (edge * f64::from(round)) as f32;
        let bad: Vec<[u32; 3]> = crossing.iter().map(|&i| f[i as usize]).collect();
        let near_bad = Bvh::new(&p, &bad);
        let far: Vec<[f32; 3]> = (points.iter().zip(&off))
            .filter(|(_, d)| **d > allowed)
            .map(|(q, _)| *q)
            .collect();
        let far_faces: Vec<[u32; 3]> = (0..far.len() as u32).map(|i| [i; 3]).collect();
        let near_far = Bvh::new(&far, &far_faces);
        locked.par_iter_mut().zip(points).for_each(|(lock, &q)| {
            let b = Aabb::around([q]).grown(reach);
            *lock = *lock || near_bad.any_near(&b, |_| true) || near_far.any_near(&b, |_| true);
        });
    }
    None
}

/// Encode, read back, and check what a slicer or simulation needs.
fn finish(points: &[[f32; 3]], faces: &[[u32; 3]], report: &mut MeshReport) -> Result<Vec<u8>> {
    let bytes = stl::encode(points, faces);
    let (points, faces) = stl::decode(&bytes)?;
    let shells = stl::inspect(&points, &faces).map_err(|why| {
        MaskctlError::rejected(
            "invalid_mesh",
            format!("no file was written, because {why}"),
            json!({ "faces": faces.len() }),
        )
    })?;
    let bounds = Aabb::around(points.iter().copied());
    report.faces = faces.len();
    report.points = points.len();
    report.pieces = shells.pieces;
    report.cavities = shells.cavities;
    report.through_holes = shells.through_holes;
    report.volume_mm3 = shells.volume;
    report.bounds_mm = [bounds.min, bounds.max];
    Ok(bytes)
}
