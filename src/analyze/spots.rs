//! Where two revisions differ, as a ranked list of places to look at.
//!
//! Most edits touch a thin skin of voxels, and what goes wrong stands out from it: a ridge, a
//! filled gap, a lost piece. So places are ranked by how far a label's surface moved, not by how
//! many voxels changed.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};

use glam::DVec3;
use rayon::prelude::*;
use serde::Serialize;

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::render::camera::{direction_from_angles, fit_half_height, look_at};
use crate::render::compose::Tile3D;
use crate::render::raycast::{RayScene, RenderMode, VisibilityFilter};
use crate::store::chunk::CHUNK_SIZE;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

/// Surface shifts are measured up to this many voxels.
const REACH: i32 = 8;
/// Larger places are split, so that each one is shown close enough to judge.
const MAX_EXTENT: u32 = 80;
/// Voxels checked for visibility per place.
const PROBES: usize = 48;

#[derive(Clone, Debug, Serialize)]
pub struct Spot {
    #[serde(skip)]
    pub voxels: Vec<[u32; 3]>,
    pub added: u64,
    pub removed: u64,
    pub relabeled: u64,
    /// Largest distance from a changed voxel to where its new label already was before.
    pub shift_mm: f64,
    /// No voxel changed deeper than the outermost layer.
    pub one_layer: bool,
    pub bbox: VoxelBox,
}

#[derive(Clone, Copy)]
struct Change {
    at: [u32; 3],
    old: u16,
    new: u16,
    shift_mm: f32,
    /// The new label was already present in a voxel sharing a face or edge.
    shallow: bool,
}

/// Label pairs that count as different when only `label` matters.
fn seen(v: u16, label: Option<u16>) -> u16 {
    match label {
        Some(l) if v != l => 0,
        _ => v,
    }
}

fn changes(
    ws: &Workspace,
    ma: &RevisionManifest,
    mb: &RevisionManifest,
    label: Option<u16>,
) -> Result<Vec<Change>> {
    let dims = ma.geometry.dimensions;
    let sp = ma.geometry.spacing;
    let mut steps: Vec<([i32; 3], f32)> = (-REACH..=REACH)
        .flat_map(|x| (-REACH..=REACH).flat_map(move |y| (-REACH..=REACH).map(move |z| [x, y, z])))
        .filter(|s| *s != [0; 3] && s.iter().map(|v| v * v).sum::<i32>() <= REACH * REACH)
        .map(|s| {
            let d2: f64 = (0..3).map(|a| (f64::from(s[a]) * sp[a]).powi(2)).sum();
            (s, d2.sqrt() as f32)
        })
        .collect();
    steps.sort_by(|a, b| a.1.total_cmp(&b.1));
    let farthest = steps.last().map_or(0.0, |s| s.1);
    let objects = ws.objects_dir();

    let parts: Vec<Vec<Change>> = (0..ma.chunks.len())
        .into_par_iter()
        .map(|idx| {
            if ma.chunks[idx].eq_content(&mb.chunks[idx]) {
                return Ok(Vec::new());
            }
            let coords = ma.chunk_coords(idx);
            let min = coords.map(|c| c * CHUNK_SIZE as u32);
            let size = ma.valid_chunk_size(coords[0], coords[1], coords[2]);
            let max = std::array::from_fn(|a| min[a] + size[a] as u32 - 1);
            // The old labels, with enough around the chunk to measure every shift.
            let old = ma.load_roi(&objects, VoxelBox { min, max }.padded(REACH as u32, dims))?;
            let new = mb.load_chunk(&objects, idx)?;
            let mut out = Vec::new();
            for z in 0..size[2] {
                for y in 0..size[1] {
                    for x in 0..size[0] {
                        let at = [min[0] + x as u32, min[1] + y as u32, min[2] + z as u32];
                        let was =
                            |v: [u32; 3]| old.get_global(v[0], v[1], v[2]).map(|v| seen(v, label));
                        let (o, n) = (was(at).unwrap_or(0), seen(new.get(x, y, z), label));
                        if o == n {
                            continue;
                        }
                        let near = steps.iter().find(|(s, _)| {
                            let v: [i64; 3] =
                                std::array::from_fn(|a| i64::from(at[a]) + i64::from(s[a]));
                            v.iter().all(|c| *c >= 0) && was(v.map(|c| c as u32)) == Some(n)
                        });
                        out.push(Change {
                            at,
                            old: o,
                            new: n,
                            shift_mm: near.map_or(farthest, |s| s.1),
                            shallow: near
                                .is_some_and(|(s, _)| s.iter().map(|v| v * v).sum::<i32>() <= 2),
                        });
                    }
                }
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;
    Ok(parts.concat())
}

/// Finds the changes around a voxel.
struct Lookup<'a> {
    all: &'a [Change],
    dims: [u32; 3],
    at: HashMap<[u32; 3], u32>,
}

impl<'a> Lookup<'a> {
    fn new(all: &'a [Change], members: &[u32], dims: [u32; 3]) -> Self {
        let at = members.iter().map(|&i| (all[i as usize].at, i)).collect();
        Self { all, dims, at }
    }

    /// Members at most `gap` steps from change `i` along every axis.
    fn around(&self, i: u32, gap: u32) -> impl Iterator<Item = u32> {
        let v = self.all[i as usize].at;
        let near = VoxelBox { min: v, max: v }.padded(gap, self.dims);
        let [x, y, z] = [0, 1, 2].map(|a| near.min[a]..=near.max[a]);
        z.flat_map(move |z| {
            let x = x.clone();
            y.clone()
                .flat_map(move |y| x.clone().map(move |x| [x, y, z]))
        })
        .filter_map(|v| self.at.get(&v).copied())
    }
}

/// Group `members` (indices into `all`) into pieces whose voxels lie at most `gap` steps apart.
fn group(all: &[Change], members: &[u32], gap: u32, dims: [u32; 3]) -> Vec<Vec<u32>> {
    let lookup = Lookup::new(all, members, dims);
    let mut left: HashSet<u32> = members.iter().copied().collect();
    let mut out = Vec::new();
    for &first in members {
        if !left.remove(&first) {
            continue;
        }
        let mut piece = vec![first];
        let mut next = 0;
        while next < piece.len() {
            for j in lookup.around(piece[next], gap) {
                if left.remove(&j) {
                    piece.push(j);
                }
            }
            next += 1;
        }
        out.push(piece);
    }
    out
}

fn bounds(all: &[Change], piece: &[u32]) -> VoxelBox {
    let one = |&i: &u32| {
        let v = all[i as usize].at;
        VoxelBox { min: v, max: v }
    };
    let first = one(&piece[0]);
    piece.iter().map(one).fold(first, |a, b| a.union(b))
}

/// Cut a piece into equal blocks no longer than [`MAX_EXTENT`] along any axis.
fn split(all: &[Change], piece: Vec<u32>) -> Vec<Vec<u32>> {
    let b = bounds(all, &piece);
    let size: [u32; 3] = std::array::from_fn(|a| b.max[a] - b.min[a] + 1);
    let parts = size.map(|n| n.div_ceil(MAX_EXTENT));
    if parts == [1; 3] {
        return vec![piece];
    }
    let mut blocks = BTreeMap::<[u32; 3], Vec<u32>>::new();
    for i in piece {
        let v = all[i as usize].at;
        let block = std::array::from_fn(|a| (v[a] - b.min[a]) * parts[a] / size[a]);
        blocks.entry(block).or_default().push(i);
    }
    blocks.into_values().collect()
}

/// Places where the revisions differ, most striking first.
pub fn find_spots(
    ws: &Workspace,
    ma: &RevisionManifest,
    mb: &RevisionManifest,
    label: Option<u16>,
) -> Result<Vec<Spot>> {
    let dims = ma.geometry.dimensions;
    if dims != mb.geometry.dimensions {
        return Err(MaskctlError::usage(format!(
            "the revisions have different grids ({dims:?} and {:?})",
            mb.geometry.dimensions
        )));
    }
    let all = changes(ws, ma, mb, label)?;
    let (skin, deep): (Vec<u32>, Vec<u32>) =
        (0..all.len() as u32).partition(|&i| all[i as usize].shallow);
    // Deep changes are grouped on their own: the skin around them may join the whole object. They
    // only take the skin that touches them.
    let mut pieces = group(&all, &deep, 2, dims);
    let lookup = Lookup::new(&all, &skin, dims);
    let mut left: HashSet<u32> = skin.iter().copied().collect();
    for piece in &mut pieces {
        for n in 0..piece.len() {
            piece.extend(lookup.around(piece[n], 1).filter(|j| left.remove(j)));
        }
    }
    let skin: Vec<u32> = skin.into_iter().filter(|i| left.contains(i)).collect();
    pieces.extend(group(&all, &skin, 1, dims));
    let mut spots: Vec<Spot> = pieces
        .into_iter()
        .flat_map(|piece| split(&all, piece))
        .map(|piece| {
            let of = |f: fn(&Change) -> bool| {
                piece.iter().filter(|&&i| f(&all[i as usize])).count() as u64
            };
            Spot {
                voxels: piece.iter().map(|&i| all[i as usize].at).collect(),
                added: of(|c| c.old == 0),
                removed: of(|c| c.new == 0),
                relabeled: of(|c| c.old != 0 && c.new != 0),
                shift_mm: piece
                    .iter()
                    .map(|&i| f64::from(all[i as usize].shift_mm))
                    .fold(0.0, f64::max),
                one_layer: piece.iter().all(|&i| all[i as usize].shallow),
                bbox: bounds(&all, &piece),
            }
        })
        .collect();
    spots.sort_by(|a, b| {
        b.shift_mm.total_cmp(&a.shift_mm).then_with(|| {
            (Reverse(a.voxels.len()), a.bbox.min).cmp(&(Reverse(b.voxels.len()), b.bbox.min))
        })
    });
    Ok(spots)
}

/// Directions a place is looked at from, plain ones first.
fn directions() -> Vec<(f64, f64)> {
    let ring = [0.0, 90.0, -90.0, 180.0, 45.0, -45.0, 135.0, -135.0];
    [15.0, -15.0, 50.0, -50.0]
        .into_iter()
        .flat_map(|el| ring.map(|az| (az, el)))
        .chain([(0.0, 90.0), (0.0, -90.0)])
        .collect()
}

/// `before`, `after`, and `changed` tiles of one place from the camera that sees most of it. The
/// surroundings are cut away as far as needed, so places inside closed objects show up too.
pub fn draw_spot(
    ws: &Workspace,
    (rev_a, ma): (u64, &RevisionManifest),
    (rev_b, mb): (u64, &RevisionManifest),
    spot: &Spot,
    n: usize,
    size: u32,
) -> Result<Vec<(Tile3D, u64)>> {
    let geom = &ma.geometry;
    let world = |v: [u32; 3]| DVec3::from_array(geom.voxel_to_world(v.map(f64::from)));
    let step = spot.voxels.len().div_ceil(PROBES);
    let probes: Vec<[u32; 3]> = spot.voxels.iter().copied().step_by(step).collect();
    let views = directions();

    let mut best: Option<(usize, usize, VoxelBox, RayScene, RayScene)> = None;
    for margin in [14, 7, 3] {
        let clip = spot.bbox.padded(margin, geom.dimensions);
        let scene = |m: &RevisionManifest| {
            let filter = VisibilityFilter {
                clip_box: Some(clip),
                ..VisibilityFilter::default()
            };
            RayScene::build(ws, m.clone(), filter, RenderMode::Labels, None, None)
        };
        let (before, after) = (scene(ma)?, scene(mb)?);
        let (lo, hi) = geom.voxel_box_to_world_bounds(clip);
        let far = (DVec3::from_array(hi) - DVec3::from_array(lo)).length() + 1.0;
        let hits = |&(az, el): &(f64, f64)| {
            let (to_cam, _) = direction_from_angles(az, el);
            probes
                .iter()
                .filter(|&&v| {
                    [&before, &after].iter().any(|s| {
                        s.trace_ray(world(v) + to_cam * far, -to_cam)
                            .is_some_and(|hit| (0..3).all(|a| hit.voxel[a].abs_diff(v[a]) <= 1))
                    })
                })
                .count()
        };
        let counts: Vec<usize> = views.par_iter().map(hits).collect();
        let (view, &count) = counts
            .iter()
            .enumerate()
            .max_by_key(|&(i, c)| (*c, Reverse(i)))
            .expect("there is always a direction");
        let enough = 2 * count >= probes.len();
        if best.as_ref().is_none_or(|b| count > b.0) {
            best = Some((count, view, clip, before, after));
        }
        if enough {
            break;
        }
    }
    let (_, view, clip, before, after) = best.expect("at least one margin was tried");

    let (az, el) = views[view];
    let (to_cam, up) = direction_from_angles(az, el);
    let (lo, hi) = geom.voxel_box_to_world_bounds(clip);
    let (lo, hi) = (DVec3::from_array(lo), DVec3::from_array(hi));
    let half = fit_half_height(lo, hi, to_cam, up, 1.0);
    let far = (hi - lo).length() + 1.0;
    let camera = look_at(0.5 * (lo + hi), to_cam, up, half, size, size, far, true);
    let changed = RayScene::build(
        ws,
        mb.clone(),
        after.filter.clone(),
        RenderMode::Diff,
        None,
        Some(ma.clone()),
    )?;
    let note = format!(
        "{} voxels, moved {:.2} {}",
        spot.voxels.len(),
        spot.shift_mm,
        geom.units
    );
    Ok([
        ("before", rev_a, &before, RenderMode::Labels),
        ("after", rev_b, &after, RenderMode::Labels),
        ("changed", rev_b, &changed, RenderMode::Diff),
    ]
    .into_iter()
    .map(|(what, rev, scene, mode)| {
        let tile = Tile3D {
            name: format!("spot{n}_{what}"),
            label: format!("{n} {what} (rev {rev}) az {az:.0} el {el:.0}"),
            image: scene.render_tile(&camera, mode),
            camera: camera.clone(),
            subtitle: (what == "changed").then(|| note.clone()),
            clip_box: Some(clip),
        };
        (tile, rev)
    })
    .collect())
}
