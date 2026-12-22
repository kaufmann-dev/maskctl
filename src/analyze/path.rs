//! Can one place reach another? Connectivity, widest passing radius, and the route's narrowest point.

use std::collections::VecDeque;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::math::edt::edt_3d_sq;
use crate::selection::load_selection;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Endpoint {
    Voxel([u32; 3]),
    Selection(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PathSpec {
    pub from: Endpoint,
    pub to: Endpoint,
    /// Labels the path may run through; `0` is background.
    pub through: Vec<u16>,
    pub bbox: Option<VoxelBox>,
    /// Selection treated as solid.
    pub block: Option<String>,
    /// Also step across voxel edges and corners.
    pub conn26: bool,
}

#[derive(Clone, Debug)]
pub struct Route {
    pub voxels: Vec<[u32; 3]>,
    /// Distance from the narrowest route voxel to the nearest solid voxel, center to center, so a
    /// one-voxel-wide opening has radius 1. `None` when nothing solid is in range.
    pub radius_mm: Option<f64>,
    pub narrowest: [u32; 3],
}

#[derive(Clone, Debug)]
pub struct PathResult {
    pub route: Option<Route>,
    /// Voxels reachable from `from`.
    pub reachable: u64,
    /// The reachable region runs into a side of `bbox` that is not the volume's own edge, so a
    /// detour outside the box is possible.
    pub leaves_box: bool,
}

pub fn path_json(manifest: &RevisionManifest, res: &PathResult) -> Value {
    let unit = manifest
        .geometry
        .spacing
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let route = res.route.as_ref();
    let radius = route.and_then(|r| r.radius_mm);
    json!({
        "connected": route.is_some(),
        "radius_mm": radius,
        "radius_vox": radius.map(|r| r / unit),
        "narrowest_voxel": route.map(|r| r.narrowest),
        "route_voxels": route.map(|r| r.voxels.len()),
        "reachable_voxels": res.reachable,
        "leaves_box": res.leaves_box,
    })
}

struct Grid {
    bbox: VoxelBox,
    size: [usize; 3],
    steps: Vec<[i32; 3]>,
}

impl Grid {
    fn new(bbox: VoxelBox, conn26: bool) -> Self {
        let mut steps = Vec::new();
        for z in -1..=1i32 {
            for y in -1..=1i32 {
                for x in -1..=1i32 {
                    let n = x.abs() + y.abs() + z.abs();
                    if n == 1 || (conn26 && n > 1) {
                        steps.push([x, y, z]);
                    }
                }
            }
        }
        Self {
            bbox,
            size: bbox.size().map(|s| s as usize),
            steps,
        }
    }

    fn local(&self, i: usize) -> [usize; 3] {
        let [nx, ny, _] = self.size;
        [i % nx, i / nx % ny, i / (nx * ny)]
    }

    fn voxel(&self, i: usize) -> [u32; 3] {
        let p = self.local(i);
        std::array::from_fn(|a| self.bbox.min[a] + p[a] as u32)
    }

    fn index(&self, v: [u32; 3]) -> usize {
        let p: [usize; 3] = std::array::from_fn(|a| (v[a] - self.bbox.min[a]) as usize);
        p[0] + self.size[0] * (p[1] + self.size[1] * p[2])
    }

    /// Call `f(step_index, neighbor)` for every neighbor inside the box.
    #[inline]
    fn neighbors(&self, i: usize, mut f: impl FnMut(usize, usize)) {
        let p = self.local(i);
        for (s, d) in self.steps.iter().enumerate() {
            let q: [usize; 3] = std::array::from_fn(|a| p[a].wrapping_add_signed(d[a] as isize));
            if q[0] < self.size[0] && q[1] < self.size[1] && q[2] < self.size[2] {
                f(s, q[0] + self.size[0] * (q[1] + self.size[1] * q[2]));
            }
        }
    }
}

fn endpoint_indices(
    ws: &Workspace,
    branch: &str,
    grid: &Grid,
    open: &[bool],
    flag: &str,
    end: &Endpoint,
) -> Result<Vec<usize>> {
    match end {
        Endpoint::Voxel(v) => {
            if !grid.bbox.contains(*v) {
                return Err(MaskctlError::usage(format!(
                    "{flag} {v:?} is outside the searched box"
                )));
            }
            let i = grid.index(*v);
            if open[i] {
                return Ok(vec![i]);
            }
            let dist = |w: [u32; 3]| -> u64 {
                (0..3).map(|a| u64::from(w[a].abs_diff(v[a])).pow(2)).sum()
            };
            let near = (0..open.len())
                .into_par_iter()
                .filter(|&j| open[j])
                .min_by_key(|&j| dist(grid.voxel(j)))
                .map(|j| format!("; nearest usable voxel is {:?}", grid.voxel(j)));
            Err(MaskctlError::usage(format!(
                "{flag} {v:?} is not on a --through label{}",
                near.unwrap_or_default()
            )))
        }
        Endpoint::Selection(name) => {
            let mask = load_selection(ws, branch, name)?.to_mask(grid.bbox);
            let hits: Vec<usize> = (0..open.len()).filter(|&i| mask[i] && open[i]).collect();
            if hits.is_empty() {
                return Err(MaskctlError::usage(format!(
                    "{flag} selection {name:?} has no --through voxels in the searched box"
                )));
            }
            Ok(hits)
        }
    }
}

pub fn find_path(
    ws: &Workspace,
    branch: &str,
    manifest: &RevisionManifest,
    spec: &PathSpec,
) -> Result<PathResult> {
    let dims = manifest.geometry.dimensions;
    let bbox = match spec.bbox {
        Some(b) => b
            .clamped(dims)
            .ok_or_else(|| MaskctlError::usage("--box is outside volume bounds"))?,
        None => VoxelBox::full(dims),
    };
    let grid = Grid::new(bbox, spec.conn26);
    let mut open: Vec<bool> = manifest
        .load_roi(&ws.objects_dir(), bbox)?
        .data
        .par_iter()
        .map(|v| spec.through.contains(v))
        .collect();
    if let Some(name) = &spec.block {
        let solid = load_selection(ws, branch, name)?.to_mask(bbox);
        open.par_iter_mut()
            .zip(solid)
            .for_each(|(o, s)| *o = *o && !s);
    }
    let from = endpoint_indices(ws, branch, &grid, &open, "--from", &spec.from)?;
    let to = endpoint_indices(ws, branch, &grid, &open, "--to", &spec.to)?;

    // 1. Everything reachable from `from`.
    let mut region = vec![false; open.len()];
    let mut queue: VecDeque<u32> = VecDeque::new();
    for &i in &from {
        region[i] = true;
        queue.push_back(i as u32);
    }
    let (mut lo, mut hi) = ([u32::MAX; 3], [0u32; 3]);
    let mut reachable = 0u64;
    while let Some(i) = queue.pop_front() {
        reachable += 1;
        let v = grid.voxel(i as usize);
        for a in 0..3 {
            lo[a] = lo[a].min(v[a]);
            hi[a] = hi[a].max(v[a]);
        }
        grid.neighbors(i as usize, |_, j| {
            if open[j] && !region[j] {
                region[j] = true;
                queue.push_back(j as u32);
            }
        });
    }
    let leaves_box = (0..3).any(|a| {
        (lo[a] == bbox.min[a] && bbox.min[a] > 0) || (hi[a] == bbox.max[a] && hi[a] + 1 < dims[a])
    });
    let mut result = PathResult {
        route: None,
        reachable,
        leaves_box,
    };
    if !to.iter().any(|&i| region[i]) {
        return Ok(result);
    }

    // 2. Clearance around every voxel, on the part of the box the region occupies.
    let sub_box = VoxelBox { min: lo, max: hi }.padded(1, dims);
    let sub_box = sub_box.intersect(bbox).unwrap_or(bbox);
    let sub = Grid::new(sub_box, spec.conn26);
    let total: usize = sub.size.iter().product();
    let solid: Vec<bool> = (0..total)
        .into_par_iter()
        .map(|i| !open[grid.index(sub.voxel(i))])
        .collect();
    let inside: Vec<bool> = (0..total)
        .into_par_iter()
        .map(|i| region[grid.index(sub.voxel(i))])
        .collect();
    let remap = |v: Vec<usize>| -> Vec<usize> {
        v.into_iter()
            .filter(|&i| region[i])
            .map(|i| sub.index(grid.voxel(i)))
            .collect()
    };
    let (from, to) = (remap(from), remap(to));
    drop((open, region));
    let spacing = manifest.geometry.spacing;
    let unit = spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let d2 = edt_3d_sq(&solid, sub.size, spacing.map(|s| (s / unit) as f32));
    drop(solid);

    // 3. Widest route: grow from `from`, always through the roomiest frontier voxel.
    const MAX_LEVEL: f32 = 250_000.0;
    let level = |i: usize| d2[i].min(MAX_LEVEL).round() as usize;
    let mut targets = vec![false; total];
    to.iter().for_each(|&i| targets[i] = true);
    let mut seen = vec![false; total];
    let mut now = from.iter().map(|&i| level(i)).max().unwrap_or(0);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); now + 1];
    for &i in &from {
        seen[i] = true;
        buckets[level(i)].push(i as u32);
    }
    let widest = loop {
        let Some(i) = buckets[now].pop() else {
            if now == 0 {
                return Err(MaskctlError::Internal("path search lost its target".into()));
            }
            now -= 1;
            continue;
        };
        if targets[i as usize] {
            break now;
        }
        sub.neighbors(i as usize, |_, j| {
            if inside[j] && !seen[j] {
                seen[j] = true;
                buckets[level(j).min(now)].push(j as u32);
            }
        });
    };
    drop((buckets, seen));

    // 4. Shortest route among the widest ones.
    const UNSEEN: u8 = u8::MAX;
    const START: u8 = u8::MAX - 1;
    let mut came_by = vec![UNSEEN; total];
    let mut queue: VecDeque<u32> = VecDeque::new();
    for &i in from.iter().filter(|&&i| level(i) >= widest) {
        came_by[i] = START;
        queue.push_back(i as u32);
    }
    let mut end = None;
    while let Some(i) = queue.pop_front() {
        let i = i as usize;
        if targets[i] {
            end = Some(i);
            break;
        }
        sub.neighbors(i, |s, j| {
            if inside[j] && came_by[j] == UNSEEN && level(j) >= widest {
                came_by[j] = s as u8;
                queue.push_back(j as u32);
            }
        });
    }
    let Some(mut i) = end else {
        return Err(MaskctlError::Internal(
            "path search lost its widest route".into(),
        ));
    };
    let mut route = vec![i];
    while came_by[i] != START {
        let back = sub.steps[came_by[i] as usize];
        let p = sub.local(i);
        let q: [usize; 3] = std::array::from_fn(|a| p[a].wrapping_add_signed(-back[a] as isize));
        i = q[0] + sub.size[0] * (q[1] + sub.size[1] * q[2]);
        route.push(i);
    }
    route.reverse();
    let tightest = route
        .iter()
        .copied()
        .min_by(|&a, &b| d2[a].total_cmp(&d2[b]))
        .unwrap_or(i);
    result.route = Some(Route {
        voxels: route.iter().map(|&i| sub.voxel(i)).collect(),
        radius_mm: (d2[tightest] < 1.0e19).then(|| f64::from(d2[tightest]).sqrt() * unit),
        narrowest: sub.voxel(tightest),
    });
    Ok(result)
}
