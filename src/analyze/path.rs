//! Can one place reach another? Connectivity, widest passing radius, and the route's narrowest point.

use std::collections::{HashSet, VecDeque};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::images::sample_image;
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
    /// Openings the path must cross from one side to the other, in this order.
    #[serde(default)]
    pub via: Vec<Endpoint>,
    /// Selection the path must stay in.
    pub within: Option<String>,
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
    /// Closing the opening at the route's narrowest point disconnects the two places. `None` when
    /// that point has no closed cross-section inside the box.
    pub only_way: Option<bool>,
    /// Searched voxels without image data, which count as closed.
    pub no_data: u64,
}

/// What counts as open.
#[derive(Clone, Copy, Debug)]
pub enum Space<'a> {
    /// The spec's `through` labels.
    Labels,
    /// Image values from `lo` to `hi`; voxels without data are closed.
    Image { name: &'a str, lo: f32, hi: f32 },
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
    let mut out = json!({
        "connected": route.is_some(),
        "radius_mm": radius,
        "radius_vox": radius.map(|r| r / unit),
        "narrowest_voxel": route.map(|r| r.narrowest),
        "route_voxels": route.map(|r| r.voxels.len()),
        "reachable_voxels": res.reachable,
    });
    if route.is_some() {
        out["only_way"] = json!(res.only_way);
    } else {
        out["leaves_box"] = json!(res.leaves_box);
    }
    out
}

pub(super) struct Grid {
    pub bbox: VoxelBox,
    pub size: [usize; 3],
    steps: Vec<[i32; 3]>,
}

impl Grid {
    pub fn new(bbox: VoxelBox, conn26: bool) -> Self {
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

    pub fn local(&self, i: usize) -> [usize; 3] {
        let [nx, ny, _] = self.size;
        [i % nx, i / nx % ny, i / (nx * ny)]
    }

    pub fn voxel(&self, i: usize) -> [u32; 3] {
        let p = self.local(i);
        std::array::from_fn(|a| self.bbox.min[a] + p[a] as u32)
    }

    pub fn index(&self, v: [u32; 3]) -> usize {
        let p: [usize; 3] = std::array::from_fn(|a| (v[a] - self.bbox.min[a]) as usize);
        p[0] + self.size[0] * (p[1] + self.size[1] * p[2])
    }

    /// Call `f(step_index, neighbor)` for every neighbor inside the box.
    #[inline]
    pub fn neighbors(&self, i: usize, mut f: impl FnMut(usize, usize)) {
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
    space: Space,
) -> Result<Vec<usize>> {
    let what = match space {
        Space::Labels => "on a --through label".to_string(),
        Space::Image { name, .. } => format!("open in image {name:?}"),
    };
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
                "{flag} {v:?} is not {what}{}",
                near.unwrap_or_default()
            )))
        }
        Endpoint::Selection(name) => {
            let mask = load_selection(ws, branch, name)?.to_mask(grid.bbox);
            let hits: Vec<usize> = (0..open.len()).filter(|&i| mask[i] && open[i]).collect();
            if hits.is_empty() {
                return Err(MaskctlError::usage(format!(
                    "{flag} selection {name:?} has no voxel {what} in the searched box"
                )));
            }
            Ok(hits)
        }
    }
}

/// Normals of the candidate cross-section planes, one per axis, face diagonal, and space diagonal.
pub(super) const NORMALS: [[i32; 3]; 13] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 1, 0],
    [1, -1, 0],
    [1, 0, 1],
    [1, 0, -1],
    [0, 1, 1],
    [0, 1, -1],
    [1, 1, 1],
    [1, 1, -1],
    [1, -1, 1],
    [-1, 1, 1],
];

/// Signed layer of `p` along `normal`. A slab of as many layers as `normal` has nonzero parts stops
/// face, edge, and corner steps alike.
pub(super) fn layer(normal: [i32; 3], center: [usize; 3], p: [usize; 3]) -> i32 {
    (0..3)
        .map(|a| normal[a] * (p[a] as i32 - center[a] as i32))
        .sum()
}

/// An opening's cross-section: a slab just thick enough to stop edge and corner steps.
struct Cut {
    voxels: Vec<usize>,
    normal: [i32; 3],
    center: [usize; 3],
}

impl Cut {
    /// `true` on the side the normal points to.
    fn ahead(&self, p: [usize; 3]) -> bool {
        layer(self.normal, self.center, p) > 0
    }

    /// Smallest cross-section through any of `at` that is closed off by solid voxels in the grid.
    fn smallest(grid: &Grid, open: &[bool], at: &[usize]) -> Option<Self> {
        // Small limits first: a plane through open space can hold very many voxels.
        [256, 4096, 65_536, usize::MAX].into_iter().find_map(|cap| {
            at.iter()
                .filter_map(|&i| Self::smallest_at(grid, open, i, cap))
                .min_by_key(|c| c.voxels.len())
        })
    }

    fn smallest_at(grid: &Grid, open: &[bool], at: usize, cap: usize) -> Option<Self> {
        let center = grid.local(at);
        let wide = Grid::new(grid.bbox, true);
        let mut best: Option<Self> = None;
        let limit = |best: &Option<Self>| best.as_ref().map_or(cap, |b| b.voxels.len());
        for normal in NORMALS {
            let thickness: i32 = normal.iter().map(|n| n.abs()).sum();
            let mut seen = HashSet::from([at]);
            let mut voxels = vec![at];
            let mut next = 0;
            let mut closed = true;
            while closed && next < voxels.len() {
                let i = voxels[next];
                next += 1;
                let p = grid.local(i);
                closed = (0..3).all(|a| p[a] > 0 && p[a] + 1 < grid.size[a])
                    && voxels.len() < limit(&best);
                wide.neighbors(i, |_, j| {
                    let layer = layer(normal, center, grid.local(j));
                    if open[j] && (0..thickness).contains(&layer) && seen.insert(j) {
                        voxels.push(j);
                    }
                });
            }
            if closed && voxels.len() < limit(&best) {
                best = Some(Self {
                    voxels,
                    normal,
                    center,
                });
            }
        }
        best
    }
}

/// Every voxel of `open` reachable from `from`.
fn flood(grid: &Grid, open: &[bool], from: &[usize]) -> Vec<bool> {
    let mut region = vec![false; open.len()];
    let mut queue: VecDeque<u32> = VecDeque::new();
    for &i in from {
        if open[i] && !region[i] {
            region[i] = true;
            queue.push_back(i as u32);
        }
    }
    while let Some(i) = queue.pop_front() {
        grid.neighbors(i as usize, |_, j| {
            if open[j] && !region[j] {
                region[j] = true;
                queue.push_back(j as u32);
            }
        });
    }
    region
}

/// Squared clearance of the widest way and that way itself, shortest first. `step` can forbid
/// single steps; it is asked in walking direction.
pub(super) fn widest_route(
    grid: &Grid,
    inside: &[bool],
    d2: &[f32],
    from: &[usize],
    to: &[usize],
    step: impl Fn(usize, usize) -> bool,
) -> Option<(usize, Vec<usize>)> {
    // Grow from `from`, always through the roomiest frontier voxel.
    const MAX_LEVEL: f32 = 250_000.0;
    let total = inside.len();
    let level = |i: usize| d2[i].min(MAX_LEVEL).round() as usize;
    let mut targets = vec![false; total];
    to.iter().for_each(|&i| targets[i] = true);
    let mut seen = vec![false; total];
    let mut now = from.iter().map(|&i| level(i)).max()?;
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); now + 1];
    for &i in from {
        seen[i] = true;
        buckets[level(i)].push(i as u32);
    }
    let widest = loop {
        let Some(i) = buckets[now].pop() else {
            now = now.checked_sub(1)?;
            continue;
        };
        if targets[i as usize] {
            break now;
        }
        grid.neighbors(i as usize, |_, j| {
            if inside[j] && !seen[j] && step(i as usize, j) {
                seen[j] = true;
                buckets[level(j).min(now)].push(j as u32);
            }
        });
    };
    drop((buckets, seen));

    // Shortest route among the widest ones.
    const UNSEEN: u8 = u8::MAX;
    const START: u8 = u8::MAX - 1;
    let mut came_by = vec![UNSEEN; total];
    let mut queue: VecDeque<u32> = VecDeque::new();
    for &i in from.iter().filter(|&&i| level(i) >= widest) {
        came_by[i] = START;
        queue.push_back(i as u32);
    }
    let mut i = loop {
        let i = queue.pop_front()? as usize;
        if targets[i] {
            break i;
        }
        grid.neighbors(i, |s, j| {
            if inside[j] && came_by[j] == UNSEEN && level(j) >= widest && step(i, j) {
                came_by[j] = s as u8;
                queue.push_back(j as u32);
            }
        });
    };
    let mut route = vec![i];
    while came_by[i] != START {
        let back = grid.steps[came_by[i] as usize];
        let p = grid.local(i);
        let q: [usize; 3] = std::array::from_fn(|a| p[a].wrapping_add_signed(-back[a] as isize));
        i = q[0] + grid.size[0] * (q[1] + grid.size[1] * q[2]);
        route.push(i);
    }
    route.reverse();
    Some((widest, route))
}

/// Widest route that crosses every cut from one side to the other, in order.
fn route_through_cuts(
    grid: &Grid,
    inside: &[bool],
    d2: &[f32],
    from: &[usize],
    to: &[usize],
    cuts: &[Cut],
) -> Option<Vec<usize>> {
    let mut member = vec![0u8; if cuts.is_empty() { 0 } else { inside.len() }];
    let mut anchors = Vec::new();
    for (k, cut) in cuts.iter().enumerate() {
        cut.voxels.iter().for_each(|&i| member[i] |= 1 << k);
        anchors.push(
            cut.voxels
                .iter()
                .copied()
                .max_by(|&a, &b| d2[a].total_cmp(&d2[b]))?,
        );
    }
    // Best route so far by the side (`ahead`) on which the previous cut must be left.
    let mut best: [Option<(usize, Vec<usize>)>; 2] = [Some((usize::MAX, Vec::new())), None];
    for leg in 0..=cuts.len() {
        let mut next: [Option<(usize, Vec<usize>)>; 2] = [None, None];
        for (exit, so_far) in best.iter().enumerate() {
            let Some((width, voxels)) = so_far else {
                continue;
            };
            let sides = if leg == cuts.len() { 1 } else { 2 };
            for (entry, slot) in next.iter_mut().enumerate().take(sides) {
                // Around a cut, only its chosen side may be used.
                let gate = |k: usize, ahead: bool, i: usize, j: usize| {
                    let (a, b) = (member[i] >> k & 1, member[j] >> k & 1);
                    a == b || cuts[k].ahead(grid.local(if a == 0 { i } else { j })) == ahead
                };
                let step = |i: usize, j: usize| {
                    member.is_empty()
                        || member[i] | member[j] == 0
                        || ((leg == 0 || gate(leg - 1, exit == 1, i, j))
                            && (leg == cuts.len() || gate(leg, entry == 1, i, j)))
                };
                let start = if leg == 0 {
                    from
                } else {
                    &anchors[leg - 1..leg]
                };
                let end = if leg == cuts.len() {
                    to
                } else {
                    &anchors[leg..=leg]
                };
                let Some((w, r)) = widest_route(grid, inside, d2, start, end, step) else {
                    continue;
                };
                let w = w.min(*width);
                let skip = usize::from(!voxels.is_empty());
                let length = voxels.len() + r.len() - skip;
                if slot
                    .as_ref()
                    .is_none_or(|(have, v)| w > *have || (w == *have && length < v.len()))
                {
                    *slot = Some((w, [&voxels[..], &r[skip..]].concat()));
                }
            }
        }
        // Entered on one side, so it must be left on the other.
        if leg < cuts.len() {
            next.swap(0, 1);
        }
        best = next;
    }
    let [a, b] = best;
    a.or(b).map(|(_, r)| r)
}

pub fn find_path(
    ws: &Workspace,
    branch: &str,
    manifest: &RevisionManifest,
    spec: &PathSpec,
    space: Space,
) -> Result<PathResult> {
    let dims = manifest.geometry.dimensions;
    let bbox = match spec.bbox {
        Some(b) => b
            .clamped(dims)
            .ok_or_else(|| MaskctlError::usage("--box is outside volume bounds"))?,
        None => VoxelBox::full(dims),
    };
    if spec.via.len() > 8 {
        return Err(MaskctlError::usage("--via can be given at most 8 times"));
    }
    let grid = Grid::new(bbox, spec.conn26);
    let mut no_data = 0;
    let mut open: Vec<bool> = match space {
        Space::Labels => manifest
            .load_roi(&ws.objects_dir(), bbox)?
            .data
            .par_iter()
            .map(|v| spec.through.contains(v))
            .collect(),
        Space::Image { name, lo, hi } => {
            let values = sample_image(ws, name, &manifest.geometry, bbox)?;
            no_data = values.par_iter().filter(|v| v.is_nan()).count() as u64;
            values.par_iter().map(|v| (lo..=hi).contains(v)).collect()
        }
    };
    for (name, keep) in [(&spec.block, false), (&spec.within, true)] {
        if let Some(name) = name {
            let mask = load_selection(ws, branch, name)?.to_mask(bbox);
            open.par_iter_mut()
                .zip(mask)
                .for_each(|(o, m)| *o = *o && m == keep);
        }
    }
    let ends =
        |flag: &str, end: &Endpoint| endpoint_indices(ws, branch, &grid, &open, flag, end, space);
    let from = ends("--from", &spec.from)?;
    let to = ends("--to", &spec.to)?;
    let via: Vec<Vec<usize>> = spec
        .via
        .iter()
        .map(|v| ends("--via", v))
        .collect::<Result<_>>()?;

    let region = flood(&grid, &open, &from);
    let (mut lo, mut hi) = ([u32::MAX; 3], [0u32; 3]);
    let mut reachable = 0u64;
    for i in (0..region.len()).filter(|&i| region[i]) {
        reachable += 1;
        let v = grid.voxel(i);
        for a in 0..3 {
            lo[a] = lo[a].min(v[a]);
            hi[a] = hi[a].max(v[a]);
        }
    }
    let leaves_box = (0..3).any(|a| {
        (lo[a] == bbox.min[a] && bbox.min[a] > 0) || (hi[a] == bbox.max[a] && hi[a] + 1 < dims[a])
    });
    let mut result = PathResult {
        route: None,
        reachable,
        leaves_box,
        only_way: None,
        no_data,
    };
    if std::iter::once(&to)
        .chain(&via)
        .any(|stop| !stop.iter().any(|&i| region[i]))
    {
        return Ok(result);
    }

    // Clearance around every voxel, on the part of the box the region occupies.
    let sub_box = VoxelBox { min: lo, max: hi }.padded(1, dims);
    let sub_box = sub_box.intersect(bbox).unwrap_or(bbox);
    let sub = Grid::new(sub_box, spec.conn26);
    let total: usize = sub.size.iter().product();
    let solid: Vec<bool> = (0..total)
        .into_par_iter()
        .map(|i| !open[grid.index(sub.voxel(i))])
        .collect();
    let mut inside: Vec<bool> = (0..total)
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
    let via: Vec<Vec<usize>> = via.into_iter().map(remap).collect();
    drop((open, region));
    let spacing = manifest.geometry.spacing;
    let unit = spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let d2 = edt_3d_sq(&solid, sub.size, spacing.map(|s| (s / unit) as f32));
    drop(solid);

    let mut cuts = Vec::new();
    for stop in &via {
        let roomiest = stop
            .iter()
            .copied()
            .max_by(|&a, &b| d2[a].total_cmp(&d2[b]))
            .expect("every stop was reached");
        cuts.push(Cut::smallest(&sub, &inside, &[roomiest]).ok_or_else(|| {
            MaskctlError::usage(format!(
                "--via {:?} is not in an opening that is closed all around inside the searched box; move it into the opening or enlarge --box",
                sub.voxel(roomiest)
            ))
        })?);
    }
    let Some(route) = route_through_cuts(&sub, &inside, &d2, &from, &to, &cuts) else {
        return Ok(result);
    };
    let least = route.iter().map(|&i| d2[i]).fold(f32::INFINITY, f32::min);
    let mut tightest = *route
        .iter()
        .find(|&&i| d2[i] == least)
        .ok_or_else(|| MaskctlError::Internal("path search returned an empty route".into()))?;
    if least < 1.0e19 {
        // Several places can be equally tight: report one inside an opening if there is one.
        let ties: Vec<usize> = route.iter().copied().filter(|&i| d2[i] == least).collect();
        if let Some(cut) = Cut::smallest(&sub, &inside, &ties) {
            tightest = sub.index(std::array::from_fn(|a| {
                sub.bbox.min[a] + cut.center[a] as u32
            }));
            cut.voxels.iter().for_each(|&i| inside[i] = false);
            let rest = flood(&sub, &inside, &from);
            result.only_way = Some(!to.iter().any(|&i| rest[i]));
        }
    }
    result.route = Some(Route {
        voxels: route.iter().map(|&i| sub.voxel(i)).collect(),
        radius_mm: (d2[tightest] < 1.0e19).then(|| f64::from(d2[tightest]).sqrt() * unit),
        narrowest: sub.voxel(tightest),
    });
    Ok(result)
}
