//! Small openings: holes in walls, channels, and gaps that only meet at an edge or corner.
//!
//! An opening is a planar cross-section of open voxels that is closed off by solid voxels all
//! around, is nowhere wider than the limit, and has open space on both sides. A dent fails the
//! last test: behind the cross-section it ends.

use std::cmp::Reverse;
use std::collections::{HashSet, VecDeque};
use std::sync::Mutex;

use rayon::prelude::*;
use serde_json::{Value, json};

use super::path::{Grid, NORMALS, layer, widest_route};
use super::{ScanItem, ScanResult, coords_stats, save_scan_selection};
use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::images::{load_image_meta, sample_image};
use crate::math::edt::edt_3d_sq;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

/// A side that holds this many voxels counts as open space even if all of it is narrow.
const SPACE_VOXELS: usize = 4096;
/// How far image values are read on each side of an opening, in steps.
const SIDE_STEPS: usize = 3;

struct Section {
    voxels: Vec<u32>,
    normal: [i32; 3],
}

/// Open space of one revision.
struct Space<'a> {
    grid: &'a Grid,
    open: Vec<bool>,
    /// Open voxels no wider than the limit.
    narrow: Vec<bool>,
}

/// An opening, the open voxels on both sides of it, and the way between them.
struct Opening {
    section: Section,
    sides: [Vec<u32>; 2],
    d2: usize,
    corner_only: bool,
}

impl Space<'_> {
    fn narrow(&self, i: usize) -> bool {
        self.narrow[i]
    }

    fn on_edge(&self, i: usize) -> bool {
        let p = self.grid.local(i);
        (0..3).any(|a| p[a] == 0 || p[a] + 1 == self.grid.size[a])
    }

    /// The closed cross-section around `at`, if `at` is its roomiest voxel. Every cross-section has
    /// exactly one such voxel, so none is found twice.
    fn section(
        &self,
        d2: &[f32],
        at: usize,
        normal: [i32; 3],
        stamp: &mut [u32],
        round: u32,
    ) -> Option<Section> {
        let thickness: i32 = normal.iter().map(|n| n.abs()).sum();
        let center = self.grid.local(at);
        let rank = |i: usize| (d2[i], Reverse(i));
        let mut voxels = vec![at as u32];
        stamp[at] = round;
        let mut next = 0;
        while next < voxels.len() {
            let i = voxels[next] as usize;
            next += 1;
            if self.on_edge(i) {
                return None;
            }
            let mut closed = true;
            self.grid.neighbors(i, |_, j| {
                if !closed || !self.open[j] || stamp[j] == round {
                    return;
                }
                let l = layer(normal, center, self.grid.local(j));
                if (0..thickness).contains(&l) {
                    stamp[j] = round;
                    voxels.push(j as u32);
                    closed = self.narrow(j) && (l != 0 || rank(j) < rank(at));
                }
            });
            if !closed {
                return None;
            }
        }
        Some(Section { voxels, normal })
    }

    /// Open voxels touching the section on one side of it.
    fn rim(&self, s: &Section, members: &HashSet<u32>, ahead: bool, blocked: &[bool]) -> Vec<u32> {
        let center = self.grid.local(s.voxels[0] as usize);
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for &i in &s.voxels {
            self.grid.neighbors(i as usize, |_, j| {
                if self.open[j]
                    && !blocked[j]
                    && !members.contains(&(j as u32))
                    && (layer(s.normal, center, self.grid.local(j)) > 0) == ahead
                    && seen.insert(j as u32)
                {
                    out.push(j as u32);
                }
            });
        }
        out
    }

    /// Does this side of the section lead to open space?
    fn leads_out(&self, start: Vec<u32>, members: &HashSet<u32>, blocked: &[bool]) -> bool {
        let mut seen: HashSet<u32> = start.iter().copied().collect();
        let mut queue: VecDeque<u32> = start.into();
        while let Some(i) = queue.pop_front() {
            let i = i as usize;
            if !self.narrow(i) || self.on_edge(i) || seen.len() > SPACE_VOXELS {
                return true;
            }
            self.grid.neighbors(i, |_, j| {
                let k = j as u32;
                if self.open[j] && !blocked[j] && !members.contains(&k) && seen.insert(k) {
                    queue.push_back(k);
                }
            });
        }
        false
    }

    fn is_opening(&self, s: &Section, blocked: &[bool]) -> bool {
        let members: HashSet<u32> = s.voxels.iter().copied().collect();
        [false, true].into_iter().all(|ahead| {
            let rim = self.rim(s, &members, ahead, blocked);
            !rim.is_empty() && self.leads_out(rim, &members, blocked)
        })
    }

    /// Squared clearance of the widest way through, measured as `path` does, and whether it needs
    /// steps across voxel edges or corners.
    fn way_through(
        &self,
        all_d2: &[f32],
        s: &Section,
        sides: &[Vec<u32>; 2],
    ) -> Option<(usize, bool)> {
        let all = || s.voxels.iter().chain(&sides[0]).chain(&sides[1]).copied();
        let (mut lo, mut hi) = ([u32::MAX; 3], [0u32; 3]);
        for i in all() {
            let v = self.grid.voxel(i as usize);
            lo = std::array::from_fn(|a| lo[a].min(v[a]));
            hi = std::array::from_fn(|a| hi[a].max(v[a]));
        }
        [false, true].into_iter().find_map(|corners| {
            let local = Grid::new(VoxelBox { min: lo, max: hi }, corners);
            let at = |i: u32| local.index(self.grid.voxel(i as usize));
            let total = local.size.iter().product();
            let (mut inside, mut d2) = (vec![false; total], vec![0.0; total]);
            for i in all() {
                inside[at(i)] = true;
                d2[at(i)] = all_d2[i as usize];
            }
            let [from, to] = sides
                .each_ref()
                .map(|side| side.iter().map(|&i| at(i)).collect::<Vec<_>>());
            let members: HashSet<usize> = s.voxels.iter().map(|&i| at(i)).collect();
            let center = local.local(at(s.voxels[0]));
            // The sides may meet around a nearby edge: only steps through the section count.
            let ahead = |i: usize| layer(s.normal, center, local.local(i)) > 0;
            let step = |i: usize, j: usize| {
                members.contains(&i) || members.contains(&j) || ahead(i) == ahead(j)
            };
            widest_route(&local, &inside, &d2, &from, &to, step).map(|(d2, _)| (d2, corners))
        })
    }

    /// Voxels within a few steps of `rim`, staying on its side.
    fn side(&self, rim: &[u32], members: &HashSet<u32>) -> Vec<u32> {
        let mut seen: HashSet<u32> = rim.iter().copied().collect();
        let mut out = rim.to_vec();
        let mut from = 0;
        for _ in 1..SIDE_STEPS {
            let to = out.len();
            for n in from..to {
                self.grid.neighbors(out[n] as usize, |_, j| {
                    let k = j as u32;
                    if self.open[j] && !members.contains(&k) && seen.insert(k) {
                        out.push(k);
                    }
                });
            }
            from = to;
        }
        out
    }
}

fn percentile(sorted: &[f32], q: f64) -> Option<f32> {
    let last = sorted.len().checked_sub(1)?;
    Some(sorted[(q * last as f64).round() as usize])
}

/// Voxels of `grid` that `labels` (default: any label) leave open.
pub(super) fn open_voxels(
    ws: &Workspace,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    grid: &Grid,
) -> Result<Vec<bool>> {
    let roi = manifest.load_roi(&ws.objects_dir(), grid.bbox)?;
    Ok(roi
        .data
        .par_iter()
        .map(|v| labels.map_or(*v == 0, |ls| !ls.contains(v)))
        .collect())
}

/// Limits a search to openings that `other`, the same place in another revision, does not have.
struct Missing<'a> {
    other: &'a Space<'a>,
    /// Voxels that differ, and their neighbors.
    near: Vec<bool>,
}

impl<'a> Missing<'a> {
    fn from(other: &'a Space<'a>, open: &[bool]) -> Self {
        let grid = other.grid;
        let near = (0..open.len())
            .into_par_iter()
            .map(|i| {
                let differs = |j: usize| open[j] != other.open[j];
                let mut any = differs(i);
                if open[i] && !any {
                    grid.neighbors(i, |_, j| any |= differs(j));
                }
                any
            })
            .collect();
        Self { other, near }
    }

    /// Something in the section itself is closed in the other revision, and with it the way.
    fn accepts(&self, s: &Section, blocked: &[bool]) -> bool {
        let left: Vec<u32> = (s.voxels.iter().copied())
            .filter(|&i| self.other.open[i as usize])
            .collect();
        if left.len() == s.voxels.len() || left.is_empty() {
            return left.is_empty();
        }
        let left = Section { voxels: left, ..*s };
        !self.other.is_opening(&left, blocked)
    }
}

/// Squared distance of every voxel to the nearest solid one, in steps of the finest spacing.
fn clearance(space_open: &[bool], grid: &Grid, spacing: [f64; 3]) -> Vec<f32> {
    let unit = spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let solid: Vec<bool> = space_open.par_iter().map(|o| !o).collect();
    edt_3d_sq(&solid, grid.size, spacing.map(|s| (s / unit) as f32))
}

/// All openings whose roomiest voxel lies in `area`, narrowest first.
fn find_openings(
    space: &Space,
    d2: &[f32],
    area: VoxelBox,
    missing: Option<&Missing>,
    max_vox: f64,
) -> Vec<Opening> {
    let grid = space.grid;

    let candidates: Vec<u32> = (0..space.open.len())
        .into_par_iter()
        .filter(|&i| {
            space.open[i]
                && space.narrow(i)
                && area.contains(grid.voxel(i))
                && missing.is_none_or(|m| m.near[i])
        })
        .map(|i| i as u32)
        .collect();
    let blocked = vec![false; space.open.len()];
    let chunk = (candidates.len() / (rayon::current_num_threads() * 4)).max(4096);
    // Marks for the voxels a search has visited: large, so each thread keeps one.
    let marks = Mutex::new(Vec::new());
    let mut sections: Vec<Section> = candidates
        .par_chunks(chunk)
        .flat_map_iter(|part| {
            let free = marks.lock().unwrap().pop();
            let (mut stamp, mut round) = free.unwrap_or_else(|| (vec![0u32; blocked.len()], 0));
            let mut found = Vec::new();
            for &i in part {
                for normal in NORMALS {
                    round += 1;
                    if let Some(s) = space.section(d2, i as usize, normal, &mut stamp, round)
                        && missing.is_none_or(|m| m.accepts(&s, &blocked))
                        && space.is_opening(&s, &blocked)
                    {
                        found.push(s);
                    }
                }
            }
            marks.lock().unwrap().push((stamp, round));
            found
        })
        .collect();

    // One passage has many cross-sections. Take the smallest and close it: whatever is still an
    // opening then belongs to another passage.
    sections.sort_by(|a, b| (a.voxels.len(), &a.voxels).cmp(&(b.voxels.len(), &b.voxels)));
    let mut closed = blocked;
    let mut kept: Vec<Section> = Vec::new();
    for s in sections {
        if s.voxels.iter().all(|&i| !closed[i as usize]) && space.is_opening(&s, &closed) {
            s.voxels.iter().for_each(|&i| closed[i as usize] = true);
            kept.push(s);
        }
    }
    closed.fill(false);
    let max_d2 = max_vox.powi(2) + 0.01;
    let mut found: Vec<Opening> = kept
        .into_iter()
        .filter_map(|section| {
            let members: HashSet<u32> = section.voxels.iter().copied().collect();
            let sides = [false, true]
                .map(|ahead| space.side(&space.rim(&section, &members, ahead, &closed), &members));
            let (d2, corner_only) = space.way_through(d2, &section, &sides)?;
            (d2 as f64 <= max_d2).then_some(Opening {
                section,
                sides,
                d2,
                corner_only,
            })
        })
        .collect();
    found.sort_by(|a, b| {
        let key = |o: &Opening| (o.d2, o.section.voxels.len());
        (key(a), &a.section.voxels).cmp(&(key(b), &b.section.voxels))
    });
    found
}

/// Drop pairs of openings that lie within two voxels of each other: such an opening only moved.
fn drop_moved(grid: &Grid, closed: &mut Vec<Opening>, opened: &mut Vec<Opening>) {
    let near = |a: &Opening, b: &Opening| {
        a.section.voxels.iter().any(|&i| {
            let p = grid.local(i as usize);
            b.section.voxels.iter().any(|&j| {
                let q = grid.local(j as usize);
                (0..3).all(|k| p[k].abs_diff(q[k]) <= 2)
            })
        })
    };
    closed.retain(|c| match opened.iter().position(|o| near(c, o)) {
        Some(n) => {
            opened.remove(n);
            false
        }
        None => true,
    });
}

/// Small openings of a revision, narrowest first. With `against`, only those that closed or opened
/// since that revision, widest first.
#[allow(clippy::too_many_arguments)]
pub fn scan_openings(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    max_radius_mm: Option<f64>,
    image: Option<&str>,
    against: Option<u64>,
    limit: usize,
) -> Result<ScanResult> {
    let geom = &manifest.geometry;
    let unit = geom.spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let max_radius = max_radius_mm.unwrap_or(2.0 * unit);
    // Spacings are often stored as f32, so 0.4 mm can read as 0.40000001.
    if max_radius.is_nan() || max_radius < 0.999 * unit {
        return Err(MaskctlError::usage(format!(
            "--max-radius-mm must be at least one voxel ({unit:.3} mm)"
        )));
    }
    if let Some(name) = image {
        load_image_meta(ws, name)?;
    }
    let earlier = against.map(|r| ws.manifest(r)).transpose()?;
    if let Some(e) = &earlier
        && e.geometry.dimensions != geom.dimensions
    {
        return Err(MaskctlError::usage(format!(
            "the revisions have different grids ({:?} and {:?})",
            e.geometry.dimensions, geom.dimensions
        )));
    }
    let result = |total: usize, items: Vec<ScanItem>, change: Value| {
        let mut summary = json!({ "max_radius_mm": max_radius, "image": image });
        if let Some(rev) = against {
            summary["against"] = json!(rev);
            summary["changes"] = change;
        }
        ScanResult {
            kind: "openings".into(),
            revision: rev,
            total_found: total,
            returned: items.len(),
            items,
            summary,
        }
    };
    let counts = |closed: usize, opened: usize| json!({ "closed": closed, "opened": opened });
    let area = [Some(manifest), earlier.as_ref()]
        .into_iter()
        .flatten()
        .filter_map(|m| match labels {
            Some(ls) => crate::selection::label_bbox(m, ls),
            None => m.foreground_bbox(),
        })
        .reduce(|a, b| a.union(b))
        .and_then(|b| roi_box.map_or(Some(b), |r| r.intersect(b)));
    let Some(area) = area else {
        return Ok(result(0, Vec::new(), counts(0, 0)));
    };
    let pad = (2.0 * max_radius / unit).ceil() as u32 + 6;
    let bbox = area.padded(pad, geom.dimensions);
    let grid = Grid::new(bbox, true);
    let open = open_voxels(ws, manifest, labels, &grid)?;
    let max_vox = max_radius / unit;
    // The roomiest voxel of a slanted section can be wider than the way through it.
    let max_d2 = ((max_vox + 1.0).powi(2) + 1e-3) as f32;
    let space = |open: Vec<bool>| {
        let d2 = clearance(&open, &grid, geom.spacing);
        let narrow = d2.par_iter().map(|&d| d <= max_d2).collect();
        let grid = &grid;
        (Space { grid, open, narrow }, d2)
    };

    let (space, before, found, change) = match &earlier {
        None => {
            let (now, d2) = space(open);
            let found = find_openings(&now, &d2, area, None, max_vox);
            let all = found.into_iter().map(|o| (None, o)).collect();
            (now, None, all, Value::Null)
        }
        Some(e) => {
            let (before, _) = space(open_voxels(ws, e, labels, &grid)?);
            let (now, d2) = space(open);
            let search = |a: &Space, d2: &[f32], b: &Space| {
                find_openings(a, d2, area, Some(&Missing::from(b, &a.open)), max_vox)
            };
            let mut opened = search(&now, &d2, &before);
            drop(d2);
            let d2 = clearance(&before.open, &grid, geom.spacing);
            let mut closed = search(&before, &d2, &now);
            drop_moved(&grid, &mut closed, &mut opened);
            let change = counts(closed.len(), opened.len());
            let mut all: Vec<_> = closed
                .into_iter()
                .map(|o| (Some("closed"), o))
                .chain(opened.into_iter().map(|o| (Some("opened"), o)))
                .collect();
            all.sort_by_key(|(_, o)| Reverse((o.d2, o.section.voxels.len())));
            (now, Some(before), all, change)
        }
    };

    let total = found.len();
    let mut items = Vec::new();
    for (idx, (what, o)) in found.iter().take(limit).enumerate() {
        let n = idx + 1;
        let s = &o.section;
        // A closed opening only exists in the earlier revision.
        let open = match (&before, what) {
            (Some(before), Some("closed")) => &before.open,
            _ => &space.open,
        };
        let coords: Vec<[u32; 3]> = s.voxels.iter().map(|&i| grid.voxel(i as usize)).collect();
        let name = format!("scan.openings.{n}");
        save_scan_selection(ws, branch, rev, &name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        let radius = (o.d2 as f64).sqrt();
        let mut metrics = json!({
            "radius_mm": radius * unit,
            "radius_vox": radius,
            "corner_only": o.corner_only,
        });
        if let Some(what) = what {
            metrics["change"] = json!(what);
        }
        if let Some(image) = image {
            let vb = bb.padded(SIDE_STEPS as u32 + 1, geom.dimensions);
            let vb = vb.intersect(bbox).unwrap_or(bb);
            let values = sample_image(ws, image, geom, vb)?;
            let local = Grid::new(vb, true);
            let read = |vs: &mut dyn Iterator<Item = u32>| -> Vec<f32> {
                let mut out: Vec<f32> = vs
                    .map(|i| grid.voxel(i as usize))
                    .filter(|&v| vb.contains(v))
                    .map(|v| values[local.index(v)])
                    .filter(|v| !v.is_nan())
                    .collect();
                out.sort_by(f32::total_cmp);
                out
            };
            let inside = read(&mut s.voxels.iter().copied());
            let sides: Vec<Value> = o
                .sides
                .iter()
                .map(|side| json!(percentile(&read(&mut side.iter().copied()), 0.5)))
                .collect();
            let mut wall = HashSet::new();
            for &i in &s.voxels {
                grid.neighbors(i as usize, |_, j| {
                    if !open[j] {
                        wall.insert(j as u32);
                    }
                });
            }
            let wall = read(&mut wall.into_iter());
            metrics["image"] = json!({
                "inside_min": percentile(&inside, 0.0),
                "inside_median": percentile(&inside, 0.5),
                "inside_max": percentile(&inside, 1.0),
                "sides_median": sides,
                "wall_median": percentile(&wall, 0.5),
            });
        }
        items.push(ScanItem {
            n,
            kind: "openings".into(),
            selection: Some(name),
            count: coords.len() as u64,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics,
            next: None,
        });
    }
    Ok(result(total, items, change))
}
