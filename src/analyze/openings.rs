//! Small openings: holes in walls, channels, and gaps that only meet at an edge or corner.
//!
//! An opening is a planar cross-section of open voxels that is closed off by solid voxels all
//! around, is nowhere wider than the limit, and has open space on both sides. A dent fails the
//! last test: behind the cross-section it ends.

use std::cmp::Reverse;
use std::collections::{HashSet, VecDeque};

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

struct Search<'a> {
    grid: &'a Grid,
    open: &'a [bool],
    d2: &'a [f32],
    max_d2: f32,
}

impl Search<'_> {
    fn narrow(&self, i: usize) -> bool {
        self.d2[i] <= self.max_d2
    }

    fn on_edge(&self, i: usize) -> bool {
        let p = self.grid.local(i);
        (0..3).any(|a| p[a] == 0 || p[a] + 1 == self.grid.size[a])
    }

    /// The closed cross-section around `at`, if `at` is its roomiest voxel. Every cross-section has
    /// exactly one such voxel, so none is found twice.
    fn section(
        &self,
        at: usize,
        normal: [i32; 3],
        stamp: &mut [u32],
        round: u32,
    ) -> Option<Section> {
        let thickness: i32 = normal.iter().map(|n| n.abs()).sum();
        let center = self.grid.local(at);
        let rank = |i: usize| (self.d2[i], Reverse(i));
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
    fn way_through(&self, s: &Section, sides: &[Vec<u32>; 2]) -> Option<(usize, bool)> {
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
                d2[at(i)] = self.d2[i as usize];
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
    let result = |total: usize, items: Vec<ScanItem>| ScanResult {
        kind: "openings".into(),
        revision: rev,
        total_found: total,
        returned: items.len(),
        items,
        summary: json!({ "max_radius_mm": max_radius, "image": image }),
    };
    let body = match labels {
        Some(ls) => crate::selection::label_bbox(manifest, ls),
        None => manifest.foreground_bbox(),
    };
    let Some(area) = body.and_then(|b| roi_box.map_or(Some(b), |r| r.intersect(b))) else {
        return Ok(result(0, Vec::new()));
    };
    let pad = (2.0 * max_radius / unit).ceil() as u32 + 6;
    let bbox = area.padded(pad, geom.dimensions);
    let grid = Grid::new(bbox, true);
    let roi = manifest.load_roi(&ws.objects_dir(), bbox)?;
    let open: Vec<bool> = roi
        .data
        .par_iter()
        .map(|v| labels.map_or(*v == 0, |ls| !ls.contains(v)))
        .collect();
    let solid: Vec<bool> = open.par_iter().map(|o| !o).collect();
    let d2 = edt_3d_sq(&solid, grid.size, geom.spacing.map(|s| (s / unit) as f32));
    drop(solid);
    let search = Search {
        grid: &grid,
        open: &open,
        d2: &d2,
        // The roomiest voxel of a slanted section can be wider than the way through it.
        max_d2: ((max_radius / unit + 1.0).powi(2) + 1e-3) as f32,
    };

    let candidates: Vec<u32> = (0..open.len())
        .into_par_iter()
        .filter(|&i| open[i] && search.narrow(i) && area.contains(grid.voxel(i)))
        .map(|i| i as u32)
        .collect();
    let blocked = vec![false; open.len()];
    let chunk = (candidates.len() / (rayon::current_num_threads() * 4)).max(4096);
    let mut sections: Vec<Section> = candidates
        .par_chunks(chunk)
        .map_init(
            || (vec![0u32; open.len()], 0u32),
            |(stamp, round), part| {
                let mut found = Vec::new();
                for &i in part {
                    for normal in NORMALS {
                        *round += 1;
                        if let Some(s) = search.section(i as usize, normal, stamp, *round)
                            && search.is_opening(&s, &blocked)
                        {
                            found.push(s);
                        }
                    }
                }
                found
            },
        )
        .flatten_iter()
        .collect();

    // One passage has many cross-sections. Take the smallest and close it: whatever is still an
    // opening then belongs to another passage.
    sections.sort_by(|a, b| (a.voxels.len(), &a.voxels).cmp(&(b.voxels.len(), &b.voxels)));
    let mut closed = blocked;
    let mut kept: Vec<Section> = Vec::new();
    for s in sections {
        if s.voxels.iter().all(|&i| !closed[i as usize]) && search.is_opening(&s, &closed) {
            s.voxels.iter().for_each(|&i| closed[i as usize] = true);
            kept.push(s);
        }
    }
    let none_closed = vec![false; open.len()];
    let max_d2 = (max_radius / unit).powi(2) + 0.01;
    let mut found: Vec<_> = kept
        .into_iter()
        .filter_map(|s| {
            let members: HashSet<u32> = s.voxels.iter().copied().collect();
            let sides = [false, true]
                .map(|ahead| search.side(&search.rim(&s, &members, ahead, &none_closed), &members));
            let (d2, corner_only) = search.way_through(&s, &sides)?;
            (d2 as f64 <= max_d2).then_some((d2, corner_only, s, sides))
        })
        .collect();
    found.sort_by(|a, b| {
        (a.0, a.2.voxels.len(), &a.2.voxels).cmp(&(b.0, b.2.voxels.len(), &b.2.voxels))
    });

    let total = found.len();
    let mut items = Vec::new();
    for (idx, (d2, corner_only, s, sides)) in found.iter().take(limit).enumerate() {
        let n = idx + 1;
        let coords: Vec<[u32; 3]> = s.voxels.iter().map(|&i| grid.voxel(i as usize)).collect();
        let name = format!("scan.openings.{n}");
        save_scan_selection(ws, branch, rev, &name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        let radius = (*d2 as f64).sqrt();
        let mut metrics = json!({
            "radius_mm": radius * unit,
            "radius_vox": radius,
            "corner_only": corner_only,
        });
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
            let sides: Vec<Value> = sides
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
    Ok(result(total, items))
}
