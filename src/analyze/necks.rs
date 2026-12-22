//! Weak attachments: sizeable pieces joined to the rest of their body only through a small neck.
//!
//! Two cheap filters propose pieces: erosion (finds blobs on short necks) and local density (finds
//! thin plates on strands, which erosion would delete). A minimum cut then measures each proposal
//! exactly, so a piece is reported only if cutting no more than the given area frees it.

use std::collections::{HashMap, VecDeque};

use rayon::prelude::*;
use serde_json::json;

use crate::analyze::{ScanItem, ScanResult, coords_stats, save_scan_selection};
use crate::error::Result;
use crate::geometry::VoxelBox;
use crate::math::edt::edt_3d_sq;
use crate::math::topology::connected_components_3d;
use crate::selection::label_bbox;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

/// Flow units per smallest voxel face, so anisotropic face areas stay integers.
const UNIT: f64 = 1000.0;

struct Piece {
    /// Sorted ROI indices.
    voxels: Vec<u32>,
    area_mm2: f64,
    neck_voxels: Vec<u32>,
}

/// Reusable minimum-cut search over the face graph of `fg`.
struct Cutter<'a> {
    fg: &'a [bool],
    size: [usize; 3],
    cap: [i64; 3],
    limit: i64,
    seen: Vec<u32>,
    round: u32,
    came_by: Vec<u8>,
    on_flow: Vec<bool>,
    flow: HashMap<(u32, u8), i64>,
}

impl Cutter<'_> {
    fn neighbor(&self, i: usize, dir: u8) -> Option<usize> {
        let [nx, ny, nz] = self.size;
        let (axis, up) = (usize::from(dir / 2), dir.is_multiple_of(2));
        let pos = [i % nx, i / nx % ny, i / (nx * ny)][axis];
        let stride = [1, nx, nx * ny][axis];
        match up {
            true if pos + 1 < [nx, ny, nz][axis] => Some(i + stride),
            false if pos > 0 => Some(i - stride),
            _ => None,
        }
    }

    /// Unused capacity from `i` to its neighbor `j` in direction `dir`.
    fn residual(&self, i: usize, j: usize, dir: u8) -> i64 {
        let cap = self.cap[usize::from(dir / 2)];
        if !(self.on_flow[i] && self.on_flow[j]) {
            return cap;
        }
        let key = (i.min(j) as u32, dir / 2);
        let f = self.flow.get(&key).copied().unwrap_or(0);
        if dir.is_multiple_of(2) {
            cap - f
        } else {
            cap + f
        }
    }

    /// The part around `source` that a cut of at most `limit` separates from every sink.
    fn cut(&mut self, source: &[u32], is_sink: impl Fn(usize) -> bool) -> Option<(Vec<u32>, i64)> {
        const START: u8 = u8::MAX;
        for (i, _) in self.flow.drain() {
            self.on_flow[i.0 as usize] = false;
            let stride = [1, self.size[0], self.size[0] * self.size[1]][usize::from(i.1)];
            self.on_flow[i.0 as usize + stride] = false;
        }
        let mut total = 0i64;
        loop {
            self.round += 1;
            let mut queue: VecDeque<u32> = source.iter().copied().collect();
            for &i in source {
                self.seen[i as usize] = self.round;
                self.came_by[i as usize] = START;
            }
            let mut reached = Vec::new();
            let mut end = None;
            'search: while let Some(i) = queue.pop_front() {
                reached.push(i);
                let i = i as usize;
                for dir in 0..6u8 {
                    let Some(j) = self.neighbor(i, dir) else {
                        continue;
                    };
                    if !self.fg[j] || self.seen[j] == self.round || self.residual(i, j, dir) <= 0 {
                        continue;
                    }
                    self.seen[j] = self.round;
                    self.came_by[j] = dir;
                    if is_sink(j) {
                        end = Some(j);
                        break 'search;
                    }
                    queue.push_back(j as u32);
                }
            }
            let Some(end) = end else {
                return (total > 0).then_some((reached, total));
            };
            let mut steps = Vec::new();
            let mut j = end;
            while self.came_by[j] != START {
                let dir = self.came_by[j];
                let i = self
                    .neighbor(j, dir ^ 1)
                    .expect("came from inside the grid");
                steps.push((i, j, dir));
                j = i;
            }
            let push = steps
                .iter()
                .map(|&(i, j, dir)| self.residual(i, j, dir))
                .min()
                .unwrap_or(0);
            total += push;
            if total > self.limit {
                return None;
            }
            for (i, j, dir) in steps {
                (self.on_flow[i], self.on_flow[j]) = (true, true);
                let signed = if dir.is_multiple_of(2) { push } else { -push };
                *self.flow.entry((i.min(j) as u32, dir / 2)).or_insert(0) += signed;
            }
        }
    }
}

/// Number of set voxels in the `(2h+1)³` window around every voxel.
fn window_counts(mask: &[bool], size: [usize; 3], h: usize) -> Vec<u16> {
    let mut cur: Vec<u16> = mask.iter().map(|&m| u16::from(m)).collect();
    let plane = size[0] * size[1];
    for axis in 0..3 {
        let (n, stride) = (size[axis], [1, size[0], plane][axis]);
        let prev = cur.clone();
        cur.par_iter_mut().enumerate().for_each(|(i, out)| {
            let p = [i % size[0], i / size[0] % size[1], i / plane][axis];
            let (lo, hi) = (p.saturating_sub(h), (p + h).min(n - 1));
            let base = i - p * stride;
            *out = (lo..=hi).map(|q| prev[base + q * stride]).sum();
        });
    }
    cur
}

#[allow(clippy::too_many_arguments)]
pub fn scan_necks(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    max_area_mm2: Option<f64>,
    min_voxels: usize,
    limit: usize,
) -> Result<ScanResult> {
    let geom = &manifest.geometry;
    let [sx, sy, sz] = geom.spacing;
    let face = [sy * sz, sx * sz, sx * sy];
    let min_face = face.iter().copied().fold(f64::INFINITY, f64::min);
    let max_area = max_area_mm2.unwrap_or(6.0 * min_face);
    let result = |total: usize, items: Vec<ScanItem>| ScanResult {
        kind: "necks".into(),
        revision: rev,
        total_found: total,
        returned: items.len(),
        items,
        summary: json!({
            "max_area_mm2": max_area,
            "voxel_face_mm2": face,
            "min_voxels": min_voxels,
        }),
    };

    let body = match labels {
        Some(ls) => label_bbox(manifest, ls),
        None => manifest.foreground_bbox(),
    };
    let Some(work) = body.and_then(|b| roi_box.map_or(Some(b), |r| r.intersect(b))) else {
        return Ok(result(0, Vec::new()));
    };
    // One extra layer shows where the body continues past the box; it counts as firmly attached.
    let padded = work.padded(1, geom.dimensions);
    let roi = manifest.load_roi(&ws.objects_dir(), padded)?;
    let size = roi.size();
    let fg: Vec<bool> = roi
        .data
        .par_iter()
        .map(|v| labels.map_or(*v != 0, |ls| ls.contains(v)))
        .collect();
    drop(roi);
    let voxel = |i: usize| -> [u32; 3] {
        [
            padded.min[0] + (i % size[0]) as u32,
            padded.min[1] + (i / size[0] % size[1]) as u32,
            padded.min[2] + (i / (size[0] * size[1])) as u32,
        ]
    };
    let outside = |i: usize| !work.contains(voxel(i));
    let (body_id, body_sizes) = connected_components_3d(&fg, size, false);

    let area_vox = max_area / min_face;
    let mut cutter = Cutter {
        fg: &fg,
        size,
        cap: face.map(|f| (f / min_face * UNIT).round() as i64),
        limit: (area_vox * UNIT + 0.5) as i64,
        seen: vec![0; fg.len()],
        round: 0,
        came_by: vec![0; fg.len()],
        on_flow: vec![false; fg.len()],
        flow: HashMap::new(),
    };
    let mut pieces: Vec<Piece> = Vec::new();
    let mut try_cores = |core: Vec<bool>| {
        let (id, sizes) = connected_components_3d(&core, size, false);
        drop(core);
        let smallest = (min_voxels / 8).max(1) as u64;
        let mut members: HashMap<u32, Vec<u32>> = HashMap::new();
        for (i, &c) in id.iter().enumerate() {
            if c != 0 && sizes[c as usize - 1] >= smallest {
                members.entry(c).or_default().push(i as u32);
            }
        }
        let mut order: Vec<u32> = members.keys().copied().collect();
        let rank = |c: u32| (sizes[c as usize - 1], c);
        order.sort_unstable_by_key(|&c| rank(c));
        for c in order {
            let source = &members[&c];
            if source.iter().any(|&i| outside(i as usize)) {
                continue;
            }
            // Anything larger, or anything that leaves the box, is what the piece hangs on.
            let sink = |j: usize| (id[j] != 0 && rank(id[j]) > rank(c)) || outside(j);
            let Some((mut voxels, units)) = cutter.cut(source, sink) else {
                continue;
            };
            let whole = body_sizes[body_id[source[0] as usize] as usize - 1] as usize;
            if voxels.len() < min_voxels || whole - voxels.len() < min_voxels {
                continue;
            }
            voxels.sort_unstable();
            let mut neck_voxels = Vec::new();
            for &i in &voxels {
                let exposed = (0..6).any(|dir| {
                    cutter
                        .neighbor(i as usize, dir)
                        .is_some_and(|j| fg[j] && voxels.binary_search(&(j as u32)).is_err())
                });
                if exposed {
                    neck_voxels.push(i);
                }
            }
            let piece = Piece {
                voxels,
                area_mm2: units as f64 / UNIT * min_face,
                neck_voxels,
            };
            let same = |p: &Piece| {
                let (a, b) = (p.voxels.len(), piece.voxels.len());
                if a.min(b) * 10 < a.max(b) * 8 {
                    return false;
                }
                let shared = piece
                    .voxels
                    .iter()
                    .filter(|v| p.voxels.binary_search(v).is_ok())
                    .count();
                shared * 10 > (a + b - shared) * 8
            };
            match pieces.iter_mut().find(|p| same(p)) {
                Some(p) if piece.area_mm2 < p.area_mm2 => *p = piece,
                Some(_) => {}
                None => pieces.push(piece),
            }
        }
    };

    let solid_distance = {
        let air: Vec<bool> = fg.iter().map(|&f| !f).collect();
        let unit = sx.min(sy).min(sz);
        edt_3d_sq(&air, size, [sx, sy, sz].map(|s| (s / unit) as f32))
    };
    let depth = ((area_vox / std::f64::consts::PI).sqrt() + 0.5).ceil() as u32;
    for t in 1..=depth.clamp(1, 8) {
        let min_d2 = (t * t) as f32 + 0.01;
        let core: Vec<bool> = (0..fg.len())
            .into_par_iter()
            .map(|i| fg[i] && solid_distance[i] > min_d2)
            .collect();
        try_cores(core);
    }
    drop(solid_distance);
    for h in [2usize, 4, 7] {
        let w = (2 * h + 1) as f64;
        // A strand fills about `area × w` of the window, a one-voxel plate `w²`.
        let strand = (area_vox * w).min(0.6 * w * w) as u16;
        let counts = window_counts(&fg, size, h);
        let core: Vec<bool> = (0..fg.len())
            .into_par_iter()
            .map(|i| fg[i] && counts[i] > strand)
            .collect();
        drop(counts);
        try_cores(core);
    }

    // Biggest piece per neck area first.
    pieces.sort_by(|a, b| {
        let weight = |p: &Piece| p.voxels.len() as f64 / p.area_mm2;
        weight(b).total_cmp(&weight(a))
    });
    let total = pieces.len();
    let mut items = Vec::new();
    for (idx, p) in pieces.iter().take(limit).enumerate() {
        let n = idx + 1;
        let name = format!("scan.necks.{n}");
        let coords: Vec<[u32; 3]> = p.voxels.iter().map(|&i| voxel(i as usize)).collect();
        let neck: Vec<[u32; 3]> = p.neck_voxels.iter().map(|&i| voxel(i as usize)).collect();
        save_scan_selection(ws, branch, rev, &name, &coords)?;
        let (bbox, centroid, world_centroid) = coords_stats(&coords, manifest);
        let (neck_box, neck_center, _) = coords_stats(&neck, manifest);
        items.push(ScanItem {
            n,
            kind: "necks".into(),
            count: coords.len() as u64,
            centroid,
            world_centroid,
            bbox,
            metrics: json!({
                "neck_area_mm2": p.area_mm2,
                "neck_center": neck_center,
                "neck_box": neck_box,
                "volume_mm3": coords.len() as f64 * geom.voxel_volume_mm3(),
            }),
            next: Some(format!("maskctl render --selection {name} --auto")),
            selection: Some(name),
        });
    }
    Ok(result(total, items))
}
