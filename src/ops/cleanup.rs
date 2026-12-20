//! Topological cleanup (`clean`: drop islands, fill cavities, despeckle, fix pinches) and exact 3D EDT `morph`.

use serde::{Deserialize, Serialize};

use crate::math::edt::edt_3d_sq;
use crate::math::topology::{
    connected_components_3d, detect_spurs_and_pinches, enclosed_cavities_3d,
};

#[derive(Clone, Debug, Default)]
pub struct CleanParams {
    pub drop_islands: bool,
    pub min_voxels: Option<u64>,
    pub keep_largest: Option<usize>,
    pub fill_cavities: bool,
    pub max_cavity_voxels: Option<u64>,
    /// Heal small through-holes/perforations in thin walls via anisotropic pancake closing.
    pub heal_holes: bool,
    pub max_hole_mm: f32,
    /// Optional wall normal axis (`0=x, 1=y, 2=z`); `None` infers the thinnest ROI dimension.
    pub hole_axis: Option<usize>,
    pub despeckle_iters: usize,
    pub fix_pinches: bool,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct CleanMetrics {
    pub islands_dropped: usize,
    pub island_voxels_removed: u64,
    pub cavities_filled: usize,
    pub cavity_voxels_filled: u64,
    pub hole_voxels_healed: u64,
    pub spurs_removed: u64,
    pub pinches_fixed: u64,
}

pub fn clean_mask(
    fg_orig: &[bool],
    active: &[bool],
    dims: [usize; 3],
    spacing: [f32; 3],
    params: &CleanParams,
) -> (Vec<bool>, CleanMetrics) {
    let mut fg = fg_orig.to_vec();
    let mut metrics = CleanMetrics::default();

    if params.drop_islands {
        let (cc, sizes) = connected_components_3d(&fg, dims, false);
        if sizes.len() > 1 {
            let mut order: Vec<(usize, u64)> = sizes.iter().copied().enumerate().collect();
            order.sort_by_key(|a| std::cmp::Reverse(a.1));
            let keep_set: std::collections::HashSet<u32> = if let Some(k) = params.keep_largest {
                order.iter().take(k).map(|(i, _)| (*i + 1) as u32).collect()
            } else {
                let min_v = params.min_voxels.unwrap_or(10);
                order
                    .iter()
                    .enumerate()
                    .filter(|&(rank, &(_, sz))| rank == 0 || sz >= min_v)
                    .map(|(_, &(i, _))| (i + 1) as u32)
                    .collect()
            };
            metrics.islands_dropped = sizes.len().saturating_sub(keep_set.len());
            for i in 0..fg.len() {
                if active[i] && fg[i] && !keep_set.contains(&cc[i]) {
                    fg[i] = false;
                    metrics.island_voxels_removed += 1;
                }
            }
        }
    }

    if params.fill_cavities {
        let cav = enclosed_cavities_3d(&fg, dims);
        let (cc, sizes) = connected_components_3d(&cav, dims, false);
        let max_v = params.max_cavity_voxels.unwrap_or(u64::MAX);
        let fill_ids: std::collections::HashSet<u32> = sizes
            .iter()
            .enumerate()
            .filter(|&(_, &sz)| sz <= max_v)
            .map(|(i, _)| (i + 1) as u32)
            .collect();
        metrics.cavities_filled = fill_ids.len();
        for i in 0..fg.len() {
            if active[i] && cc[i] != 0 && fill_ids.contains(&cc[i]) {
                fg[i] = true;
                metrics.cavity_voxels_filled += 1;
            }
        }
    }

    if params.heal_holes && params.max_hole_mm > 0.0 {
        // Anisotropic pancake morphological closing: bridges small through-holes along the thin
        // wall's two tangent axes (`r_tan = 0.5 * max_hole_mm`) while staying ultra-tight along
        // the wall normal (`r_nrm = 1.6 * spacing[normal_ax]`) so untouched bone never thickens
        // and neighboring parallel walls/turbinates never fuse!
        let n_ax = params.hole_axis.unwrap_or_else(|| {
            if dims[0] <= dims[1] && dims[0] <= dims[2] {
                0
            } else if dims[1] <= dims[2] {
                1
            } else {
                2
            }
        });
        let r_tan = (0.5 * params.max_hole_mm).max(spacing[0].min(spacing[1]).min(spacing[2]));
        let mut r_mm = [r_tan; 3];
        r_mm[n_ax.min(2)] = (1.6 * spacing[n_ax.min(2)]).min(r_tan);
        let scale = [
            spacing[0] / r_mm[0].max(1e-4),
            spacing[1] / r_mm[1].max(1e-4),
            spacing[2] / r_mm[2].max(1e-4),
        ];
        let d_dil_sq = edt_3d_sq(&fg, dims, scale);
        let dilated: Vec<bool> = d_dil_sq.into_iter().map(|d| d <= 1.0 + 1e-4).collect();
        let inv_dil: Vec<bool> = dilated.into_iter().map(|b| !b).collect();
        let d_ero_sq = edt_3d_sq(&inv_dil, dims, scale);
        for i in 0..fg.len() {
            if active[i] && !fg[i] && d_ero_sq[i] > 1.0 + 1e-4 {
                fg[i] = true;
                metrics.hole_voxels_healed += 1;
            }
        }
    }

    for _ in 0..params.despeckle_iters {
        let (spurs, _) = detect_spurs_and_pinches(&fg, dims);
        let mut removed = 0u64;
        for i in spurs {
            if active[i] && fg[i] {
                fg[i] = false;
                removed += 1;
            }
        }
        metrics.spurs_removed += removed;
        if removed == 0 {
            break;
        }
    }

    if params.fix_pinches {
        let [nx, ny, nz] = dims;
        let plane = nx * ny;
        // Resolve 2x2 diagonal checkerboard pinches by filling one adjacent corner inside `active`.
        for _ in 0..3 {
            let mut fixed_now = 0u64;
            let mut fill_pts = Vec::new();
            let mut check = |a: usize, b: usize, c: usize, d: usize| {
                if fg[a] && fg[d] && !fg[b] && !fg[c] && active[b] {
                    fill_pts.push(b);
                } else if !fg[a] && !fg[d] && fg[b] && fg[c] && active[a] {
                    fill_pts.push(a);
                }
            };
            for z in 0..nz {
                for y in 0..ny.saturating_sub(1) {
                    for x in 0..nx.saturating_sub(1) {
                        let a = x + nx * (y + ny * z);
                        check(a, a + 1, a + nx, a + nx + 1);
                    }
                }
            }
            for z in 0..nz.saturating_sub(1) {
                for y in 0..ny {
                    for x in 0..nx.saturating_sub(1) {
                        let a = x + nx * (y + ny * z);
                        check(a, a + 1, a + plane, a + plane + 1);
                    }
                }
            }
            for z in 0..nz.saturating_sub(1) {
                for y in 0..ny.saturating_sub(1) {
                    for x in 0..nx {
                        let a = x + nx * (y + ny * z);
                        check(a, a + nx, a + plane, a + plane + nx);
                    }
                }
            }
            for i in fill_pts {
                if !fg[i] {
                    fg[i] = true;
                    fixed_now += 1;
                }
            }
            metrics.pinches_fixed += fixed_now;
            if fixed_now == 0 {
                break;
            }
        }
    }

    (fg, metrics)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MorphOp {
    Dilate,
    Erode,
    Open,
    Close,
}

/// Exact 3D Euclidean morphology (`dilate`, `erode`, `open`, `close`) via separable EDT.
pub fn morph_mask(
    fg: &[bool],
    dims: [usize; 3],
    spacing: [f32; 3],
    op: MorphOp,
    radius_mm: f32,
) -> Vec<bool> {
    let r2 = radius_mm * radius_mm + 1e-5;
    let dilate = |m: &[bool]| -> Vec<bool> {
        let d2 = edt_3d_sq(m, dims, spacing);
        d2.into_iter().map(|v| v <= r2).collect()
    };
    let erode = |m: &[bool]| -> Vec<bool> {
        let inv: Vec<bool> = m.iter().map(|&b| !b).collect();
        let d2 = edt_3d_sq(&inv, dims, spacing);
        d2.into_iter().map(|v| v > r2).collect()
    };
    match op {
        MorphOp::Dilate => dilate(fg),
        MorphOp::Erode => erode(fg),
        MorphOp::Open => dilate(&erode(fg)),
        MorphOp::Close => erode(&dilate(fg)),
    }
}
