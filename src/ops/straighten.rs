//! Nasal septum / thin-plate straightening (`straighten`) & Wendland RBF / mirror deformation (`warp`).

use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{MaskctlError, Result};
use crate::math::edt::{edt_3d_sq, sdf_3d};
use crate::math::sdf::sample_trilinear;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StraightenMode {
    /// Thickness-preserving feathered centerline SDF advection onto the target plane.
    Shift,
    /// Synthesize a clean slab of `thickness_mm` centered on the target plane, blended into borders.
    Rebuild,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StraightenParams {
    pub origin_voxel: [f64; 3],
    pub normal_voxel: [f64; 3],
    pub mode: StraightenMode,
    /// `0.0..=1.0` fraction of deviation removed (default `1.0`).
    pub strength: f32,
    /// Smooth border attachment taper (mm) so roof/floor/posterior attachments never tear.
    pub feather_mm: f32,
    /// Wall thickness in mm (used by `Rebuild` mode).
    pub thickness_mm: f32,
    /// Maximum lateral distance from target plane (mm) searched for the wall centerline (avoids turbinates).
    pub search_band_mm: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct StraightenMetrics {
    pub mean_deviation_before_mm: f64,
    pub max_deviation_before_mm: f64,
    pub mean_deviation_after_mm: f64,
    pub max_deviation_after_mm: f64,
    pub columns_straightened: usize,
    pub plane_origin_voxel: [f64; 3],
    pub plane_normal_voxel: [f64; 3],
}

/// Fit the best plane (origin = centroid, normal = smallest-variance PCA eigenvector) to `fg & active`.
pub fn fit_plane_pca(
    fg: &[bool],
    active: &[bool],
    roi_origin: [u32; 3],
    dims: [usize; 3],
) -> Result<([f64; 3], [f64; 3])> {
    let [nx, ny, nz] = dims;
    let mut sum = DVec3::ZERO;
    let mut pts = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if fg[i] && active[i] {
                    let p = DVec3::new(
                        f64::from(roi_origin[0]) + x as f64,
                        f64::from(roi_origin[1]) + y as f64,
                        f64::from(roi_origin[2]) + z as f64,
                    );
                    sum += p;
                    pts.push(p);
                }
            }
        }
    }
    if pts.len() < 3 {
        return Err(MaskctlError::usage(
            "need at least 3 foreground voxels in selection to fit a plane",
        ));
    }
    let mean = sum / pts.len() as f64;
    let mut cov = [[0.0f64; 3]; 3];
    for p in &pts {
        let d = *p - mean;
        let a = d.to_array();
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += a[r] * a[c];
            }
        }
    }
    // Jacobi eigenvalue decomposition of 3x3 symmetric covariance matrix -> smallest eigenvector.
    let normal = smallest_eigenvector_3x3(cov);
    Ok((mean.to_array(), normal.to_array()))
}

pub fn plane_from_3_points(
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Result<([f64; 3], [f64; 3])> {
    let a = DVec3::from_array(p1);
    let b = DVec3::from_array(p2);
    let c = DVec3::from_array(p3);
    let n = (b - a).cross(c - a);
    if n.length_squared() < 1e-10 {
        return Err(MaskctlError::usage(
            "three plane points are collinear; pick non-collinear anchor points",
        ));
    }
    let orig = (a + b + c) / 3.0;
    Ok((orig.to_array(), n.normalize().to_array()))
}

fn plane_basis(normal: DVec3) -> (DVec3, DVec3, DVec3) {
    let w = normal.normalize();
    let ref_v = if w.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let u = ref_v.cross(w).normalize();
    let v = w.cross(u).normalize();
    (u, v, w)
}

/// Straighten a thin curved wall (e.g., nasal septum) onto a target plane inside the ROI SDF!
pub fn straighten_sdf(
    phi_orig: &[f32],
    fg_orig: &[bool],
    active: &[bool],
    roi_origin: [u32; 3],
    dims: [usize; 3],
    spacing: [f32; 3],
    params: &StraightenParams,
) -> (Vec<f32>, StraightenMetrics) {
    let [nx, ny, nz] = dims;
    let plane_orig = DVec3::from_array(params.origin_voxel);
    let (u_hat, v_hat, w_hat) = plane_basis(DVec3::from_array(params.normal_voxel));
    let w_spacing = (w_hat.x * f64::from(spacing[0]))
        .hypot((w_hat.y * f64::from(spacing[1])).hypot(w_hat.z * f64::from(spacing[2])))
        .max(1e-4);
    let search_band_vox = f64::from(params.search_band_mm) / w_spacing;

    // 1. Project all active voxels into (u, v, w) coordinates to determine (u, v) grid bounds.
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if !active[x + nx * (y + ny * z)] {
                    continue;
                }
                let p = DVec3::new(
                    f64::from(roi_origin[0]) + x as f64,
                    f64::from(roi_origin[1]) + y as f64,
                    f64::from(roi_origin[2]) + z as f64,
                ) - plane_orig;
                let u = p.dot(u_hat);
                let v = p.dot(v_hat);
                u_min = u_min.min(u);
                u_max = u_max.max(u);
                v_min = v_min.min(v);
                v_max = v_max.max(v);
            }
        }
    }
    if !u_min.is_finite() {
        return (
            phi_orig.to_vec(),
            StraightenMetrics {
                mean_deviation_before_mm: 0.0,
                max_deviation_before_mm: 0.0,
                mean_deviation_after_mm: 0.0,
                max_deviation_after_mm: 0.0,
                columns_straightened: 0,
                plane_origin_voxel: params.origin_voxel,
                plane_normal_voxel: w_hat.to_array(),
            },
        );
    }

    let gu = ((u_max - u_min).ceil() as usize + 3).max(4);
    let gv = ((v_max - v_min).ceil() as usize + 3).max(4);
    let u0 = u_min - 1.0;
    let v0 = v_min - 1.0;

    // 2. For every (iu, iv) column, collect foreground `(w, voxel_idx)` inside `search_band_vox`
    //    and isolate the contiguous run closest to `w = 0` (rejecting lateral walls/turbinates!).
    let mut col_ws: Vec<Vec<(f64, usize)>> = vec![Vec::new(); gu * gv];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if !active[i] || !fg_orig[i] {
                    continue;
                }
                let p = DVec3::new(
                    f64::from(roi_origin[0]) + x as f64,
                    f64::from(roi_origin[1]) + y as f64,
                    f64::from(roi_origin[2]) + z as f64,
                ) - plane_orig;
                let w = p.dot(w_hat);
                if w.abs() > search_band_vox {
                    continue;
                }
                let iu = (p.dot(u_hat) - u0).round().clamp(0.0, (gu - 1) as f64) as usize;
                let iv = (p.dot(v_hat) - v0).round().clamp(0.0, (gv - 1) as f64) as usize;
                col_ws[iu + gu * iv].push((w, i));
            }
        }
    }

    // Split each column's sorted foreground voxels into 1D contiguous clusters separated by
    // air gaps > 2.2 voxels: `(mid_w, start_idx, end_idx)`.
    let mut col_clusters: Vec<Vec<(f64, usize, usize)>> = vec![Vec::new(); gu * gv];
    let mut center_w = vec![0.0f64; gu * gv];
    let mut valid = vec![false; gu * gv];

    for idx in 0..(gu * gv) {
        let ws = &mut col_ws[idx];
        if ws.is_empty() {
            continue;
        }
        ws.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut start = 0usize;
        let mut best_mid = 0.0f64;
        let mut best_abs = f64::INFINITY;
        while start < ws.len() {
            let mut end = start;
            while end + 1 < ws.len() && ws[end + 1].0 - ws[end].0 <= 2.2 {
                end += 1;
            }
            let mid = 0.5 * (ws[start].0 + ws[end].0);
            col_clusters[idx].push((mid, start, end));
            if mid.abs() < best_abs {
                best_abs = mid.abs();
                best_mid = mid;
            }
            start = end + 1;
        }
        center_w[idx] = best_mid;
        valid[idx] = true;
    }

    // 2b. Spatial continuity pass: compute a 7x7 median reference `ref_w` across neighboring
    //     columns and re-pick the cluster closest to `ref_w` so a severely deviated septum never
    //     jumps onto a nearby lateral turbinate tip!
    let mut ref_w = center_w.clone();
    for iv in 0..gv {
        for iu in 0..gu {
            let k = iu + gu * iv;
            if !valid[k] {
                continue;
            }
            let mut nbs = Vec::with_capacity(49);
            for dv in -3isize..=3 {
                let jv = iv as isize + dv;
                if jv < 0 || jv >= gv as isize {
                    continue;
                }
                for du in -3isize..=3 {
                    let ju = iu as isize + du;
                    if ju < 0 || ju >= gu as isize {
                        continue;
                    }
                    let nk = ju as usize + gu * jv as usize;
                    if valid[nk] {
                        nbs.push(center_w[nk]);
                    }
                }
            }
            if !nbs.is_empty() {
                nbs.sort_by(|a, b| a.total_cmp(b));
                ref_w[k] = nbs[nbs.len() / 2];
            }
        }
    }

    let mut in_septum_wall = vec![false; fg_orig.len()];
    let mut dev_before_sum = 0.0f64;
    let mut dev_before_max = 0.0f64;
    let mut cols_found = 0usize;

    for idx in 0..(gu * gv) {
        if !valid[idx] {
            continue;
        }
        let target_w = ref_w[idx];
        let &(best_mid, s, e) = col_clusters[idx]
            .iter()
            .min_by(|a, b| (a.0 - target_w).abs().total_cmp(&(b.0 - target_w).abs()))
            .unwrap();
        for &(_, vi) in &col_ws[idx][s..=e] {
            in_septum_wall[vi] = true;
        }
        center_w[idx] = best_mid;
        cols_found += 1;
        let mm = best_mid.abs() * w_spacing;
        dev_before_sum += mm;
        dev_before_max = dev_before_max.max(mm);
    }

    // 3. Smoothly filter `center_w(u, v)` gently over 3x3 (filling small gaps without under-correcting peaks).
    let mut smooth_c = vec![0.0f64; gu * gv];
    let mut has_smooth = vec![false; gu * gv];
    let r_smooth = 1isize;
    for iv in 0..gv {
        for iu in 0..gu {
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for dv in -r_smooth..=r_smooth {
                let jv = iv as isize + dv;
                if jv < 0 || jv >= gv as isize {
                    continue;
                }
                for du in -r_smooth..=r_smooth {
                    let ju = iu as isize + du;
                    if ju < 0 || ju >= gu as isize {
                        continue;
                    }
                    let k = ju as usize + gu * jv as usize;
                    if !valid[k] {
                        continue;
                    }
                    let wt = if du == 0 && dv == 0 { 4.0 } else { 1.0 };
                    num += wt * center_w[k];
                    den += wt;
                }
            }
            if den > 1e-6 {
                smooth_c[iu + gu * iv] = num / den;
                has_smooth[iu + gu * iv] = true;
            }
        }
    }

    // 4. Identify ACTUAL roof/floor/posterior bone attachments directly touching `in_septum_wall`
    //    (ignoring disconnected lateral turbinates!) and build an isolated septum SDF (`phi_septum`)
    //    with a 2-voxel collar into those attachments.
    let external_bone: Vec<bool> = fg_orig
        .par_iter()
        .enumerate()
        .map(|(i, &f)| f && !active[i])
        .collect();
    let has_septum = in_septum_wall.iter().any(|&b| b);
    let (phi_septum, attach_dist_sq) = if has_septum {
        let d_sep_sq = edt_3d_sq(&in_septum_wall, dims, [1.0, 1.0, 1.0]);
        let attachment_seed: Vec<bool> = (0..fg_orig.len())
            .into_par_iter()
            .map(|i| external_bone[i] && d_sep_sq[i] <= 4.5)
            .collect();
        let septum_with_roots: Vec<bool> = (0..fg_orig.len())
            .into_par_iter()
            .map(|i| in_septum_wall[i] || attachment_seed[i])
            .collect();
        let phi_s = sdf_3d(&septum_with_roots, dims, spacing);
        let ad2 = if params.feather_mm > 0.0 && attachment_seed.iter().any(|&b| b) {
            Some(edt_3d_sq(&attachment_seed, dims, spacing))
        } else {
            None
        };
        (phi_s, ad2)
    } else {
        (phi_orig.to_vec(), None)
    };

    // 4b. Evaluate attachment taper strictly as a 2D function of `(u, v)` at each column's septum
    //     centerline `(u, v, smooth_c)`! Making `shift_w(u, v)` independent of `w` guarantees
    //     unit Jacobian (`d(src_w)/dw == 1.0`) along the shift axis — mathematically preventing
    //     any wall thickening, stretching, or doubling!
    let mut col_taper = vec![1.0f64; gu * gv];
    if let Some(ref ad2) = attach_dist_sq {
        let mut raw_taper = vec![1.0f64; gu * gv];
        for iv in 0..gv {
            for iu in 0..gu {
                let k = iu + gu * iv;
                if !has_smooth[k] {
                    continue;
                }
                let p_vox = plane_orig
                    + u_hat * (u0 + iu as f64)
                    + v_hat * (v0 + iv as f64)
                    + w_hat * smooth_c[k];
                let lx = (p_vox.x - f64::from(roi_origin[0]))
                    .round()
                    .clamp(0.0, (nx - 1) as f64) as usize;
                let ly = (p_vox.y - f64::from(roi_origin[1]))
                    .round()
                    .clamp(0.0, (ny - 1) as f64) as usize;
                let lz = (p_vox.z - f64::from(roi_origin[2]))
                    .round()
                    .clamp(0.0, (nz - 1) as f64) as usize;
                let d_mm = f64::from(ad2[lx + nx * (ly + ny * lz)].sqrt());
                let t = (d_mm / f64::from(params.feather_mm)).clamp(0.0, 1.0);
                raw_taper[k] = 0.5 - 0.5 * (std::f64::consts::PI * t).cos();
            }
        }
        // Smooth the 2D column taper gently so transitions into roof/floor attachments are silk-smooth.
        for iv in 0..gv {
            for iu in 0..gu {
                let k = iu + gu * iv;
                if !has_smooth[k] {
                    continue;
                }
                let mut num = 0.0;
                let mut den = 0.0;
                for dv in -1isize..=1 {
                    let jv = iv as isize + dv;
                    if jv < 0 || jv >= gv as isize {
                        continue;
                    }
                    for du in -1isize..=1 {
                        let ju = iu as isize + du;
                        if ju < 0 || ju >= gu as isize {
                            continue;
                        }
                        let nk = ju as usize + gu * jv as usize;
                        if !has_smooth[nk] {
                            continue;
                        }
                        let wt = if du == 0 && dv == 0 { 4.0 } else { 1.0 };
                        num += wt * raw_taper[nk];
                        den += wt;
                    }
                }
                if den > 1e-6 {
                    col_taper[k] = num / den;
                }
            }
        }
    }

    // 5. Resample local isolated septum SDF (Shift mode) or blend clean slab (Rebuild mode) in parallel!
    let plane_sz = nx * ny;
    let mut out = phi_orig.to_vec();
    let strength = f64::from(params.strength.clamp(0.0, 1.0));
    let half_thick = 0.5 * params.thickness_mm;

    out.par_chunks_mut(plane_sz)
        .enumerate()
        .for_each(|(z, slice_out)| {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    // Only edit active voxels that are either part of the septum wall or empty air;
                    // leave lateral walls / turbinates (`fg_orig && !in_septum_wall`) untouched!
                    if !active[i] || (fg_orig[i] && !in_septum_wall[i]) {
                        continue;
                    }
                    let p_rel = DVec3::new(
                        f64::from(roi_origin[0]) + x as f64,
                        f64::from(roi_origin[1]) + y as f64,
                        f64::from(roi_origin[2]) + z as f64,
                    ) - plane_orig;
                    let u = p_rel.dot(u_hat);
                    let v = p_rel.dot(v_hat);
                    let w = p_rel.dot(w_hat);

                    let iu = (u - u0).round().clamp(0.0, (gu - 1) as f64) as usize;
                    let iv = (v - v0).round().clamp(0.0, (gv - 1) as f64) as usize;
                    let col_k = iu + gu * iv;
                    if !has_smooth[col_k] {
                        continue;
                    }

                    let taper = col_taper[col_k];
                    if taper <= 1e-4 {
                        continue;
                    }

                    match params.mode {
                        StraightenMode::Shift => {
                            let shift_w = strength * smooth_c[col_k] * taper;
                            let src_x = x as f64 + shift_w * w_hat.x;
                            let src_y = y as f64 + shift_w * w_hat.y;
                            let src_z = z as f64 + shift_w * w_hat.z;
                            slice_out[x + nx * y] = sample_trilinear(
                                &phi_septum,
                                dims,
                                src_x as f32,
                                src_y as f32,
                                src_z as f32,
                            );
                        }
                        StraightenMode::Rebuild => {
                            let slab_phi = (w.abs() * w_spacing) as f32 - half_thick;
                            let w_f = (taper * strength) as f32;
                            slice_out[x + nx * y] = phi_septum[i] * (1.0 - w_f) + slab_phi * w_f;
                        }
                    }
                }
            }
        });

    // 6. Measure post-straighten centerline deviation of the septum wall itself.
    let mut after_cols: Vec<Vec<f64>> = vec![Vec::new(); gu * gv];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if !active[i] || out[i] > 0.0 || (fg_orig[i] && !in_septum_wall[i]) {
                    continue;
                }
                let p = DVec3::new(
                    f64::from(roi_origin[0]) + x as f64,
                    f64::from(roi_origin[1]) + y as f64,
                    f64::from(roi_origin[2]) + z as f64,
                ) - plane_orig;
                let w = p.dot(w_hat);
                if w.abs() > search_band_vox {
                    continue;
                }
                let iu = (p.dot(u_hat) - u0).round().clamp(0.0, (gu - 1) as f64) as usize;
                let iv = (p.dot(v_hat) - v0).round().clamp(0.0, (gv - 1) as f64) as usize;
                after_cols[iu + gu * iv].push(w);
            }
        }
    }
    let mut dev_after_sum = 0.0f64;
    let mut dev_after_max = 0.0f64;
    let mut after_cnt = 0usize;
    for ws in &mut after_cols {
        if ws.is_empty() {
            continue;
        }
        ws.sort_by(|a, b| a.total_cmp(b));
        let mid = 0.5 * (ws[0] + ws[ws.len() - 1]);
        let mm = mid.abs() * w_spacing;
        dev_after_sum += mm;
        dev_after_max = dev_after_max.max(mm);
        after_cnt += 1;
    }

    let metrics = StraightenMetrics {
        mean_deviation_before_mm: dev_before_sum / cols_found.max(1) as f64,
        max_deviation_before_mm: dev_before_max,
        mean_deviation_after_mm: dev_after_sum / after_cnt.max(1) as f64,
        max_deviation_after_mm: dev_after_max,
        columns_straightened: cols_found,
        plane_origin_voxel: params.origin_voxel,
        plane_normal_voxel: w_hat.to_array(),
    };
    (out, metrics)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WarpHandle {
    pub from: [f64; 3],
    pub to: [f64; 3],
    /// Influence radius in voxels.
    pub radius: f64,
}

/// Compactly-supported Wendland C2 RBF displacement warp on a local continuous SDF.
pub fn warp_sdf_rbf(
    phi_orig: &[f32],
    active: &[bool],
    roi_origin: [u32; 3],
    dims: [usize; 3],
    handles: &[WarpHandle],
) -> Vec<f32> {
    let [nx, ny, _nz] = dims;
    let plane = nx * ny;
    let mut out = phi_orig.to_vec();
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let gz = f64::from(roi_origin[2]) + z as f64;
            for y in 0..ny {
                let gy = f64::from(roi_origin[1]) + y as f64;
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if !active[i] {
                        continue;
                    }
                    let gx = f64::from(roi_origin[0]) + x as f64;
                    let p = DVec3::new(gx, gy, gz);
                    let mut disp = DVec3::ZERO;
                    for h in handles {
                        if h.radius <= 0.0 {
                            continue;
                        }
                        let dst_c = DVec3::from_array(h.to);
                        let d_vec = dst_c - DVec3::from_array(h.from);
                        let q = ((p - dst_c).length() / h.radius).clamp(0.0, 1.0);
                        if q < 1.0 {
                            let w = (1.0 - q).powi(4) * (4.0 * q + 1.0);
                            disp += d_vec * w;
                        }
                    }
                    if disp.length_squared() > 1e-8 {
                        let src = DVec3::new(x as f64, y as f64, z as f64) - disp;
                        slice_out[x + nx * y] = sample_trilinear(
                            phi_orig,
                            dims,
                            src.x as f32,
                            src.y as f32,
                            src.z as f32,
                        );
                    }
                }
            }
        });
    out
}

/// Mirror one side of a symmetry plane (`side >= 0` -> onto `< 0`, or vice versa) with smooth blending.
#[allow(clippy::too_many_arguments)]
pub fn mirror_sdf_plane(
    phi_orig: &[f32],
    active: &[bool],
    roi_origin: [u32; 3],
    dims: [usize; 3],
    origin_voxel: [f64; 3],
    normal_voxel: [f64; 3],
    copy_positive_to_negative: bool,
    blend_vox: f64,
) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let orig = DVec3::from_array(origin_voxel);
    let nv = DVec3::from_array(normal_voxel).normalize();
    let mut out = phi_orig.to_vec();
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let gz = f64::from(roi_origin[2]) + z as f64;
            for y in 0..ny {
                let gy = f64::from(roi_origin[1]) + y as f64;
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if !active[i] {
                        continue;
                    }
                    let gx = f64::from(roi_origin[0]) + x as f64;
                    let p = DVec3::new(gx, gy, gz);
                    let d = (p - orig).dot(nv);
                    let is_dest = if copy_positive_to_negative {
                        d < 0.0
                    } else {
                        d > 0.0
                    };
                    if !is_dest {
                        continue;
                    }
                    let r = p - 2.0 * d * nv;
                    let lx = r.x - f64::from(roi_origin[0]);
                    let ly = r.y - f64::from(roi_origin[1]);
                    let lz = r.z - f64::from(roi_origin[2]);
                    if lx < 0.0
                        || ly < 0.0
                        || lz < 0.0
                        || lx >= nx as f64
                        || ly >= ny as f64
                        || lz >= nz as f64
                    {
                        continue;
                    }
                    let mirrored =
                        sample_trilinear(phi_orig, dims, lx as f32, ly as f32, lz as f32);
                    let w = if blend_vox <= 0.5 {
                        1.0
                    } else {
                        (d.abs() / blend_vox).clamp(0.0, 1.0) as f32
                    };
                    slice_out[x + nx * y] = phi_orig[i] * (1.0 - w) + mirrored * w;
                }
            }
        });
    out
}

fn smallest_eigenvector_3x3(mut a: [[f64; 3]; 3]) -> DVec3 {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        for (i, j) in [(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut best = 0usize;
    if a[1][1] < a[best][best] {
        best = 1;
    }
    if a[2][2] < a[best][best] {
        best = 2;
    }
    DVec3::new(v[0][best], v[1][best], v[2][best]).normalize()
}
