//! Scan-fusion seamline blending (`blend-seam`) across one or more 3D fusion planes.
//!
//! Eliminates registration steps, lips, and resolution transitions along CBCT/CT fusion
//! boundaries on both exterior and interior bone surfaces while leaving bone outside
//! `±band_mm` untouched.

use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::sdf::{
    attachment_feather_weights, directional_blur_1d_banded, gaussian_blur_3d, local_thickness_at,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeamPlane {
    pub origin_voxel: [f64; 3],
    pub normal_voxel: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlendSeamParams {
    pub planes: Vec<SeamPlane>,
    /// Half-width of the blended ribbon perpendicular to each seam plane (mm).
    pub band_mm: f32,
    /// Smoothing sigma perpendicular to the seam plane (mm).
    pub sigma_normal_mm: f32,
    /// Gentle isotropic tangential smoothing sigma (mm).
    pub sigma_tangent_mm: f32,
    pub iterations: usize,
    pub max_shift_mm: f32,
    pub min_thickness_mm: f32,
    pub feather_vox: f32,
}

impl Default for BlendSeamParams {
    fn default() -> Self {
        Self {
            planes: Vec::new(),
            band_mm: 5.0,
            sigma_normal_mm: 3.0,
            sigma_tangent_mm: 1.0,
            iterations: 2,
            max_shift_mm: 1.6,
            min_thickness_mm: 1.2,
            feather_vox: 4.0,
        }
    }
}

/// Blend continuous SDF smoothly across one or more 3D scan-fusion seam planes.
pub fn blend_seam_sdf(
    phi_orig: &[f32],
    fg_orig: &[bool],
    active: &[bool],
    roi_origin: [u32; 3],
    dims: [usize; 3],
    spacing: [f32; 3],
    params: &BlendSeamParams,
) -> Vec<f32> {
    if params.planes.is_empty() || params.band_mm <= 0.0 {
        return phi_orig.to_vec();
    }

    let [nx, ny, nz] = dims;
    let plane_sz = nx * ny;
    let sp = [
        spacing[0].max(1e-4),
        spacing[1].max(1e-4),
        spacing[2].max(1e-4),
    ];

    // Normalize each seam plane and precompute its voxel-space normal & physical scale.
    let norm_planes: Vec<(DVec3, DVec3, f64, [f32; 3], f32)> = params
        .planes
        .iter()
        .filter_map(|p| {
            let n = DVec3::from_array(p.normal_voxel);
            let len = n.length();
            if len < 1e-9 {
                return None;
            }
            let nh = n / len;
            let mm_per_vox = (nh.x * f64::from(sp[0]))
                .hypot((nh.y * f64::from(sp[1])).hypot(nh.z * f64::from(sp[2])))
                .max(1e-4);
            let sigma_n_vox = (params.sigma_normal_mm as f64 / mm_per_vox) as f32;
            Some((
                DVec3::from_array(p.origin_voxel),
                nh,
                mm_per_vox,
                [nh.x as f32, nh.y as f32, nh.z as f32],
                sigma_n_vox,
            ))
        })
        .collect();
    if norm_planes.is_empty() {
        return phi_orig.to_vec();
    }

    // Build a faired sub-field per seam plane cropped tightly to each plane's slab (`band_mm + pad`),
    // avoiding blurring/allocating the entire volume outside the seam ribbon!
    let sigma_tan_vox = [
        params.sigma_tangent_mm / sp[0],
        params.sigma_tangent_mm / sp[1],
        params.sigma_tangent_mm / sp[2],
    ];
    let max_sp = sp[0].max(sp[1]).max(sp[2]);
    let band_surface_mm = 2.0 * max_sp;
    let iters = params.iterations.max(1);

    struct PlaneSubField {
        orig: DVec3,
        nh: DVec3,
        mm_per_vox: f64,
        sub_min: [usize; 3],
        sub_dims: [usize; 3],
        data: Vec<f32>,
    }

    let faired_per_plane: Vec<PlaneSubField> = norm_planes
        .iter()
        .filter_map(|&(orig, nh, mm_per_vox, dir_f, sigma_n_vox)| {
            // Compute exact sub-box inside `dims` that contains the seam ribbon plus blur support.
            let pad_mm = params.band_mm
                + (iters as f32) * (3.0 * params.sigma_normal_mm + 3.0 * params.sigma_tangent_mm)
                + 2.0 * max_sp;
            let mut sub_min = [0usize; 3];
            let mut sub_max = [nx, ny, nz]; // exclusive
            let nh_arr = [nh.x, nh.y, nh.z];
            let orig_arr = [orig.x, orig.y, orig.z];
            // If nearly axis-aligned on axis `a`, tighten that axis to the exact slab around `orig[a]`.
            for a in 0..3 {
                if nh_arr[a].abs() > 0.995 {
                    let center_local = orig_arr[a] - f64::from(roi_origin[a]);
                    let half_vox = (f64::from(pad_mm) / f64::from(sp[a])).ceil();
                    let lo = (center_local - half_vox).floor().max(0.0) as usize;
                    let hi = ((center_local + half_vox).ceil().max(0.0) as usize).min(dims[a]);
                    if lo >= hi {
                        return None;
                    }
                    sub_min[a] = lo;
                    sub_max[a] = hi;
                }
            }
            let sub_dims = [
                sub_max[0] - sub_min[0],
                sub_max[1] - sub_min[1],
                sub_max[2] - sub_min[2],
            ];
            let sub_plane = sub_dims[0] * sub_dims[1];
            let mut cur = vec![0.0f32; sub_plane * sub_dims[2]];
            cur.par_chunks_mut(sub_plane)
                .enumerate()
                .for_each(|(sz_i, slice_dst)| {
                    let gz = sub_min[2] + sz_i;
                    for sy_i in 0..sub_dims[1] {
                        let gy = sub_min[1] + sy_i;
                        let src_row = (sub_min[0]) + nx * (gy + ny * gz);
                        let dst_row = sy_i * sub_dims[0];
                        slice_dst[dst_row..dst_row + sub_dims[0]]
                            .copy_from_slice(&phi_orig[src_row..src_row + sub_dims[0]]);
                    }
                });

            let blur_band = Some(
                2.0 * (3.0 * sigma_n_vox * max_sp + 3.0 * params.sigma_tangent_mm)
                    + params.max_shift_mm.abs()
                    + 4.0 * max_sp,
            );
            for _ in 0..iters {
                cur = directional_blur_1d_banded(&cur, sub_dims, dir_f, sigma_n_vox, blur_band);
                if params.sigma_tangent_mm > 1e-3 {
                    cur = gaussian_blur_3d(&cur, sub_dims, sigma_tan_vox);
                }
            }

            // Zero-mean compensation specifically on surface voxels inside this seam ribbon.
            let (sum_d, cnt_d): (f64, u64) = (0..sub_dims[2])
                .into_par_iter()
                .map(|sz_i| {
                    let z = sub_min[2] + sz_i;
                    let gz = f64::from(roi_origin[2] + z as u32);
                    let mut s = 0.0f64;
                    let mut c = 0u64;
                    for sy_i in 0..sub_dims[1] {
                        let y = sub_min[1] + sy_i;
                        let gy = f64::from(roi_origin[1] + y as u32);
                        for sx_i in 0..sub_dims[0] {
                            let x = sub_min[0] + sx_i;
                            let gi = x + nx * (y + ny * z);
                            if !active[gi] || phi_orig[gi].abs() > band_surface_mm {
                                continue;
                            }
                            let gp = DVec3::new(f64::from(roi_origin[0] + x as u32), gy, gz);
                            let d_mm = ((gp - orig).dot(nh).abs() * mm_per_vox) as f32;
                            if d_mm <= params.band_mm {
                                let si = sx_i + sub_dims[0] * (sy_i + sub_dims[1] * sz_i);
                                s += f64::from(cur[si] - phi_orig[gi]);
                                c += 1;
                            }
                        }
                    }
                    (s, c)
                })
                .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            if cnt_d > 0 {
                let bias = (sum_d / cnt_d as f64) as f32;
                cur.par_iter_mut().for_each(|v| *v -= bias);
            }
            Some(PlaneSubField {
                orig,
                nh,
                mm_per_vox,
                sub_min,
                sub_dims,
                data: cur,
            })
        })
        .collect();

    if faired_per_plane.is_empty() {
        return phi_orig.to_vec();
    }

    let feather = attachment_feather_weights(fg_orig, active, dims, params.feather_vox);
    let max_shift = params.max_shift_mm.abs();
    let thick_max_mm = params.min_thickness_mm + 1.5;

    let mut out = phi_orig.to_vec();
    out.par_chunks_mut(plane_sz)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let gz = f64::from(roi_origin[2] + z as u32);
            // Quick slice-level skip if z is outside every plane's sub_z range.
            let any_z = faired_per_plane
                .iter()
                .any(|pf| z >= pf.sub_min[2] && z < pf.sub_min[2] + pf.sub_dims[2]);
            if !any_z {
                return;
            }
            for y in 0..ny {
                let gy = f64::from(roi_origin[1] + y as u32);
                let any_yz = faired_per_plane.iter().any(|pf| {
                    z >= pf.sub_min[2]
                        && z < pf.sub_min[2] + pf.sub_dims[2]
                        && y >= pf.sub_min[1]
                        && y < pf.sub_min[1] + pf.sub_dims[1]
                });
                if !any_yz {
                    continue;
                }
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    let fw = feather[i];
                    if fw <= 1e-4 {
                        continue;
                    }
                    let gp = DVec3::new(f64::from(roi_origin[0] + x as u32), gy, gz);
                    let mut best_w = 0.0f32;
                    let mut acc_delta = 0.0f32;
                    let mut acc_w = 0.0f32;
                    for pf in &faired_per_plane {
                        if x < pf.sub_min[0]
                            || x >= pf.sub_min[0] + pf.sub_dims[0]
                            || y < pf.sub_min[1]
                            || y >= pf.sub_min[1] + pf.sub_dims[1]
                            || z < pf.sub_min[2]
                            || z >= pf.sub_min[2] + pf.sub_dims[2]
                        {
                            continue;
                        }
                        let d_mm = ((gp - pf.orig).dot(pf.nh).abs() * pf.mm_per_vox) as f32;
                        if d_mm >= params.band_mm {
                            continue;
                        }
                        let t = (d_mm / params.band_mm).clamp(0.0, 1.0);
                        let sw = 0.5 + 0.5 * (std::f32::consts::PI * t).cos();
                        let sx_i = x - pf.sub_min[0];
                        let sy_i = y - pf.sub_min[1];
                        let sz_i = z - pf.sub_min[2];
                        let si = sx_i + pf.sub_dims[0] * (sy_i + pf.sub_dims[1] * sz_i);
                        best_w = best_w.max(sw);
                        acc_delta += sw * (pf.data[si] - phi_orig[i]);
                        acc_w += sw;
                    }
                    if acc_w <= 1e-4 {
                        continue;
                    }
                    let mean_delta = acc_delta / acc_w;
                    let mut delta = (mean_delta * best_w * fw).clamp(-max_shift, max_shift);
                    if delta > 0.0
                        && params.min_thickness_mm > 0.0
                        && fg_orig[i]
                        && phi_orig[i] + delta > -0.5 * max_sp
                    {
                        let th =
                            local_thickness_at(fg_orig, phi_orig, dims, sp, x, y, z, thick_max_mm);
                        if th < params.min_thickness_mm {
                            let keep = (th / params.min_thickness_mm).clamp(0.0, 1.0);
                            delta *= keep * keep;
                        }
                    }
                    slice_out[x + nx * y] = phi_orig[i] + delta;
                }
            }
        });
    out
}
