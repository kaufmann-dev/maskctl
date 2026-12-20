//! Scan-fusion seamline blending (`blend-seam`) across one or more 3D fusion planes.
//!
//! Eliminates registration steps, lips, and resolution transitions along CBCT/CT fusion
//! boundaries on both exterior and interior bone surfaces while leaving bone outside
//! `±band_mm` untouched.

use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::sdf::{
    attachment_feather_weights, directional_blur_1d, estimate_thickness_3d, gaussian_blur_3d,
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

    // Build a faired field per seam plane (usually 1-2 planes), each combining strong cross-seam
    // directional fairing along the plane normal with gentle isotropic tangential fairing and
    // zero-mean narrow-band bias compensation inside the seam ribbon.
    let sigma_tan_vox = [
        params.sigma_tangent_mm / sp[0],
        params.sigma_tangent_mm / sp[1],
        params.sigma_tangent_mm / sp[2],
    ];
    let band_surface_mm = 2.0 * sp[0].max(sp[1]).max(sp[2]);

    let faired_per_plane: Vec<Vec<f32>> = norm_planes
        .iter()
        .map(|&(orig, nh, mm_per_vox, dir_f, sigma_n_vox)| {
            let mut cur = phi_orig.to_vec();
            for _ in 0..params.iterations.max(1) {
                cur = directional_blur_1d(&cur, dims, dir_f, sigma_n_vox);
                if params.sigma_tangent_mm > 1e-3 {
                    cur = gaussian_blur_3d(&cur, dims, sigma_tan_vox);
                }
            }
            // Zero-mean compensation specifically on surface voxels inside this seam ribbon.
            let (sum_d, cnt_d): (f64, u64) = (0..cur.len())
                .into_par_iter()
                .filter(|&i| active[i] && phi_orig[i].abs() <= band_surface_mm)
                .filter_map(|i| {
                    let z = i / plane_sz;
                    let rem = i % plane_sz;
                    let y = rem / nx;
                    let x = rem % nx;
                    let gp = DVec3::new(
                        f64::from(roi_origin[0] + x as u32),
                        f64::from(roi_origin[1] + y as u32),
                        f64::from(roi_origin[2] + z as u32),
                    );
                    let d_mm = ((gp - orig).dot(nh).abs() * mm_per_vox) as f32;
                    if d_mm <= params.band_mm {
                        Some((f64::from(cur[i] - phi_orig[i]), 1u64))
                    } else {
                        None
                    }
                })
                .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            if cnt_d > 0 {
                let bias = (sum_d / cnt_d as f64) as f32;
                cur.par_iter_mut().for_each(|v| *v -= bias);
            }
            cur
        })
        .collect();

    let feather = attachment_feather_weights(fg_orig, active, dims, params.feather_vox);
    let thick = if params.min_thickness_mm > 0.0 {
        Some(estimate_thickness_3d(
            fg_orig,
            phi_orig,
            dims,
            sp,
            params.min_thickness_mm + 1.5,
        ))
    } else {
        None
    };

    let max_shift = params.max_shift_mm.abs();
    let mut out = phi_orig.to_vec();
    out.par_chunks_mut(plane_sz)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let gz = f64::from(roi_origin[2] + z as u32);
            for y in 0..ny {
                let gy = f64::from(roi_origin[1] + y as u32);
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
                    for (pi, &(orig, nh, mm_per_vox, _, _)) in norm_planes.iter().enumerate() {
                        let d_mm = ((gp - orig).dot(nh).abs() * mm_per_vox) as f32;
                        if d_mm >= params.band_mm {
                            continue;
                        }
                        let t = (d_mm / params.band_mm).clamp(0.0, 1.0);
                        let sw = 0.5 + 0.5 * (std::f32::consts::PI * t).cos();
                        best_w = best_w.max(sw);
                        acc_delta += sw * (faired_per_plane[pi][i] - phi_orig[i]);
                        acc_w += sw;
                    }
                    if acc_w <= 1e-4 {
                        continue;
                    }
                    let mean_delta = acc_delta / acc_w;
                    let mut delta = (mean_delta * best_w * fw).clamp(-max_shift, max_shift);
                    if delta > 0.0
                        && let Some(ref th) = thick
                        && fg_orig[i]
                        && th[i] < params.min_thickness_mm
                    {
                        let keep = (th[i] / params.min_thickness_mm).clamp(0.0, 1.0);
                        delta *= keep * keep;
                    }
                    slice_out[x + nx * y] = phi_orig[i] + delta;
                }
            }
        });
    let _ = nz;
    out
}
