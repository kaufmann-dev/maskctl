//! Volume-preserving SDF smoothing (`taubin`, `gaussian`, `mean-curvature`, `median`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::sdf::{
    attachment_feather_weights, estimate_thickness_3d, gaussian_blur_3d, mean_curvature_3d,
    taubin_fair_sdf,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SmoothMethod {
    Taubin,
    Gaussian,
    MeanCurvature,
    Median,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SmoothParams {
    pub method: SmoothMethod,
    pub sigma_mm: f32,
    pub iterations: usize,
    pub max_shift_mm: f32,
    pub min_thickness_mm: f32,
    pub feather_vox: f32,
}

impl Default for SmoothParams {
    fn default() -> Self {
        Self {
            method: SmoothMethod::Taubin,
            sigma_mm: 0.8,
            iterations: 3,
            max_shift_mm: 1.0,
            min_thickness_mm: 1.0,
            feather_vox: 3.0,
        }
    }
}

pub fn smooth_sdf(
    phi_orig: &[f32],
    fg_orig: &[bool],
    active: &[bool],
    dims: [usize; 3],
    spacing: [f32; 3],
    params: &SmoothParams,
) -> Vec<f32> {
    let sigma_vox = [
        (params.sigma_mm / spacing[0]).max(0.25),
        (params.sigma_mm / spacing[1]).max(0.25),
        (params.sigma_mm / spacing[2]).max(0.25),
    ];

    let smoothed = match params.method {
        SmoothMethod::Taubin => taubin_fair_sdf(
            phi_orig,
            dims,
            sigma_vox,
            params.iterations.max(1),
            0.5,
            -0.52,
        ),
        SmoothMethod::Gaussian => {
            let mut cur = phi_orig.to_vec();
            for _ in 0..params.iterations.max(1) {
                cur = gaussian_blur_3d(&cur, dims, sigma_vox);
            }
            cur
        }
        SmoothMethod::MeanCurvature => {
            let mut cur = phi_orig.to_vec();
            let min_sp = spacing[0].min(spacing[1]).min(spacing[2]);
            let dt = 0.12 * min_sp * min_sp;
            for _ in 0..params.iterations.max(1) {
                let h = mean_curvature_3d(&cur, dims, spacing, 4.0 * min_sp);
                cur.par_iter_mut().enumerate().for_each(|(i, v)| {
                    *v += dt * h[i];
                });
            }
            cur
        }
        SmoothMethod::Median => {
            let mut cur = phi_orig.to_vec();
            for _ in 0..params.iterations.max(1) {
                cur = median_3x3x3(&cur, dims);
            }
            cur
        }
    };

    let thick = if params.min_thickness_mm > 0.0 {
        Some(estimate_thickness_3d(
            fg_orig,
            phi_orig,
            dims,
            spacing,
            params.min_thickness_mm + 1.0,
        ))
    } else {
        None
    };
    let feather = attachment_feather_weights(fg_orig, active, dims, params.feather_vox);
    let max_shift = params.max_shift_mm.abs();

    phi_orig
        .par_iter()
        .enumerate()
        .map(|(i, &p0)| {
            let w = feather[i];
            if w <= 1e-4 {
                return p0;
            }
            let mut delta = ((smoothed[i] - p0) * w).clamp(-max_shift, max_shift);
            if delta > 0.0
                && let Some(ref th) = thick
                && fg_orig[i]
                && th[i] < params.min_thickness_mm + 0.8
            {
                let keep = ((th[i] - params.min_thickness_mm) / 0.8).clamp(0.0, 1.0);
                delta *= keep * keep;
            }
            p0 + delta
        })
        .collect()
}

fn median_3x3x3(field: &[f32], dims: [usize; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let mut out = vec![0.0f32; plane * nz];
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let mut buf = [0.0f32; 27];
            for y in 0..ny {
                for x in 0..nx {
                    let mut k = 0;
                    for dz in -1isize..=1 {
                        let zz = (z as isize + dz).clamp(0, nz as isize - 1) as usize;
                        for dy in -1isize..=1 {
                            let yy = (y as isize + dy).clamp(0, ny as isize - 1) as usize;
                            for dx in -1isize..=1 {
                                let xx = (x as isize + dx).clamp(0, nx as isize - 1) as usize;
                                buf[k] = field[xx + nx * (yy + ny * zz)];
                                k += 1;
                            }
                        }
                    }
                    buf.select_nth_unstable_by(13, |a, b| a.total_cmp(b));
                    slice_out[x + nx * y] = buf[13];
                }
            }
        });
    out
}
