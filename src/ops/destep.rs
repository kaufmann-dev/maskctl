//! Feature-preserving, thickness-safe anisotropic SDF stair-step removal (`destep`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::sdf::{
    attachment_feather_weights, directional_blur_1d_banded, estimate_thickness_3d,
    gaussian_blur_3d, mean_curvature_3d,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DestepParams {
    /// Stepping axis (`0=x, 1=y, 2=z`; default `2`).
    pub axis: usize,
    /// Optional arbitrary tilted CT slice normal in voxel space (overrides `axis`).
    #[serde(default)]
    pub normal: Option<[f32; 3]>,
    /// Multi-axis isotropic/balanced stair-step fairing (`--axis auto`, for fused/tilted scans).
    #[serde(default)]
    pub isotropic: bool,
    /// Smoothing sigma along the stepping axis (in voxels).
    pub sigma_axis: f32,
    /// Smoothing sigma along the two orthogonal axes (in voxels).
    pub sigma_ortho: f32,
    /// Number of Taubin shrink-free fairing iterations.
    pub iterations: usize,
    /// Maximum allowed surface shift in mm.
    pub max_shift_mm: f32,
    /// Freeze sharp curved features (teeth, rims, sutures, foramina).
    pub protect_features: bool,
    /// Curvature threshold (`1/mm`) above which features are attenuated.
    pub curvature_limit: f32,
    /// Protect walls thinner than this threshold (mm) from eroding away.
    pub min_thickness_mm: f32,
    /// Cosine feathering width (voxels) near ROI selection boundary.
    pub feather_vox: f32,
    /// Optional linear band ramp `(band_axis, frozen_vox, full_vox)` in global voxel coords.
    pub band: Option<(usize, f32, f32)>,
}

impl Default for DestepParams {
    fn default() -> Self {
        Self {
            axis: 2,
            normal: None,
            isotropic: false,
            sigma_axis: 2.0,
            sigma_ortho: 0.75,
            iterations: 2,
            max_shift_mm: 1.0,
            protect_features: true,
            curvature_limit: 0.45,
            min_thickness_mm: 1.4,
            feather_vox: 4.0,
            band: None,
        }
    }
}

/// Apply anisotropic, feature-preserving, thickness-safe stair-step fairing to a continuous SDF.
pub fn destep_sdf(
    phi_orig: &[f32],
    fg_orig: &[bool],
    active: &[bool],
    roi_origin: [u32; 3],
    dims: [usize; 3],
    spacing: [f32; 3],
    params: &DestepParams,
) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    // 1. Anisotropic (or tilted-normal / multi-axis) SDF fairing along the stepping direction,
    //    followed by zero-mean narrow-band shift compensation to prevent global shrinkage on domes!
    let mut faired = phi_orig.to_vec();
    let max_sp = spacing[0].max(spacing[1]).max(spacing[2]);
    if let Some(n) = params.normal {
        let iso_ortho = [params.sigma_ortho; 3];
        let blur_band = Some(
            2.0 * (3.0 * params.sigma_axis + 3.0 * params.sigma_ortho) * max_sp
                + params.max_shift_mm.abs()
                + 4.0 * max_sp,
        );
        for _ in 0..params.iterations.max(1) {
            faired = directional_blur_1d_banded(&faired, dims, n, params.sigma_axis, blur_band);
            if params.sigma_ortho > 1e-3 {
                faired = gaussian_blur_3d(&faired, dims, iso_ortho);
            }
        }
    } else if params.isotropic {
        let iso = [
            params.sigma_axis * 0.7,
            params.sigma_axis * 0.7,
            params.sigma_axis,
        ];
        for _ in 0..params.iterations.max(1) {
            faired = gaussian_blur_3d(&faired, dims, iso);
        }
    } else {
        let mut sigma_vox = [params.sigma_ortho; 3];
        sigma_vox[params.axis.min(2)] = params.sigma_axis;
        for _ in 0..params.iterations.max(1) {
            faired = gaussian_blur_3d(&faired, dims, sigma_vox);
        }
    }
    let band_mm = 2.0 * spacing[0].max(spacing[1]).max(spacing[2]);
    let (sum_diff, cnt_diff): (f64, u64) = phi_orig
        .par_iter()
        .enumerate()
        .filter(|&(i, &p0)| active[i] && p0.abs() <= band_mm)
        .map(|(i, &p0)| (f64::from(faired[i] - p0), 1u64))
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if cnt_diff > 0 {
        let bias = (sum_diff / cnt_diff as f64) as f32;
        faired.par_iter_mut().for_each(|v| *v -= bias);
    }

    // 2. Optional macro curvature-based feature protection weight in [0, 1].
    //    Evaluate curvature on `faired` (not raw stair-stepped `phi_orig`) so CT terraces do not
    //    masquerade as sharp anatomical features while true orbital rims, cusps, and sutures stay frozen!
    let feat_w = if params.protect_features {
        let h = mean_curvature_3d(
            &faired,
            dims,
            spacing,
            4.0 * spacing[0].max(spacing[1]).max(spacing[2]),
        );
        let inv_h0 = 1.0 / params.curvature_limit.max(0.05);
        let raw_w: Vec<f32> = h
            .par_iter()
            .map(|&curv| {
                let r = curv.abs() * inv_h0;
                (-r * r).exp()
            })
            .collect();
        // Smooth protection mask slightly so protected rims have clean transitions.
        gaussian_blur_3d(&raw_w, dims, [1.2, 1.2, 1.2])
    } else {
        vec![1.0f32; total]
    };

    // 3. Local wall thickness guard.
    let thick = if params.min_thickness_mm > 0.0 {
        Some(estimate_thickness_3d(
            fg_orig,
            phi_orig,
            dims,
            spacing,
            params.min_thickness_mm + 1.5,
        ))
    } else {
        None
    };

    let feather = attachment_feather_weights(fg_orig, active, dims, params.feather_vox);
    let max_shift = params.max_shift_mm.abs();

    let plane = nx * ny;
    let mut out = phi_orig.to_vec();
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let gz = roi_origin[2] as f32 + z as f32;
            for y in 0..ny {
                let gy = roi_origin[1] as f32 + y as f32;
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    let mut w = feather[i] * feat_w[i];
                    if w <= 1e-4 {
                        continue;
                    }
                    if let Some((bax, frozen, full)) = params.band {
                        let gx = roi_origin[0] as f32 + x as f32;
                        let c = [gx, gy, gz][bax.min(2)];
                        let denom = full - frozen;
                        let bw = if denom.abs() < 1e-5 {
                            1.0
                        } else {
                            ((c - frozen) / denom).clamp(0.0, 1.0)
                        };
                        w *= bw;
                    }
                    let mut delta = (faired[i] - phi_orig[i]) * w;
                    delta = delta.clamp(-max_shift, max_shift);
                    // Strictly prevent eroding walls at or below `min_thickness_mm`, ramping smoothly
                    // over a 0.8 mm cushion above the threshold so thin plates never perforate.
                    if delta > 0.0
                        && let Some(ref th) = thick
                        && fg_orig[i]
                        && th[i] < params.min_thickness_mm + 0.8
                    {
                        let keep = ((th[i] - params.min_thickness_mm) / 0.8).clamp(0.0, 1.0);
                        delta *= keep * keep;
                    }
                    slice_out[x + nx * y] = phi_orig[i] + delta;
                }
            }
        });

    out
}
