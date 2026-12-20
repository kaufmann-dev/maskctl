//! SDF unsharp sharpening + asymmetric cusp/crevice enhancement + morphological crevice deepening.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::edt::edt_3d_sq;
use crate::math::sdf::{attachment_feather_weights, estimate_thickness_3d, gaussian_blur_3d};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SharpenMode {
    Unsharp,
    Crevices,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SharpenParams {
    pub mode: SharpenMode,
    /// Scale of features to sharpen (mm), e.g. `1.2` for tooth cusps & interdental grooves.
    pub radius_mm: f32,
    /// Overall sharpening strength (e.g. `0.8 .. 2.5`).
    pub strength: f32,
    /// Extra inward carving multiplier for concave grooves/interdental valleys (`d > 0`).
    pub crevice_boost: f32,
    /// Extra outward crispening multiplier for convex cusps/incisal edges (`d < 0`).
    pub ridge_boost: f32,
    /// Hard displacement cap in mm.
    pub max_shift_mm: f32,
    /// Protect walls thinner than this threshold (mm) from dissolving.
    pub min_thickness_mm: f32,
    pub feather_vox: f32,
}

impl Default for SharpenParams {
    fn default() -> Self {
        Self {
            mode: SharpenMode::Unsharp,
            radius_mm: 1.2,
            strength: 1.4,
            crevice_boost: 1.4,
            ridge_boost: 1.0,
            max_shift_mm: 0.8,
            min_thickness_mm: 0.8,
            feather_vox: 2.0,
        }
    }
}

pub fn sharpen_sdf(
    phi_orig: &[f32],
    fg_orig: &[bool],
    active: &[bool],
    dims: [usize; 3],
    spacing: [f32; 3],
    params: &SharpenParams,
) -> Vec<f32> {
    let feather = attachment_feather_weights(fg_orig, active, dims, params.feather_vox);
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
    let max_shift = params.max_shift_mm.abs();

    match params.mode {
        SharpenMode::Unsharp => {
            // Band-pass Difference-of-Gaussians (DoG) SDF sharpening with a flat-face dead-zone:
            //   1. `phi_clamped` limits far-field air from overwhelming concave interdental valleys.
            //   2. `phi_fine` (sigma = 0.6 vox) suppresses 1-voxel quantization noise so flat
            //      tooth faces stay silky-smooth (zero salt-and-pepper roughness).
            //   3. `sigma_coarse = 0.5 * radius_mm / spacing` matches the physical feature diameter.
            //   4. `d_raw = phi_fine - phi_coarse`:
            //        - `d_raw > 0`: true concave interdental groove / fissure -> carve deeper!
            //        - `d_raw < d_mean` (< 0): excess convexity (true cusp tip / incisal ridge) -> sharpen outward!
            //        - `d_mean <= d_raw <= 0`: flat or gently curved enamel face -> zero cratering, zero inflation!
            let clamp_band = (2.0 * params.radius_mm).max(spacing[0] * 3.0);
            let phi_clamped: Vec<f32> = phi_orig
                .par_iter()
                .map(|&v| v.clamp(-clamp_band, clamp_band))
                .collect();
            let sigma_fine = [1.1f32, 1.1, 1.1];
            let sigma_coarse = [
                (0.75 * params.radius_mm / spacing[0]).max(2.0),
                (0.75 * params.radius_mm / spacing[1]).max(2.0),
                (0.75 * params.radius_mm / spacing[2]).max(2.0),
            ];
            let phi_fine = gaussian_blur_3d(&phi_clamped, dims, sigma_fine);
            let phi_coarse = gaussian_blur_3d(&phi_clamped, dims, sigma_coarse);

            let min_sp = spacing[0].min(spacing[1]).min(spacing[2]);
            let band_mm = 1.5 * spacing[0].max(spacing[1]).max(spacing[2]);
            let (d_sum, d_cnt): (f64, u64) = phi_orig
                .par_iter()
                .enumerate()
                .filter(|&(i, &p0)| feather[i] > 0.25 && p0.abs() <= band_mm)
                .map(|(i, _)| (f64::from(phi_fine[i] - phi_coarse[i]), 1u64))
                .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            let d_mean = if d_cnt > 0 {
                ((d_sum / d_cnt as f64) as f32).min(0.0)
            } else {
                0.0
            };
            let dead_eps = 0.06 * min_sp;
            const DOG_GAIN: f32 = 1.5;
            phi_orig
                .par_iter()
                .enumerate()
                .map(|(i, &p0)| {
                    let w = feather[i];
                    if w <= 1e-4 {
                        return p0;
                    }
                    let d_raw = phi_fine[i] - phi_coarse[i];
                    let delta_detail = if d_raw > dead_eps {
                        DOG_GAIN * params.strength * params.crevice_boost * (d_raw - dead_eps)
                    } else if d_raw < d_mean - dead_eps {
                        DOG_GAIN
                            * params.strength
                            * params.ridge_boost
                            * (d_raw - (d_mean - dead_eps))
                    } else {
                        0.0
                    };
                    let target = phi_fine[i] + delta_detail;
                    let mut delta = ((target - p0) * w).clamp(-max_shift, max_shift);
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
        SharpenMode::Crevices => {
            // Morphological closing residue `close_r(fg) \ fg` pinpoints concave embrasures & grooves!
            let r = params.radius_mm.max(spacing[0]);
            let r2 = r * r;
            let d_out_sq = edt_3d_sq(fg_orig, dims, spacing);
            let dilated: Vec<bool> = d_out_sq.par_iter().map(|&d| d <= r2).collect();
            let inv_dil: Vec<bool> = dilated.par_iter().map(|&b| !b).collect();
            let d_erode_sq = edt_3d_sq(&inv_dil, dims, spacing);
            let residue: Vec<bool> = d_erode_sq
                .par_iter()
                .enumerate()
                .map(|(i, &d)| d > r2 && !fg_orig[i])
                .collect();
            if !residue.iter().any(|&b| b) {
                return phi_orig.to_vec();
            }
            let d_crev_sq = edt_3d_sq(&residue, dims, spacing);
            let reach = (r * 1.1).max(spacing[0] * 2.0);
            phi_orig
                .par_iter()
                .enumerate()
                .map(|(i, &p0)| {
                    let w = feather[i];
                    if w <= 1e-4 {
                        return p0;
                    }
                    let dc = d_crev_sq[i].sqrt();
                    if dc >= reach {
                        return p0;
                    }
                    let falloff = (1.0 - dc / reach).powi(2);
                    let mut delta = (params.strength * 0.45 * reach * falloff * w).min(max_shift);
                    if let Some(ref th) = thick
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
    }
}
