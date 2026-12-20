//! Two-stage surface-normal-aware (or single-axis) `>1` voxel contour jump repair (`dejump`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::analyze::jumps::{JumpAxis, compute_jump_map};
use crate::math::edt::{edt_3d_sq, sdf_3d};
use crate::math::sdf::{attachment_feather_weights, estimate_thickness_3d, gaussian_blur_3d};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DejumpMode {
    SdfRamp,
    StrictRamp,
}

#[derive(Clone, Debug)]
pub struct DejumpParams {
    pub axis: JumpAxis,
    pub max_step: u32,
    pub max_fixable_jump: f32,
    pub max_shift_mm: f32,
    pub passes: usize,
    pub window_vox: f32,
    pub min_thickness_mm: f32,
    pub feather_vox: f32,
    pub mode: DejumpMode,
}

impl Default for DejumpParams {
    fn default() -> Self {
        Self {
            axis: JumpAxis::Auto,
            max_step: 1,
            max_fixable_jump: 6.5,
            max_shift_mm: 1.2,
            passes: 4,
            window_vox: 2.5,
            min_thickness_mm: 1.0,
            feather_vox: 3.0,
            mode: DejumpMode::SdfRamp,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct DejumpMetrics {
    pub jumps_before: u64,
    pub jumps_after: u64,
    pub worst_jump_before: f32,
    pub worst_jump_after: f32,
    pub passes_run: usize,
}

/// Repair `> max_step` voxel contour jumps inside `active` via localized SDF ramping and optional
/// discrete Lipschitz-1 bevel projection.
pub fn dejump_mask(
    fg_orig: &[bool],
    active: &[bool],
    dims: [usize; 3],
    spacing: [f32; 3],
    params: &DejumpParams,
) -> (Vec<bool>, DejumpMetrics) {
    let min_jump = params.max_step as f32 + 0.5;
    let init_j = compute_jump_map(
        fg_orig,
        dims,
        spacing,
        params.axis,
        min_jump,
        params.max_fixable_jump,
    );
    let (jumps_before, worst_before) = summarize_jumps(&init_j, active, min_jump);
    if jumps_before == 0 {
        return (
            fg_orig.to_vec(),
            DejumpMetrics {
                jumps_before: 0,
                jumps_after: 0,
                worst_jump_before: 0.0,
                worst_jump_after: 0.0,
                passes_run: 0,
            },
        );
    }

    let phi_orig = sdf_3d(fg_orig, dims, spacing);
    let thick_orig = if params.min_thickness_mm > 0.0 {
        Some(estimate_thickness_3d(
            fg_orig,
            &phi_orig,
            dims,
            spacing,
            params.min_thickness_mm + 1.0,
        ))
    } else {
        None
    };
    let feather = attachment_feather_weights(fg_orig, active, dims, params.feather_vox);

    let mut cur_fg = fg_orig.to_vec();
    let mut cur_j = init_j;
    let mut passes_run = 0usize;

    // Stage 1: Iterative localized SDF ramping around flagged jump regions using exact 3D EDT reach!
    let sigma_smooth = match params.axis {
        JumpAxis::Auto => [2.0, 2.0, 2.0],
        JumpAxis::Axis(0) => [2.6, 0.9, 0.9],
        JumpAxis::Axis(1) => [0.9, 2.6, 0.9],
        JumpAxis::Axis(_) => [0.9, 0.9, 2.6],
    };
    let reach = params.window_vox.max(2.5);

    for pass in 0..params.passes.max(1) {
        let (cnt, _) = summarize_jumps(&cur_j, active, min_jump);
        if cnt == 0 {
            break;
        }
        passes_run = pass + 1;

        // Build exact EDT spatial attention mask (`weight == 1.0` directly on jump cliffs,
        // smoothly tapering to `0.0` at distance `reach` voxels).
        let seed_mask: Vec<bool> = cur_j
            .par_iter()
            .enumerate()
            .map(|(i, &j)| active[i] && j >= min_jump)
            .collect();
        let d_jump_sq = edt_3d_sq(&seed_mask, dims, [1.0, 1.0, 1.0]);
        let weight: Vec<f32> = d_jump_sq
            .par_iter()
            .enumerate()
            .map(|(i, &d2)| {
                let d = d2.sqrt();
                if d >= reach {
                    0.0
                } else {
                    let t = (d / reach).clamp(0.0, 1.0);
                    let falloff = 0.5 + 0.5 * (std::f32::consts::PI * t).cos();
                    falloff * feather[i]
                }
            })
            .collect();

        let cur_phi = sdf_3d(&cur_fg, dims, spacing);
        let blurred = gaussian_blur_3d(&cur_phi, dims, sigma_smooth);

        let next_fg: Vec<bool> = (0..cur_fg.len())
            .into_par_iter()
            .map(|i| {
                let w = weight[i];
                if w <= 1e-3 {
                    return cur_fg[i];
                }
                let mut target = cur_phi[i] + w * (blurred[i] - cur_phi[i]);
                let total_delta =
                    (target - phi_orig[i]).clamp(-params.max_shift_mm, params.max_shift_mm);
                // Protect thin walls from eroding away.
                if total_delta > 0.0
                    && let Some(ref th) = thick_orig
                    && fg_orig[i]
                    && th[i] < params.min_thickness_mm
                {
                    return cur_fg[i];
                }
                target = phi_orig[i] + total_delta;
                target <= 0.0
            })
            .collect();

        cur_fg = next_fg;
        cur_j = compute_jump_map(
            &cur_fg,
            dims,
            spacing,
            params.axis,
            min_jump,
            params.max_fixable_jump,
        );
    }

    // Stage 2 (`strict-ramp`): Exact discrete 1-voxel Lipschitz-1 ramp beveling on remaining cliffs!
    if params.mode == DejumpMode::StrictRamp {
        for _ in 0..8 {
            let (cnt, _) = summarize_jumps(&cur_j, active, min_jump);
            if cnt == 0 {
                break;
            }
            let changed = discrete_ramp_pass(
                &mut cur_fg,
                fg_orig,
                &cur_j,
                active,
                &phi_orig,
                thick_orig.as_deref(),
                params.min_thickness_mm,
                dims,
                params.axis,
                min_jump,
                params.max_shift_mm,
            );
            if changed == 0 {
                break;
            }
            passes_run += 1;
            cur_j = compute_jump_map(
                &cur_fg,
                dims,
                spacing,
                params.axis,
                min_jump,
                params.max_fixable_jump,
            );
        }
    }

    let (jumps_after, worst_after) = summarize_jumps(&cur_j, active, min_jump);
    (
        cur_fg,
        DejumpMetrics {
            jumps_before,
            jumps_after,
            worst_jump_before: worst_before,
            worst_jump_after: worst_after,
            passes_run,
        },
    )
}

fn summarize_jumps(jmap: &[f32], active: &[bool], min_jump: f32) -> (u64, f32) {
    let mut cnt = 0u64;
    let mut worst = 0.0f32;
    for (&j, &a) in jmap.iter().zip(active.iter()) {
        if a && j >= min_jump {
            cnt += 1;
            if j > worst {
                worst = j;
            }
        }
    }
    (cnt, worst)
}

/// One pass of discrete Lipschitz-1 beveling: for every flagged `> 1`-voxel overhang/ledge,
/// nudges the boundary inward/outward by 1 voxel (bounded by `max_shift_mm`) to build a 1-voxel ramp.
#[allow(clippy::too_many_arguments)]
fn discrete_ramp_pass(
    fg: &mut [bool],
    fg_orig: &[bool],
    jmap: &[f32],
    active: &[bool],
    phi_orig: &[f32],
    thick_orig: Option<&[f32]>,
    min_thickness_mm: f32,
    dims: [usize; 3],
    axis: JumpAxis,
    min_jump: f32,
    max_shift_mm: f32,
) -> usize {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let mut to_add = Vec::new();
    let mut to_remove = Vec::new();

    // Check slice-wise transitions along the relevant axis(es).
    let axes: Vec<usize> = match axis {
        JumpAxis::Axis(a) => vec![a],
        JumpAxis::Auto => vec![2, 1, 0],
    };

    for &ax in &axes {
        let stride = match ax {
            0 => 1,
            1 => nx,
            _ => plane,
        };
        for z in 1..nz.saturating_sub(1) {
            for y in 1..ny.saturating_sub(1) {
                for x in 1..nx.saturating_sub(1) {
                    let i = x + nx * (y + ny * z);
                    if !active[i] || jmap[i] < min_jump || !fg[i] {
                        continue;
                    }
                    // If voxel `i` protrudes over air on slice `s-1` or `s+1`, either erode `i`
                    // (if mostly surrounded by air in its slice) or fill the adjacent recessed air
                    // neighbor on the neighboring slice if within `max_shift_mm`.
                    for sign in [-1isize, 1isize] {
                        let nb = (i as isize + sign * stride as isize) as usize;
                        if fg[nb] {
                            continue;
                        }
                        // Check if `nb` is adjacent to foreground in its own orthogonal plane (so
                        // filling `nb` steps the contour smoothly by 1 voxel toward `i`).
                        let ortho_support = count_ortho_fg(fg, nb, dims, ax);
                        let thin_protected =
                            thick_orig.is_some_and(|th| fg_orig[i] && th[i] < min_thickness_mm);
                        if ortho_support >= 2 && active[nb] && phi_orig[nb].abs() <= max_shift_mm {
                            to_add.push(nb);
                        } else if !thin_protected
                            && count_ortho_fg(fg, i, dims, ax) <= 2
                            && phi_orig[i].abs() <= max_shift_mm
                        {
                            to_remove.push(i);
                        }
                    }
                }
            }
        }
    }

    let mut changed = 0usize;
    for i in to_add {
        if !fg[i] {
            fg[i] = true;
            changed += 1;
        }
    }
    for i in to_remove {
        if fg[i] {
            fg[i] = false;
            changed += 1;
        }
    }
    changed
}

fn count_ortho_fg(fg: &[bool], i: usize, dims: [usize; 3], ax: usize) -> u8 {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let x = i % nx;
    let y = (i / nx) % ny;
    let z = i / plane;
    let mut c = 0u8;
    if ax != 0 {
        if x > 0 && fg[i - 1] {
            c += 1;
        }
        if x + 1 < nx && fg[i + 1] {
            c += 1;
        }
    }
    if ax != 1 {
        if y > 0 && fg[i - nx] {
            c += 1;
        }
        if y + 1 < ny && fg[i + nx] {
            c += 1;
        }
    }
    if ax != 2 {
        if z > 0 && fg[i - plane] {
            c += 1;
        }
        if z + 1 < nz && fg[i + plane] {
            c += 1;
        }
    }
    c
}
