//! Continuous 3D SDF filtering, curvature, local wall thickness, feathering, and interpolation.

use rayon::prelude::*;

use crate::math::edt::edt_3d_sq;

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    if sigma <= 1e-4 {
        return vec![1.0];
    }
    let radius = (sigma * 3.0).ceil() as isize;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let inv2s2 = 0.5 / (sigma * sigma);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let w = (-(i as f32 * i as f32) * inv2s2).exp();
        k.push(w);
        sum += w;
    }
    for w in &mut k {
        *w /= sum;
    }
    k
}

/// Separable 3D Gaussian blur with anisotropic voxel sigmas `[sx, sy, sz]` and clamped borders.
pub fn gaussian_blur_3d(field: &[f32], dims: [usize; 3], sigma_vox: [f32; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let total = plane * nz;
    if total == 0 {
        return Vec::new();
    }

    let kx = gaussian_kernel_1d(sigma_vox[0]);
    let ky = gaussian_kernel_1d(sigma_vox[1]);
    let kz = gaussian_kernel_1d(sigma_vox[2]);

    // Pass X + Pass Y per Z-slice in parallel.
    let mut tmp_xy = vec![0.0f32; total];
    tmp_xy
        .par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let slice_in = &field[z * plane..(z + 1) * plane];
            let rx = (kx.len() / 2) as isize;
            let ry = (ky.len() / 2) as isize;

            let mut after_x = vec![0.0f32; plane];
            if rx == 0 {
                after_x.copy_from_slice(slice_in);
            } else {
                for y in 0..ny {
                    let row = y * nx;
                    for x in 0..nx {
                        let mut acc = 0.0f32;
                        for (ki, &w) in kx.iter().enumerate() {
                            let xi =
                                (x as isize + ki as isize - rx).clamp(0, nx as isize - 1) as usize;
                            acc += slice_in[row + xi] * w;
                        }
                        after_x[row + x] = acc;
                    }
                }
            }

            if ry == 0 {
                slice_out.copy_from_slice(&after_x);
            } else {
                for y in 0..ny {
                    for x in 0..nx {
                        let mut acc = 0.0f32;
                        for (ki, &w) in ky.iter().enumerate() {
                            let yi =
                                (y as isize + ki as isize - ry).clamp(0, ny as isize - 1) as usize;
                            acc += after_x[x + nx * yi] * w;
                        }
                        slice_out[x + nx * y] = acc;
                    }
                }
            }
        });

    let rz = (kz.len() / 2) as isize;
    if rz == 0 {
        return tmp_xy;
    }

    // Pass Z in parallel per output Z slice.
    let mut out = vec![0.0f32; total];
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            for (ki, &w) in kz.iter().enumerate() {
                let zi = (z as isize + ki as isize - rz).clamp(0, nz as isize - 1) as usize;
                let src = &tmp_xy[zi * plane..(zi + 1) * plane];
                for i in 0..plane {
                    slice_out[i] += src[i] * w;
                }
            }
        });
    out
}

/// Shrink-free Taubin-style iterative fairing on an SDF (alternates smoothing `+lambda` and
/// slight unshrinking `-mu` passes using small Gaussian stencils).
pub fn taubin_fair_sdf(
    phi: &[f32],
    dims: [usize; 3],
    sigma_vox: [f32; 3],
    iterations: usize,
    lambda: f32,
    mu: f32,
) -> Vec<f32> {
    let mut cur = phi.to_vec();
    for _ in 0..iterations {
        let blurred = gaussian_blur_3d(&cur, dims, sigma_vox);
        cur.par_iter_mut().enumerate().for_each(|(i, v)| {
            *v += lambda * (blurred[i] - *v);
        });
        let blurred2 = gaussian_blur_3d(&cur, dims, sigma_vox);
        cur.par_iter_mut().enumerate().for_each(|(i, v)| {
            *v += mu * (blurred2[i] - *v);
        });
    }
    cur
}

/// Compute 3D central-difference normalized gradients `(nx, ny, nz)` of `field`.
pub fn gradient_normals_3d(field: &[f32], dims: [usize; 3], spacing: [f32; 3]) -> Vec<[f32; 3]> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let inv2 = [
        0.5 / spacing[0].max(1e-6),
        0.5 / spacing[1].max(1e-6),
        0.5 / spacing[2].max(1e-6),
    ];
    let mut out = vec![[0.0f32; 3]; plane * nz];
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            for y in 0..ny {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(ny - 1);
                for x in 0..nx {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(nx - 1);
                    let gx =
                        (field[xp + nx * (y + ny * z)] - field[xm + nx * (y + ny * z)]) * inv2[0];
                    let gy =
                        (field[x + nx * (yp + ny * z)] - field[x + nx * (ym + ny * z)]) * inv2[1];
                    let gz =
                        (field[x + nx * (y + ny * zp)] - field[x + nx * (y + ny * zm)]) * inv2[2];
                    let len = (gx * gx + gy * gy + gz * gz).sqrt();
                    slice_out[x + nx * y] = if len > 1e-6 {
                        [gx / len, gy / len, gz / len]
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                }
            }
        });
    out
}

/// Mean curvature `H = 0.5 * div(grad(phi) / |grad(phi)|)` in `1/mm` on the narrow band.
pub fn mean_curvature_3d(
    phi: &[f32],
    dims: [usize; 3],
    spacing: [f32; 3],
    band_mm: f32,
) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let normals = gradient_normals_3d(phi, dims, spacing);
    let inv2 = [
        0.5 / spacing[0].max(1e-6),
        0.5 / spacing[1].max(1e-6),
        0.5 / spacing[2].max(1e-6),
    ];
    let mut out = vec![0.0f32; plane * nz];
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let zm = z.saturating_sub(1);
            let zp = (z + 1).min(nz - 1);
            for y in 0..ny {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(ny - 1);
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if phi[i].abs() > band_mm {
                        continue;
                    }
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(nx - 1);
                    let dnx = (normals[xp + nx * (y + ny * z)][0]
                        - normals[xm + nx * (y + ny * z)][0])
                        * inv2[0];
                    let dny = (normals[x + nx * (yp + ny * z)][1]
                        - normals[x + nx * (ym + ny * z)][1])
                        * inv2[1];
                    let dnz = (normals[x + nx * (y + ny * zp)][2]
                        - normals[x + nx * (y + ny * zm)][2])
                        * inv2[2];
                    slice_out[x + nx * y] = 0.5 * (dnx + dny + dnz);
                }
            }
        });
    out
}

/// Estimate local wall thickness in `mm` for every foreground voxel via inward ray marching along
/// the smoothed SDF normal (bounded by `max_mm`), giving accurate thickness even on 1-2 voxel walls.
pub fn estimate_thickness_3d(
    mask: &[bool],
    phi: &[f32],
    dims: [usize; 3],
    spacing: [f32; 3],
    max_mm: f32,
) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let smooth_phi = gaussian_blur_3d(phi, dims, [1.0, 1.0, 1.0]);
    let normals = gradient_normals_3d(&smooth_phi, dims, spacing);
    let min_sp = spacing[0].min(spacing[1]).min(spacing[2]).max(1e-4);
    let step_mm = 0.5 * min_sp;
    let max_steps = (max_mm / step_mm).ceil() as usize;

    let mut out = vec![0.0f32; plane * nz];
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if !mask[i] {
                        continue;
                    }
                    let n = normals[i];
                    let nlen = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    if nlen < 0.1 {
                        // Deep interior far from surface: use 2 * |phi| clamped by max_mm.
                        slice_out[x + nx * y] = (-2.0 * phi[i]).clamp(min_sp, max_mm);
                        continue;
                    }
                    // March both along +n and -n inside foreground to measure total wall span.
                    let march = |sign: f32| -> f32 {
                        let dx = sign * n[0] * step_mm / spacing[0];
                        let dy = sign * n[1] * step_mm / spacing[1];
                        let dz = sign * n[2] * step_mm / spacing[2];
                        let mut fx = x as f32;
                        let mut fy = y as f32;
                        let mut fz = z as f32;
                        for s in 1..=max_steps {
                            fx += dx;
                            fy += dy;
                            fz += dz;
                            let ix = fx.round() as isize;
                            let iy = fy.round() as isize;
                            let iz = fz.round() as isize;
                            if ix < 0
                                || iy < 0
                                || iz < 0
                                || ix >= nx as isize
                                || iy >= ny as isize
                                || iz >= nz as isize
                            {
                                return s as f32 * step_mm;
                            }
                            if !mask[ix as usize + nx * (iy as usize + ny * iz as usize)] {
                                return (s as f32 - 0.5).max(0.5) * step_mm;
                            }
                        }
                        max_mm
                    };
                    let d_pos = march(1.0);
                    let d_neg = march(-1.0);
                    slice_out[x + nx * y] = (d_pos + d_neg).clamp(min_sp, max_mm);
                }
            }
        });
    out
}

/// Smooth cosine feather weight `w in [0, 1]` for SDF editing:
/// - `0.0` outside `write_active`
/// - Inside `write_active`, ramps smoothly from `0.0` to `1.0` over `feather_vox` voxels
///   away from untouched foreground voxels of the target label (`fg_orig && !write_active`)
/// - If there are no untouched foreground voxels (e.g., an entire isolated label), returns `1.0`
///   everywhere inside `write_active` so foreground-background boundaries get full editing strength.
pub fn attachment_feather_weights(
    fg_orig: &[bool],
    write_active: &[bool],
    dims: [usize; 3],
    feather_vox: f32,
) -> Vec<f32> {
    if feather_vox <= 0.5 {
        return write_active
            .iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect();
    }
    let external_fg: Vec<bool> = fg_orig
        .par_iter()
        .enumerate()
        .map(|(i, &f)| f && !write_active[i])
        .collect();
    if !external_fg.iter().any(|&b| b) {
        return write_active
            .iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect();
    }
    let dist_sq = edt_3d_sq(&external_fg, dims, [1.0, 1.0, 1.0]);
    write_active
        .par_iter()
        .enumerate()
        .map(|(i, &is_in)| {
            if !is_in {
                0.0
            } else {
                let t = (dist_sq[i].sqrt() / feather_vox).clamp(0.0, 1.0);
                0.5 - 0.5 * (std::f32::consts::PI * t).cos()
            }
        })
        .collect()
}

/// Trilinear sample of a 3D `f32` field at continuous voxel coordinates `(x, y, z)` (clamped).
#[inline]
pub fn sample_trilinear(field: &[f32], dims: [usize; 3], x: f32, y: f32, z: f32) -> f32 {
    let [nx, ny, nz] = dims;
    let cx = x.clamp(0.0, (nx - 1) as f32);
    let cy = y.clamp(0.0, (ny - 1) as f32);
    let cz = z.clamp(0.0, (nz - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let z0 = cz.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let fz = cz - z0 as f32;

    let at = |ix: usize, iy: usize, iz: usize| field[ix + nx * (iy + ny * iz)];
    let c000 = at(x0, y0, z0);
    let c100 = at(x1, y0, z0);
    let c010 = at(x0, y1, z0);
    let c110 = at(x1, y1, z0);
    let c001 = at(x0, y0, z1);
    let c101 = at(x1, y0, z1);
    let c011 = at(x0, y1, z1);
    let c111 = at(x1, y1, z1);

    let c00 = c000 + fx * (c100 - c000);
    let c10 = c010 + fx * (c110 - c010);
    let c01 = c001 + fx * (c101 - c001);
    let c11 = c011 + fx * (c111 - c011);

    let c0 = c00 + fy * (c10 - c00);
    let c1 = c01 + fy * (c11 - c01);
    c0 + fz * (c1 - c0)
}

/// Estimate local wall thickness in `mm` at a single foreground voxel `(x, y, z)` by marching
/// along `±∇phi` up to `max_mm`. Used by narrow-band operators (`blend-seam`) to avoid
/// computing full-volume thickness fields when only a small ribbon is modified.
#[allow(clippy::too_many_arguments)]
pub fn local_thickness_at(
    mask: &[bool],
    phi: &[f32],
    dims: [usize; 3],
    spacing: [f32; 3],
    x: usize,
    y: usize,
    z: usize,
    max_mm: f32,
) -> f32 {
    let [nx, ny, nz] = dims;
    let i = x + nx * (y + ny * z);
    if !mask[i] {
        return 0.0;
    }
    let min_sp = spacing[0].min(spacing[1]).min(spacing[2]).max(1e-4);
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(nx - 1);
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(ny - 1);
    let zm = z.saturating_sub(1);
    let zp = (z + 1).min(nz - 1);
    let gx =
        (phi[xp + nx * (y + ny * z)] - phi[xm + nx * (y + ny * z)]) / (2.0 * spacing[0].max(1e-6));
    let gy =
        (phi[x + nx * (yp + ny * z)] - phi[x + nx * (ym + ny * z)]) / (2.0 * spacing[1].max(1e-6));
    let gz =
        (phi[x + nx * (y + ny * zp)] - phi[x + nx * (y + ny * zm)]) / (2.0 * spacing[2].max(1e-6));
    let len = (gx * gx + gy * gy + gz * gz).sqrt();
    if len < 0.1 {
        return (-2.0 * phi[i]).clamp(min_sp, max_mm);
    }
    let n = [gx / len, gy / len, gz / len];
    let step_mm = 0.5 * min_sp;
    let max_steps = (max_mm / step_mm).ceil() as usize;
    let march = |sign: f32| -> f32 {
        let dx = sign * n[0] * step_mm / spacing[0];
        let dy = sign * n[1] * step_mm / spacing[1];
        let dz = sign * n[2] * step_mm / spacing[2];
        let mut fx = x as f32;
        let mut fy = y as f32;
        let mut fz = z as f32;
        for s in 1..=max_steps {
            fx += dx;
            fy += dy;
            fz += dz;
            let ix = fx.round() as isize;
            let iy = fy.round() as isize;
            let iz = fz.round() as isize;
            if ix < 0
                || iy < 0
                || iz < 0
                || ix >= nx as isize
                || iy >= ny as isize
                || iz >= nz as isize
            {
                return s as f32 * step_mm;
            }
            if !mask[ix as usize + nx * (iy as usize + ny * iz as usize)] {
                return (s as f32 - 0.5).max(0.5) * step_mm;
            }
        }
        max_mm
    };
    (march(1.0) + march(-1.0)).clamp(min_sp, max_mm)
}

/// 1D Gaussian blur along an arbitrary unit voxel-space direction `dir_vox` via trilinear sampling.
/// Used for tilted slice stair-step removal (`destep --normal`) and oblique `blend-seam`.
pub fn directional_blur_1d(
    field: &[f32],
    dims: [usize; 3],
    dir_vox: [f32; 3],
    sigma_vox: f32,
) -> Vec<f32> {
    directional_blur_1d_banded(field, dims, dir_vox, sigma_vox, None)
}

/// Narrow-band variant of `directional_blur_1d`: skips trilinear resampling at voxels whose
/// `|field[i]| > band_limit` (far from any zero-crossing), dramatically accelerating oblique
/// SDF fairing on large volumes with zero change near the surface.
pub fn directional_blur_1d_banded(
    field: &[f32],
    dims: [usize; 3],
    dir_vox: [f32; 3],
    sigma_vox: f32,
    band_limit: Option<f32>,
) -> Vec<f32> {
    if sigma_vox <= 1e-4 {
        return field.to_vec();
    }
    let len = (dir_vox[0] * dir_vox[0] + dir_vox[1] * dir_vox[1] + dir_vox[2] * dir_vox[2]).sqrt();
    if len <= 1e-6 {
        return field.to_vec();
    }
    let d = [dir_vox[0] / len, dir_vox[1] / len, dir_vox[2] / len];
    // Fast exact path when axis-aligned.
    if d[0].abs() > 0.999 {
        return gaussian_blur_3d(field, dims, [sigma_vox, 0.0, 0.0]);
    }
    if d[1].abs() > 0.999 {
        return gaussian_blur_3d(field, dims, [0.0, sigma_vox, 0.0]);
    }
    if d[2].abs() > 0.999 {
        return gaussian_blur_3d(field, dims, [0.0, 0.0, sigma_vox]);
    }

    let kernel = gaussian_kernel_1d(sigma_vox);
    let radius = (kernel.len() / 2) as isize;
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let mut out = vec![0.0f32; plane * nz];
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let fz = z as f32;
            let z_off = z * plane;
            for y in 0..ny {
                let fy = y as f32;
                let row = y * nx;
                for x in 0..nx {
                    let v0 = field[z_off + row + x];
                    if let Some(lim) = band_limit
                        && v0.abs() > lim
                    {
                        slice_out[row + x] = v0;
                        continue;
                    }
                    let fx = x as f32;
                    let mut acc = 0.0f32;
                    for (ki, &w) in kernel.iter().enumerate() {
                        let s = (ki as isize - radius) as f32;
                        acc += w * sample_trilinear(
                            field,
                            dims,
                            fx + s * d[0],
                            fy + s * d[1],
                            fz + s * d[2],
                        );
                    }
                    slice_out[row + x] = acc;
                }
            }
        });
    out
}
