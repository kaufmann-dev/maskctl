//! Exact parallel Felzenszwalb-Huttenlocher 1D/2D/3D Euclidean Distance Transform and sub-voxel SDF.

use rayon::prelude::*;

const INF: f32 = 1.0e20;

/// 1D squared Euclidean distance transform with grid spacing `s`.
/// Computes `out[q] = min_p (f[p] + (s * (q - p))^2)` in O(n).
pub fn edt_1d_sq(f: &[f32], s: f32, out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let s2 = s * s;
    let inv_2s2 = 0.5 / s2;

    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if fq >= INF * 0.5 {
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k];
            let fvk = f[vk];
            if fvk >= INF * 0.5 {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
                continue;
            }
            let vkf = vk as f32;
            let s_val = ((fq - fvk) * inv_2s2 + (qf * qf - vkf * vkf) * 0.5) / (qf - vkf);
            if s_val <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s_val;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut ki = 0usize;
    for (q, dst) in out.iter_mut().enumerate() {
        let qf = q as f32;
        while z[ki + 1] < qf {
            ki += 1;
        }
        let vk = v[ki];
        let fvk = f[vk];
        if fvk >= INF * 0.5 {
            *dst = INF;
        } else {
            let d = (qf - vk as f32) * s;
            *dst = d * d + fvk;
        }
    }
}

/// Exact 2D squared EDT for a binary mask (`w` fastest, `idx = x + w * y`).
/// Returns squared distance to the nearest `true` pixel (`0` where `mask == true`).
pub fn edt_2d_sq(mask: &[bool], w: usize, h: usize, sx: f32, sy: f32) -> Vec<f32> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }
    // Pass 1: along X (each row independent).
    let mut tmp = vec![0.0f32; n];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
        let mut f = vec![0.0f32; w];
        let mut v = vec![0usize; w];
        let mut z = vec![0.0f32; w + 1];
        let row_in = &mask[y * w..(y + 1) * w];
        for x in 0..w {
            f[x] = if row_in[x] { 0.0 } else { INF };
        }
        edt_1d_sq(&f, sx, row_out, &mut v, &mut z);
    });

    // Pass 2: along Y (each column independent).
    let cols: Vec<Vec<f32>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let mut f = vec![0.0f32; h];
            let mut out = vec![0.0f32; h];
            let mut v = vec![0usize; h];
            let mut z = vec![0.0f32; h + 1];
            for y in 0..h {
                f[y] = tmp[x + w * y];
            }
            edt_1d_sq(&f, sy, &mut out, &mut v, &mut z);
            out
        })
        .collect();

    let mut out = vec![0.0f32; n];
    for (x, col) in cols.into_iter().enumerate() {
        for (y, val) in col.into_iter().enumerate() {
            out[x + w * y] = val;
        }
    }
    out
}

/// Exact 3D squared EDT for a binary mask (`x` fastest: `idx = x + nx * (y + ny * z)`).
/// Returns squared physical distance to the nearest `true` voxel (`0` where `mask == true`).
pub fn edt_3d_sq(mask: &[bool], dims: [usize; 3], spacing: [f32; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let total = plane * nz;
    if total == 0 {
        return Vec::new();
    }

    // Pass 1 (X) and Pass 2 (Y) per Z slice in parallel!
    let mut after_xy = vec![0.0f32; total];
    after_xy
        .par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            let slice_in = &mask[z * plane..(z + 1) * plane];
            let mut after_x = vec![0.0f32; plane];
            let mut f_x = vec![0.0f32; nx];
            let mut v_x = vec![0usize; nx];
            let mut z_x = vec![0.0f32; nx + 1];
            for y in 0..ny {
                let row = y * nx;
                for x in 0..nx {
                    f_x[x] = if slice_in[row + x] { 0.0 } else { INF };
                }
                edt_1d_sq(
                    &f_x,
                    spacing[0],
                    &mut after_x[row..row + nx],
                    &mut v_x,
                    &mut z_x,
                );
            }

            let mut f_y = vec![0.0f32; ny];
            let mut out_y = vec![0.0f32; ny];
            let mut v_y = vec![0usize; ny];
            let mut z_y = vec![0.0f32; ny + 1];
            for x in 0..nx {
                for y in 0..ny {
                    f_y[y] = after_x[x + nx * y];
                }
                edt_1d_sq(&f_y, spacing[1], &mut out_y, &mut v_y, &mut z_y);
                for y in 0..ny {
                    slice_out[x + nx * y] = out_y[y];
                }
            }
        });

    // Pass 3 (Z) across all (x, y) columns in parallel per Y row!
    let rows_z: Vec<Vec<f32>> = (0..ny)
        .into_par_iter()
        .map(|y| {
            let mut out_row = vec![0.0f32; nx * nz];
            let mut f_z = vec![0.0f32; nz];
            let mut o_z = vec![0.0f32; nz];
            let mut v_z = vec![0usize; nz];
            let mut z_z = vec![0.0f32; nz + 1];
            for x in 0..nx {
                let xy = x + nx * y;
                for z in 0..nz {
                    f_z[z] = after_xy[xy + z * plane];
                }
                edt_1d_sq(&f_z, spacing[2], &mut o_z, &mut v_z, &mut z_z);
                for z in 0..nz {
                    out_row[x + nx * z] = o_z[z];
                }
            }
            out_row
        })
        .collect();

    let mut out = vec![0.0f32; total];
    out.par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, slice_out)| {
            for (y, row_z) in rows_z.iter().enumerate() {
                let src = &row_z[z * nx..(z + 1) * nx];
                slice_out[y * nx..(y + 1) * nx].copy_from_slice(src);
            }
        });
    out
}

/// Exact sub-voxel Signed Distance Field in physical units (`mm`).
///
/// Negative inside foreground (`mask == true`), positive outside (`mask == false`).
/// Zero crossing sits halfway between adjacent foreground and background voxel centers, so
/// thresholding `phi <= 0.0` reproduces `mask` bit-for-bit identically.
pub fn sdf_3d(mask: &[bool], dims: [usize; 3], spacing: [f32; 3]) -> Vec<f32> {
    let any_true = mask.iter().any(|&b| b);
    let any_false = mask.iter().any(|&b| !b);
    if !any_true {
        return vec![1.0e4; mask.len()];
    }
    if !any_false {
        return vec![-1.0e4; mask.len()];
    }

    let inv_mask: Vec<bool> = mask.iter().map(|&b| !b).collect();
    let (d_out_sq, d_in_sq) = rayon::join(
        || edt_3d_sq(mask, dims, spacing),
        || edt_3d_sq(&inv_mask, dims, spacing),
    );
    let half = 0.5 * spacing[0].min(spacing[1]).min(spacing[2]);
    mask.par_iter()
        .enumerate()
        .map(|(i, &inside)| {
            if inside {
                -(d_in_sq[i].sqrt() - half)
            } else {
                d_out_sq[i].sqrt() - half
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdf_roundtrips_binary_mask_exactly() {
        let dims = [16, 16, 16];
        let mut mask = vec![false; 16 * 16 * 16];
        for z in 4..12 {
            for y in 4..12 {
                for x in 4..12 {
                    mask[x + 16 * (y + 16 * z)] = true;
                }
            }
        }
        let phi = sdf_3d(&mask, dims, [0.4, 0.4, 0.4]);
        for (i, (&m, &p)) in mask.iter().zip(phi.iter()).enumerate() {
            assert_eq!(p <= 0.0, m, "mismatch at {i}: phi={p}");
        }
        // Boundary voxel at (4,8,8) should be -0.2, neighbor (3,8,8) should be +0.2.
        let p_in = phi[4 + 16 * (8 + 16 * 8)];
        let p_out = phi[3 + 16 * (8 + 16 * 8)];
        assert!((p_in + 0.2).abs() < 1e-5, "p_in={p_in}");
        assert!((p_out - 0.2).abs() < 1e-5, "p_out={p_out}");
    }
}
