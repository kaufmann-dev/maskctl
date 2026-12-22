//! Surface-normal-aware `>1` voxel contour jump detector & slice stair-step terrace detector.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde_json::json;

use crate::analyze::{ScanItem, ScanResult, coords_stats, save_scan_selection};
use crate::error::Result;
use crate::geometry::VoxelBox;
use crate::math::edt::{edt_2d_sq, sdf_3d};
use crate::math::sdf::{gaussian_blur_3d, gradient_normals_3d};
use crate::math::topology::connected_components_3d;
use crate::selection::label_bbox;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::Workspace;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpAxis {
    Auto,
    Axis(usize),
}

/// Compute per-voxel jump magnitude (`0.0` if no jump, otherwise lateral/height jump in voxels)
/// inside a boolean foreground mask `fg` of size `dims`.
///
/// - `JumpAxis::Auto`: classifies each surface voxel by its dominant smoothed normal axis
///   `n_dom = argmax(|nx|, |ny|, |nz|)` and measures step height along `n_dom` between adjacent
///   tangent neighbors belonging to the same surface sheet. Zero false positives on shallow dome tops!
/// - `JumpAxis::Axis(a)`: computes exact 2D EDT lateral shift between adjacent slices `s` and `s+1`
///   along axis `a`.
pub fn compute_jump_map(
    fg: &[bool],
    dims: [usize; 3],
    spacing: [f32; 3],
    axis: JumpAxis,
    min_jump: f32,
    max_jump: f32,
) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    if total == 0 {
        return Vec::new();
    }
    match axis {
        JumpAxis::Auto => compute_normal_aware_jumps(fg, dims, spacing, min_jump, max_jump),
        JumpAxis::Axis(a) => compute_slice_axis_jumps(fg, dims, a, min_jump, max_jump),
    }
}

fn compute_normal_aware_jumps(
    fg: &[bool],
    dims: [usize; 3],
    spacing: [f32; 3],
    min_jump: f32,
    max_jump: f32,
) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let total = plane * nz;

    // Identify 6-connected foreground surface voxels.
    let mut is_surf = vec![false; total];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if !fg[i] {
                    continue;
                }
                let boundary = (x > 0 && !fg[i - 1])
                    || (x + 1 < nx && !fg[i + 1])
                    || (y > 0 && !fg[i - nx])
                    || (y + 1 < ny && !fg[i + nx])
                    || (z > 0 && !fg[i - plane])
                    || (z + 1 < nz && !fg[i + plane]);
                is_surf[i] = boundary;
            }
        }
    }

    let phi = sdf_3d(fg, dims, spacing);
    let smooth = gaussian_blur_3d(&phi, dims, [1.5, 1.5, 1.5]);
    let normals = gradient_normals_3d(&smooth, dims, spacing);

    let search = (max_jump.ceil() as isize).clamp(2, 10);
    let mut jumps = vec![0.0f32; total];

    // Check every surface voxel in parallel.
    jumps
        .par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, out_slice)| {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    if !is_surf[i] {
                        continue;
                    }
                    let n = normals[i];
                    let ax = n[0].abs();
                    let ay = n[1].abs();
                    let az = n[2].abs();
                    if ax + ay + az < 0.1 {
                        continue;
                    }
                    let (dom, sgn): (usize, isize) = if ax >= ay && ax >= az {
                        (0, if n[0] >= 0.0 { 1 } else { -1 })
                    } else if ay >= ax && ay >= az {
                        (1, if n[1] >= 0.0 { 1 } else { -1 })
                    } else {
                        (2, if n[2] >= 0.0 { 1 } else { -1 })
                    };

                    // Verify this voxel is actually exposed in the `sgn` direction along `dom`.
                    let coord = [x as isize, y as isize, z as isize];
                    let mut out_c = coord;
                    out_c[dom] += sgn;
                    if out_c[dom] < 0 || out_c[dom] >= dims[dom] as isize {
                        continue;
                    }
                    let out_i =
                        out_c[0] as usize + nx * (out_c[1] as usize + ny * out_c[2] as usize);
                    if fg[out_i] {
                        continue;
                    }

                    // Look at the 4 tangent neighbors perpendicular to `dom` and measure the local
                    // step along `dom` where the same-side surface transition occurs!
                    let tangents = match dom {
                        0 => [1usize, 2usize],
                        1 => [0usize, 2usize],
                        _ => [0usize, 1usize],
                    };
                    let mut worst = 0.0f32;
                    for &t_ax in &tangents {
                        for dir in [-1isize, 1isize] {
                            let mut nb = coord;
                            nb[t_ax] += dir;
                            if nb[t_ax] < 0 || nb[t_ax] >= dims[t_ax] as isize {
                                continue;
                            }
                            // Find closest matching foreground->air transition along `dom` in this
                            // neighbor column within `[-search..=search]`.
                            let mut found_delta: Option<isize> = None;
                            for delta in 0..=search {
                                for step in if delta == 0 {
                                    [0isize, 0isize]
                                } else {
                                    [delta, -delta]
                                } {
                                    let h = nb[dom] + step;
                                    let h_out = h + sgn;
                                    if h < 0
                                        || h >= dims[dom] as isize
                                        || h_out < 0
                                        || h_out >= dims[dom] as isize
                                    {
                                        continue;
                                    }
                                    let mut p_in = nb;
                                    p_in[dom] = h;
                                    let mut p_out = nb;
                                    p_out[dom] = h_out;
                                    let i_in = p_in[0] as usize
                                        + nx * (p_in[1] as usize + ny * p_in[2] as usize);
                                    let i_out = p_out[0] as usize
                                        + nx * (p_out[1] as usize + ny * p_out[2] as usize);
                                    if fg[i_in] && !fg[i_out] {
                                        found_delta = Some(delta);
                                        break;
                                    }
                                }
                                if found_delta.is_some() {
                                    break;
                                }
                            }
                            if let Some(d) = found_delta {
                                let df = d as f32;
                                if df >= min_jump && df <= max_jump {
                                    worst = worst.max(df);
                                }
                            }
                        }
                    }
                    out_slice[x + nx * y] = worst;
                }
            }
        });

    jumps
}

fn compute_slice_axis_jumps(
    fg: &[bool],
    dims: [usize; 3],
    axis: usize,
    min_jump: f32,
    max_jump: f32,
) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let n_slices = dims[axis];
    let (w, h) = match axis {
        0 => (ny, nz),
        1 => (nx, nz),
        _ => (nx, ny),
    };
    let get_slice = |s: usize| -> Vec<bool> {
        let mut sl = vec![false; w * h];
        match axis {
            0 => {
                for z in 0..nz {
                    for y in 0..ny {
                        sl[y + ny * z] = fg[s + nx * (y + ny * z)];
                    }
                }
            }
            1 => {
                for z in 0..nz {
                    for x in 0..nx {
                        sl[x + nx * z] = fg[x + nx * (s + ny * z)];
                    }
                }
            }
            _ => {
                let off = s * nx * ny;
                sl.copy_from_slice(&fg[off..off + nx * ny]);
            }
        }
        sl
    };

    let pair_hits: Vec<Vec<(usize, usize, usize, f32)>> = (0..n_slices.saturating_sub(1))
        .into_par_iter()
        .map(|s| {
            let a = get_slice(s);
            let b = get_slice(s + 1);
            let a_any = a.iter().any(|&v| v);
            let b_any = b.iter().any(|&v| v);
            if !a_any || !b_any {
                return Vec::new();
            }
            let mut has_diff = false;
            for i in 0..a.len() {
                if a[i] != b[i] {
                    has_diff = true;
                    break;
                }
            }
            if !has_diff {
                return Vec::new();
            }
            let da = edt_2d_sq(&a, w, h, 1.0, 1.0);
            let db = edt_2d_sq(&b, w, h, 1.0, 1.0);
            let mut hits = Vec::new();
            for v in 0..h {
                for u in 0..w {
                    let k = u + w * v;
                    if b[k] && !a[k] {
                        let d = da[k].sqrt();
                        if d >= min_jump && d <= max_jump {
                            hits.push((s + 1, u, v, d));
                        }
                    } else if a[k] && !b[k] {
                        let d = db[k].sqrt();
                        if d >= min_jump && d <= max_jump {
                            hits.push((s, u, v, d));
                        }
                    }
                }
            }
            hits
        })
        .collect();

    let mut out = vec![0.0f32; nx * ny * nz];
    for hits in pair_hits {
        for (s, u, v, d) in hits {
            let idx = match axis {
                0 => s + nx * (u + ny * v),
                1 => u + nx * (s + ny * v),
                _ => u + nx * (v + ny * s),
            };
            if d > out[idx] {
                out[idx] = d;
            }
        }
    }
    out
}

/// Measure directional slice stair-stepping terrace score along `axis` (`0=x, 1=y, 2=z`).
/// Returns `(score, flat_terrace_voxels, per_voxel_severity_map)`.
pub fn compute_stairstep_map(
    fg: &[bool],
    dims: [usize; 3],
    axis: usize,
    min_run: usize,
) -> (f64, u64, Vec<f32>) {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let total = plane * nz;
    let mut severity = vec![0.0f32; total];
    let n_slices = dims[axis];
    if n_slices < min_run + 2 {
        return (0.0, 0, severity);
    }

    // For every surface voxel exposed orthogonally to `axis`, count how many consecutive slices
    // along `axis` maintain the exact same foreground/air transition (a vertical terrace wall),
    // AND whether it terminates in a lateral step. Long flat walls of length `>= min_run` that end
    // in a step are the exact volumetric signature of slice stair-stepping!
    let (u_dim, v_dim) = match axis {
        0 => (ny, nz),
        1 => (nx, nz),
        _ => (nx, ny),
    };
    let idx3 = |s: usize, u: usize, v: usize| -> usize {
        match axis {
            0 => s + nx * (u + ny * v),
            1 => u + nx * (s + ny * v),
            _ => u + nx * (v + ny * s),
        }
    };

    // Compute smooth surface normals so genuine vertical walls (`|n_axis| ~ 0`) aren't confused
    // with slice stair-step terraces on sloped surfaces (`|n_axis| >= 0.18`)!
    let phi = sdf_3d(fg, dims, [1.0, 1.0, 1.0]);
    let smooth_phi = gaussian_blur_3d(&phi, dims, [2.5, 2.5, 2.5]);
    let normals = gradient_normals_3d(&smooth_phi, dims, [1.0, 1.0, 1.0]);

    // Check surface exposure in the orthogonal plane.
    let is_ortho_boundary = |s: usize, u: usize, v: usize| -> bool {
        let i = idx3(s, u, v);
        if !fg[i] {
            return false;
        }
        (u > 0 && !fg[idx3(s, u - 1, v)])
            || (u + 1 < u_dim && !fg[idx3(s, u + 1, v)])
            || (v > 0 && !fg[idx3(s, u, v - 1)])
            || (v + 1 < v_dim && !fg[idx3(s, u, v + 1)])
    };

    let row_hits: Vec<Vec<(usize, f32)>> = (0..v_dim)
        .into_par_iter()
        .map(|v| {
            let mut hits = Vec::new();
            for u in 0..u_dim {
                let mut s = 0usize;
                while s < n_slices {
                    if !is_ortho_boundary(s, u, v) {
                        s += 1;
                        continue;
                    }
                    let start = s;
                    while s < n_slices && is_ortho_boundary(s, u, v) {
                        s += 1;
                    }
                    let run_len = s - start;
                    let bounded_lo =
                        start > 0 && fg[idx3(start - 1, u, v)] != fg[idx3(start, u, v)];
                    let bounded_hi = s < n_slices && fg[idx3(s, u, v)] != fg[idx3(s - 1, u, v)];
                    if run_len >= min_run && run_len <= 10 && (bounded_lo || bounded_hi) {
                        // Measure average slope along `axis` over this flat run: true stair-step
                        // terraces appear where the underlying macro surface is tilted!
                        let mean_tilt: f32 = (start..s)
                            .map(|k| normals[idx3(k, u, v)][axis.min(2)].abs())
                            .sum::<f32>()
                            / run_len as f32;
                        if mean_tilt >= 0.18 {
                            let score = (run_len as f32)
                                * mean_tilt
                                * if bounded_lo && bounded_hi { 1.5 } else { 1.0 };
                            for k in start..s {
                                hits.push((idx3(k, u, v), score));
                            }
                        }
                    }
                }
            }
            hits
        })
        .collect();

    let mut terrace_voxels = 0u64;
    let mut sum_sev = 0.0f64;
    for hits in row_hits {
        for (i, sc) in hits {
            severity[i] = sc;
            terrace_voxels += 1;
            sum_sev += f64::from(sc);
        }
    }
    let surf_total = (0..total)
        .filter(|&i| {
            if !fg[i] {
                return false;
            }
            let x = i % nx;
            let y = (i / nx) % ny;
            let z = i / plane;
            (x > 0 && !fg[i - 1])
                || (x + 1 < nx && !fg[i + 1])
                || (y > 0 && !fg[i - nx])
                || (y + 1 < ny && !fg[i + nx])
                || (z > 0 && !fg[i - plane])
                || (z + 1 < nz && !fg[i + plane])
        })
        .count()
        .max(1) as f64;
    let normalized_score = sum_sev / surf_total;
    (normalized_score, terrace_voxels, severity)
}

#[allow(clippy::too_many_arguments)]
pub fn scan_jumps(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    axis: JumpAxis,
    min_jump: f32,
    max_jump: f32,
    limit: usize,
) -> Result<ScanResult> {
    let work_box = roi_box
        .or_else(|| match labels {
            Some(ls) => label_bbox(manifest, ls),
            None => manifest.foreground_bbox(),
        })
        .unwrap_or_else(|| VoxelBox::full(manifest.geometry.dimensions));
    let padded = work_box.padded(4, manifest.geometry.dimensions);
    let roi = manifest.load_roi(&ws.objects_dir(), padded)?;
    let sz = roi.size();
    let fg: Vec<bool> = match labels {
        Some(ls) => roi.data.iter().map(|v| ls.contains(v)).collect(),
        None => roi.data.iter().map(|&v| v != 0).collect(),
    };
    let sp = [
        manifest.geometry.spacing[0] as f32,
        manifest.geometry.spacing[1] as f32,
        manifest.geometry.spacing[2] as f32,
    ];
    let jmap = compute_jump_map(&fg, sz, sp, axis, min_jump, max_jump);
    let flagged: Vec<bool> = jmap.iter().map(|&v| v >= min_jump).collect();
    let (cc, _) = connected_components_3d(&flagged, sz, true);

    let mut groups: BTreeMap<u32, (Vec<[u32; 3]>, f32, f64)> = BTreeMap::new();
    let mut total_jump_vox = 0u64;
    let mut global_max_jump = 0.0f32;
    for z in 0..sz[2] {
        let gz = padded.min[2] + z as u32;
        if gz < work_box.min[2] || gz > work_box.max[2] {
            continue;
        }
        for y in 0..sz[1] {
            let gy = padded.min[1] + y as u32;
            if gy < work_box.min[1] || gy > work_box.max[1] {
                continue;
            }
            for x in 0..sz[0] {
                let gx = padded.min[0] + x as u32;
                if gx < work_box.min[0] || gx > work_box.max[0] {
                    continue;
                }
                let i = x + sz[0] * (y + sz[1] * z);
                let cid = cc[i];
                if cid != 0 {
                    let j = jmap[i];
                    total_jump_vox += 1;
                    global_max_jump = global_max_jump.max(j);
                    groups
                        .entry(cid)
                        .and_modify(|(v, mx, sum)| {
                            v.push([gx, gy, gz]);
                            *mx = mx.max(j);
                            *sum += f64::from(j);
                        })
                        .or_insert_with(|| (vec![[gx, gy, gz]], j, f64::from(j)));
                }
            }
        }
    }

    let mut ranked: Vec<_> = groups.into_values().collect();
    ranked.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| b.1.total_cmp(&a.1)));
    let total_found = ranked.len();
    let axis_str = match axis {
        JumpAxis::Auto => "auto",
        JumpAxis::Axis(0) => "x",
        JumpAxis::Axis(1) => "y",
        JumpAxis::Axis(_) => "z",
    };

    let mut items = Vec::new();
    for (idx, (coords, max_j, sum_j)) in ranked.into_iter().take(limit).enumerate() {
        let n = idx + 1;
        let sel_name = format!("scan.jumps.{n}");
        save_scan_selection(ws, branch, rev, &sel_name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        items.push(ScanItem {
            n,
            kind: "jumps".into(),
            selection: Some(sel_name.clone()),
            count: coords.len() as u64,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics: json!({
                "jump_voxels": coords.len(),
                "max_jump_vox": max_j,
                "mean_jump_vox": sum_j / coords.len().max(1) as f64,
                "axis": axis_str,
            }),
            next: Some(format!(
                "maskctl dejump --selection {sel_name} --axis {axis_str}"
            )),
        });
    }

    Ok(ScanResult {
        kind: "jumps".into(),
        revision: rev,
        total_found,
        returned: items.len(),
        items,
        summary: json!({
            "axis": axis_str,
            "min_jump_vox": min_jump,
            "max_jump_vox_cap": max_jump,
            "total_jump_voxels": total_jump_vox,
            "worst_jump_vox": global_max_jump,
            "clusters": total_found,
        }),
    })
}

#[allow(clippy::too_many_arguments)]
pub fn scan_stairsteps(
    ws: &Workspace,
    branch: &str,
    rev: u64,
    manifest: &RevisionManifest,
    labels: Option<&[u16]>,
    roi_box: Option<VoxelBox>,
    axis: usize,
    min_run: usize,
    limit: usize,
) -> Result<ScanResult> {
    let work_box = roi_box
        .or_else(|| match labels {
            Some(ls) => label_bbox(manifest, ls),
            None => manifest.foreground_bbox(),
        })
        .unwrap_or_else(|| VoxelBox::full(manifest.geometry.dimensions));
    let roi = manifest.load_roi(&ws.objects_dir(), work_box)?;
    let sz = roi.size();
    let fg: Vec<bool> = match labels {
        Some(ls) => roi.data.iter().map(|v| ls.contains(v)).collect(),
        None => roi.data.iter().map(|&v| v != 0).collect(),
    };
    let (score, terrace_voxels, sev) = compute_stairstep_map(&fg, sz, axis, min_run);
    let flagged: Vec<bool> = sev.iter().map(|&v| v > 0.0).collect();
    let (cc, _) = connected_components_3d(&flagged, sz, true);

    let mut groups: BTreeMap<u32, (Vec<[u32; 3]>, f64)> = BTreeMap::new();
    for z in 0..sz[2] {
        for y in 0..sz[1] {
            for x in 0..sz[0] {
                let i = x + sz[0] * (y + sz[1] * z);
                let cid = cc[i];
                if cid != 0 {
                    let s = f64::from(sev[i]);
                    groups
                        .entry(cid)
                        .and_modify(|(v, sum)| {
                            v.push([
                                work_box.min[0] + x as u32,
                                work_box.min[1] + y as u32,
                                work_box.min[2] + z as u32,
                            ]);
                            *sum += s;
                        })
                        .or_insert_with(|| {
                            (
                                vec![[
                                    work_box.min[0] + x as u32,
                                    work_box.min[1] + y as u32,
                                    work_box.min[2] + z as u32,
                                ]],
                                s,
                            )
                        });
                }
            }
        }
    }
    let mut ranked: Vec<_> = groups.into_values().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total_found = ranked.len();
    let axis_name = ["x", "y", "z"][axis.min(2)];

    let mut items = Vec::new();
    for (idx, (coords, sum_s)) in ranked.into_iter().take(limit).enumerate() {
        let n = idx + 1;
        let sel_name = format!("scan.stairsteps.{n}");
        save_scan_selection(ws, branch, rev, &sel_name, &coords)?;
        let (bb, c, wc) = coords_stats(&coords, manifest);
        items.push(ScanItem {
            n,
            kind: "stairsteps".into(),
            selection: Some(sel_name.clone()),
            count: coords.len() as u64,
            centroid: c,
            world_centroid: wc,
            bbox: bb,
            metrics: json!({
                "terrace_voxels": coords.len(),
                "mean_severity": sum_s / coords.len().max(1) as f64,
                "axis": axis_name,
            }),
            next: Some(format!(
                "maskctl destep --selection {sel_name} --axis {axis_name}"
            )),
        });
    }

    Ok(ScanResult {
        kind: "stairsteps".into(),
        revision: rev,
        total_found,
        returned: items.len(),
        items,
        summary: json!({
            "axis": axis_name,
            "min_run": min_run,
            "stairstep_score": score,
            "terrace_voxels": terrace_voxels,
            "clusters": total_found,
        }),
    })
}
