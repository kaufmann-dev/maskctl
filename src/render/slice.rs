//! Self-describing 2D slice, filmstrip, tri-planar, and ASCII renderers with coordinate rulers.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::images::sample_image;
use crate::math::edt::edt_2d_sq;
use crate::render::font::RgbaImage;
use crate::store::manifest::RevisionManifest;
use crate::store::workspace::{Workspace, default_label_color};

const SLICE_BG: [u8; 4] = [20, 23, 28, 255];
const RULER_BG: [u8; 4] = [14, 16, 20, 255];
const TEXT_FG: [u8; 4] = [235, 238, 242, 255];
const RULER_LEFT: u32 = 42;
const RULER_TOP: u32 = 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SliceTileMeta {
    pub name: String,
    pub label: String,
    pub axis: usize,
    pub slice_index: u32,
    pub rev: u64,
    /// Inclusive `(u0..=u1, v0..=v1)` voxel range displayed inside the slice image area.
    pub u_range: [u32; 2],
    pub v_range: [u32; 2],
    /// `[x0, y0, w, h]` of the actual voxel data rectangle in final-PNG pixel coordinates.
    pub data_viewport: [u32; 4],
    pub v_flipped: bool,
}

#[derive(Clone, Debug)]
pub struct SliceRenderOptions {
    pub tile_size: u32,
    pub u_range: Option<[u32; 2]>,
    pub v_range: Option<[u32; 2]>,
    pub only_labels: Option<Vec<u16>>,
    pub hide_labels: Vec<u16>,
    pub grid: bool,
    pub ghost_adjacent: bool,
    pub overlay_jumps: bool,
    pub crosshair: Option<[u32; 2]>,
    /// Revision the tile shows, recorded for `pick`.
    pub rev: u64,
    pub rev_in_label: bool,
    pub underlay: Option<ImageUnderlay>,
}

/// Reference image drawn in grey beneath label outlines.
#[derive(Clone, Debug)]
pub struct ImageUnderlay {
    pub image: String,
    /// Values shown as black and white.
    pub window: [f32; 2],
}

pub const NO_DATA_COLOR: [u8; 3] = [74, 40, 92];

fn blend(a: [u8; 4], b: [u8; 4]) -> [u8; 4] {
    std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(b[i])) / 2) as u8)
}

pub struct RenderedSliceTile {
    pub image: RgbaImage,
    pub meta: SliceTileMeta,
    /// Relative offset of `data_viewport` inside `image`.
    pub local_data_rect: [u32; 4],
}

fn change_color(old: u16, new: u16) -> [u8; 4] {
    if old == 0 {
        [65, 225, 105, 255] // green added
    } else if new == 0 {
        [235, 70, 70, 255] // red removed
    } else {
        [245, 195, 55, 255] // amber relabeled
    }
}

fn axis_uv_names(axis: usize) -> (&'static str, &'static str, &'static str) {
    match axis {
        0 => ("x", "y", "z"),
        1 => ("y", "x", "z"),
        _ => ("z", "x", "y"),
    }
}

fn visible_label(lbl: u16, opts: &SliceRenderOptions) -> u16 {
    if lbl == 0 {
        return 0;
    }
    if let Some(ref only) = opts.only_labels
        && !only.contains(&lbl)
    {
        return 0;
    }
    if opts.hide_labels.contains(&lbl) {
        return 0;
    }
    lbl
}

pub fn render_slice_tile(
    ws: &Workspace,
    manifest: &RevisionManifest,
    against: Option<&RevisionManifest>,
    axis: usize,
    slice_idx: u32,
    opts: &SliceRenderOptions,
    label_colors: &BTreeMap<u16, [u8; 3]>,
) -> Result<RenderedSliceTile> {
    let objects_dir = ws.objects_dir();
    let (w_full, h_full, raw_cur) = manifest.load_slice(&objects_dir, axis, slice_idx)?;
    let cur: Vec<u16> = raw_cur.iter().map(|&v| visible_label(v, opts)).collect();

    let raw_prev = if (opts.ghost_adjacent || opts.overlay_jumps) && slice_idx > 0 {
        Some(
            manifest
                .load_slice(&objects_dir, axis, slice_idx - 1)?
                .2
                .into_iter()
                .map(|v| visible_label(v, opts))
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    let raw_next = if (opts.ghost_adjacent || opts.overlay_jumps)
        && slice_idx + 1 < manifest.geometry.dimensions[axis]
    {
        Some(
            manifest
                .load_slice(&objects_dir, axis, slice_idx + 1)?
                .2
                .into_iter()
                .map(|v| visible_label(v, opts))
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };
    let raw_against = if let Some(ag) = against {
        Some(
            ag.load_slice(&objects_dir, axis, slice_idx)?
                .2
                .into_iter()
                .map(|v| visible_label(v, opts))
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };

    let u0 = opts
        .u_range
        .map(|r| r[0].min(w_full as u32 - 1))
        .unwrap_or(0);
    let u1 = opts
        .u_range
        .map(|r| r[1].min(w_full as u32 - 1))
        .unwrap_or(w_full as u32 - 1);
    let v0 = opts
        .v_range
        .map(|r| r[0].min(h_full as u32 - 1))
        .unwrap_or(0);
    let v1 = opts
        .v_range
        .map(|r| r[1].min(h_full as u32 - 1))
        .unwrap_or(h_full as u32 - 1);
    if u0 > u1 || v0 > v1 {
        return Err(MaskctlError::usage("slice crop range has min > max"));
    }
    let uw = (u1 - u0 + 1) as usize;
    let vh = (v1 - v0 + 1) as usize;

    // Optional jump mask on the cropped window (where adjacent slice boundary jumped > 1.5 vox).
    let jump_mask: Option<Vec<bool>> = if opts.overlay_jumps {
        let mut jm = vec![false; uw * vh];
        let crop_bool = |src: &[u16]| -> Vec<bool> {
            let mut b = vec![false; uw * vh];
            for lv in 0..vh {
                for lu in 0..uw {
                    b[lu + uw * lv] = src[(u0 as usize + lu) + w_full * (v0 as usize + lv)] != 0;
                }
            }
            b
        };
        let cur_b = crop_bool(&cur);
        for neighbor in [raw_prev.as_deref(), raw_next.as_deref()]
            .into_iter()
            .flatten()
        {
            let nb = crop_bool(neighbor);
            if !nb.iter().any(|&x| x) || !cur_b.iter().any(|&x| x) {
                continue;
            }
            let d_nb = edt_2d_sq(&nb, uw, vh, 1.0, 1.0);
            let d_cur = edt_2d_sq(&cur_b, uw, vh, 1.0, 1.0);
            for i in 0..jm.len() {
                if (cur_b[i] && !nb[i] && d_nb[i] >= 2.25 && d_nb[i] <= 42.25)
                    || (nb[i] && !cur_b[i] && d_cur[i] >= 2.25 && d_cur[i] <= 42.25)
                {
                    jm[i] = true;
                }
            }
        }
        Some(jm)
    } else {
        None
    };

    let underlay: Option<Vec<[u8; 4]>> = match &opts.underlay {
        Some(u) => {
            let (mut min, mut max) = ([0u32; 3], [0u32; 3]);
            let [ua, va] = [[1, 2], [0, 2], [0, 1]][axis];
            (min[axis], max[axis]) = (slice_idx, slice_idx);
            (min[ua], max[ua]) = (u0, u1);
            (min[va], max[va]) = (v0, v1);
            let vals = sample_image(ws, &u.image, &manifest.geometry, VoxelBox { min, max })?;
            let [lo, hi] = u.window;
            Some(
                vals.into_iter()
                    .map(|v| {
                        if v.is_nan() {
                            let [r, g, b] = NO_DATA_COLOR;
                            [r, g, b, 255]
                        } else {
                            let g = ((v - lo) / (hi - lo) * 255.0).clamp(0.0, 255.0) as u8;
                            [g, g, g, 255]
                        }
                    })
                    .collect(),
            )
        }
        None => None,
    };

    // Preserve aspect ratio inside the data viewport; flip V on coronal/sagittal so +Z (Superior) is UP!
    let v_flipped = axis != 2;
    let avail_w = opts.tile_size.saturating_sub(RULER_LEFT + 6).max(64);
    let avail_h = opts.tile_size.saturating_sub(RULER_TOP + 6).max(64);
    let scale = (f64::from(avail_w) / uw as f64).min(f64::from(avail_h) / vh as f64);
    let data_w = ((uw as f64 * scale).round() as u32).max(1).min(avail_w);
    let data_h = ((vh as f64 * scale).round() as u32).max(1).min(avail_h);
    let dx0 = RULER_LEFT + (avail_w - data_w) / 2;
    let dy0 = RULER_TOP + (avail_h - data_h) / 2;

    let mut img = RgbaImage::new(opts.tile_size, opts.tile_size, RULER_BG);
    img.fill_rect(
        dx0 as i32,
        dy0 as i32,
        data_w as i32,
        data_h as i32,
        SLICE_BG,
    );

    // Paint voxels cleanly with nearest-neighbor sampling so individual voxels stay razor sharp.
    for py in 0..data_h {
        let vf = (f64::from(py) + 0.5) / f64::from(data_h);
        let v_pos = if v_flipped { 1.0 - vf } else { vf } * vh as f64;
        let lv = v_pos.floor().clamp(0.0, (vh - 1) as f64) as usize;
        let gv = v0 as usize + lv;
        for px in 0..data_w {
            let uf = (f64::from(px) + 0.5) / f64::from(data_w);
            let u_pos = uf * uw as f64;
            let lu = u_pos.floor().clamp(0.0, (uw - 1) as f64) as usize;
            let gu = u0 as usize + lu;
            let idx = gu + w_full * gv;
            let lbl = cur[idx];

            let mut color = if let Some(ref grey) = underlay {
                let base = grey[lu + uw * lv];
                let old_l = raw_against.as_ref().map_or(lbl, |ag| ag[idx]);
                // Pixel distance to each voxel side; the outline is drawn just inside the label.
                let line = if scale < 6.0 { 1.0 } else { 2.0 };
                let (du, dv) = ((u_pos - lu as f64) * scale, (v_pos - lv as f64) * scale);
                let on_outline = lbl != 0
                    && ((du < line && gu > 0 && cur[idx - 1] != lbl)
                        || (scale - du <= line && gu + 1 < w_full && cur[idx + 1] != lbl)
                        || (dv < line && gv > 0 && cur[idx - w_full] != lbl)
                        || (scale - dv <= line && gv + 1 < h_full && cur[idx + w_full] != lbl));
                if lbl != old_l {
                    blend(base, change_color(old_l, lbl))
                } else if on_outline {
                    let c = label_colors
                        .get(&lbl)
                        .copied()
                        .unwrap_or_else(|| default_label_color(lbl));
                    [c[0], c[1], c[2], 255]
                } else {
                    base
                }
            } else if let Some(ref ag) = raw_against {
                let old_l = ag[idx];
                if lbl != old_l {
                    change_color(old_l, lbl)
                } else if lbl != 0 {
                    let c = label_colors
                        .get(&lbl)
                        .copied()
                        .unwrap_or_else(|| default_label_color(lbl));
                    [
                        (c[0] as u16 * 3 / 4) as u8,
                        (c[1] as u16 * 3 / 4) as u8,
                        (c[2] as u16 * 3 / 4) as u8,
                        255,
                    ]
                } else {
                    SLICE_BG
                }
            } else if lbl != 0 {
                let c = label_colors
                    .get(&lbl)
                    .copied()
                    .unwrap_or_else(|| default_label_color(lbl));
                // Subtle boundary darkening where neighboring voxel has different label.
                let is_edge = (gu > 0 && cur[idx - 1] != lbl)
                    || (gu + 1 < w_full && cur[idx + 1] != lbl)
                    || (gv > 0 && cur[idx - w_full] != lbl)
                    || (gv + 1 < h_full && cur[idx + w_full] != lbl);
                if is_edge {
                    [
                        (c[0] as u16 * 4 / 5) as u8,
                        (c[1] as u16 * 4 / 5) as u8,
                        (c[2] as u16 * 4 / 5) as u8,
                        255,
                    ]
                } else {
                    [c[0], c[1], c[2], 255]
                }
            } else {
                SLICE_BG
            };

            // Ghost adjacent slices: s-1 cyan tint, s+1 magenta tint on boundary differences!
            if opts.ghost_adjacent {
                let p_fg = raw_prev.as_ref().is_some_and(|p| p[idx] != 0);
                let n_fg = raw_next.as_ref().is_some_and(|n| n[idx] != 0);
                let c_fg = lbl != 0;
                if p_fg && !c_fg {
                    color = [45, 175, 210, 255]; // cyan = present in slice-1
                } else if n_fg && !c_fg {
                    color = [210, 70, 190, 255]; // magenta = present in slice+1
                } else if c_fg && !p_fg {
                    color = [
                        ((u16::from(color[0]) + 45) / 2) as u8,
                        ((u16::from(color[1]) + 225) / 2) as u8,
                        ((u16::from(color[2]) + 235) / 2) as u8,
                        255,
                    ];
                } else if c_fg && !n_fg {
                    color = [
                        ((u16::from(color[0]) + 235) / 2) as u8,
                        ((u16::from(color[1]) + 75) / 2) as u8,
                        ((u16::from(color[2]) + 210) / 2) as u8,
                        255,
                    ];
                }
            }

            if let Some(ref jm) = jump_mask
                && jm[lu + uw * lv]
            {
                color = [255, 65, 45, 255];
            }

            img.put_pixel((dx0 + px) as i32, (dy0 + py) as i32, color);
        }
    }

    // Optional voxel gridlines when zoomed in enough.
    if opts.grid && scale >= 4.0 {
        let gc = [65, 72, 85, 110];
        for lu in 1..uw {
            let x = dx0 as i32 + ((lu as f64 / uw as f64) * f64::from(data_w)).round() as i32;
            img.fill_rect(x, dy0 as i32, 1, data_h as i32, gc);
        }
        for lv in 1..vh {
            let f = lv as f64 / vh as f64;
            let y = dy0 as i32
                + (if v_flipped { 1.0 - f } else { f } * f64::from(data_h)).round() as i32;
            img.fill_rect(dx0 as i32, y, data_w as i32, 1, gc);
        }
    }

    // Optional crosshair (used in tri-planar --ortho view).
    if let Some([cu, cv]) = opts.crosshair
        && cu >= u0
        && cu <= u1
        && cv >= v0
        && cv <= v1
    {
        let xf = (f64::from(cu - u0) + 0.5) / uw as f64;
        let yf = (f64::from(cv - v0) + 0.5) / vh as f64;
        let px = dx0 as i32 + (xf * f64::from(data_w)).round() as i32;
        let py =
            dy0 as i32 + (if v_flipped { 1.0 - yf } else { yf } * f64::from(data_h)).round() as i32;
        img.fill_rect(px, dy0 as i32, 1, data_h as i32, [255, 220, 70, 180]);
        img.fill_rect(dx0 as i32, py, data_w as i32, 1, [255, 220, 70, 180]);
    }

    // Self-describing voxel coordinate rulers along top (U) and left (V)!
    let (ax_name, u_name, v_name) = axis_uv_names(axis);
    draw_slice_rulers(
        &mut img, dx0, dy0, data_w, data_h, u0, u1, v0, v1, v_flipped, u_name, v_name,
    );

    // Physical mm coordinate for this slice.
    let mut mid_ijk = [
        0.5 * f64::from(manifest.geometry.dimensions[0]),
        0.5 * f64::from(manifest.geometry.dimensions[1]),
        0.5 * f64::from(manifest.geometry.dimensions[2]),
    ];
    mid_ijk[axis] = f64::from(slice_idx);
    let w_pt = manifest.geometry.voxel_to_world(mid_ijk);
    let (wa, _) = manifest.geometry.axis_codes[axis].world_axis_sign();
    let mut label = format!("{ax_name}={slice_idx} ({:.1}mm)", w_pt[wa]);
    if opts.rev_in_label {
        label = format!("rev {} {label}", opts.rev);
    }
    img.draw_text_pill(
        dx0 as i32 + 6,
        dy0 as i32 + 6,
        &label,
        1,
        TEXT_FG,
        [0, 0, 0, 170],
    );

    let local_data_rect = [dx0, dy0, data_w, data_h];
    let meta = SliceTileMeta {
        name: format!("{ax_name}_{slice_idx}"),
        label,
        axis,
        slice_index: slice_idx,
        rev: opts.rev,
        u_range: [u0, u1],
        v_range: [v0, v1],
        data_viewport: local_data_rect,
        v_flipped,
    };
    Ok(RenderedSliceTile {
        image: img,
        meta,
        local_data_rect,
    })
}

#[allow(clippy::too_many_arguments)]
fn draw_slice_rulers(
    img: &mut RgbaImage,
    dx0: u32,
    dy0: u32,
    dw: u32,
    dh: u32,
    u0: u32,
    u1: u32,
    v0: u32,
    v1: u32,
    v_flipped: bool,
    u_name: &str,
    v_name: &str,
) {
    let step_for = |span: u32, px: u32| -> u32 {
        let target_ticks = (px / 52).max(2);
        let raw = (f64::from(span) / f64::from(target_ticks)).max(1.0);
        let pow = 10.0f64.powf(raw.log10().floor());
        for m in [1.0, 2.0, 5.0, 10.0] {
            if m * pow >= raw {
                return (m * pow).round() as u32;
            }
        }
        raw.ceil() as u32
    };

    let uw = (u1 - u0 + 1) as f64;
    let vh = (v1 - v0 + 1) as f64;
    let u_step = step_for(u1 - u0 + 1, dw).max(1);
    let v_step = step_for(v1 - v0 + 1, dh).max(1);

    img.draw_text(4, 5, &format!("{u_name}/{v_name}"), 1, [160, 180, 210, 255]);

    let first_u = u0.div_ceil(u_step) * u_step;
    let mut u = first_u;
    while u <= u1 {
        let xf = (f64::from(u - u0) + 0.5) / uw;
        let px = dx0 as i32 + (xf * f64::from(dw)).round() as i32;
        img.fill_rect(px, dy0 as i32 - 5, 1, 5, TEXT_FG);
        let txt = u.to_string();
        let (tw, _) = RgbaImage::text_size(&txt, 1);
        img.draw_text(px - tw / 2, 4, &txt, 1, TEXT_FG);
        u = u.saturating_add(u_step);
    }

    let first_v = v0.div_ceil(v_step) * v_step;
    let mut v = first_v;
    while v <= v1 {
        let yf = (f64::from(v - v0) + 0.5) / vh;
        let py =
            dy0 as i32 + (if v_flipped { 1.0 - yf } else { yf } * f64::from(dh)).round() as i32;
        img.fill_rect(dx0 as i32 - 5, py, 5, 1, TEXT_FG);
        let txt = v.to_string();
        img.draw_text(2, py - 3, &txt, 1, TEXT_FG);
        v = v.saturating_add(v_step);
    }

    img.stroke_rect(
        dx0 as i32 - 1,
        dy0 as i32 - 1,
        dw as i32 + 2,
        dh as i32 + 2,
        [75, 82, 96, 255],
    );
}

/// Render a compact ASCII grid of a cropped slice (for zero-image LLM inspection on small ROIs).
pub fn render_slice_ascii(
    ws: &Workspace,
    manifest: &RevisionManifest,
    axis: usize,
    slice_idx: u32,
    u_range: [u32; 2],
    v_range: [u32; 2],
    opts: &SliceRenderOptions,
) -> Result<String> {
    let (w_full, h_full, raw) = manifest.load_slice(&ws.objects_dir(), axis, slice_idx)?;
    let u0 = u_range[0].min(w_full as u32 - 1);
    let u1 = u_range[1].min(w_full as u32 - 1);
    let v0 = v_range[0].min(h_full as u32 - 1);
    let v1 = v_range[1].min(h_full as u32 - 1);
    if u1 - u0 > 120 || v1 - v0 > 120 {
        return Err(MaskctlError::usage(
            "--ascii slice window must be <= 120x120 voxels (pass --box or --selection to crop)",
        ));
    }
    let (ax_name, u_name, v_name) = axis_uv_names(axis);
    let mut out =
        format!("slice {ax_name}={slice_idx} ({u_name}={u0}..{u1}, {v_name}={v0}..{v1})\n");
    let v_flipped = axis != 2;
    let vs: Vec<u32> = if v_flipped {
        (v0..=v1).rev().collect()
    } else {
        (v0..=v1).collect()
    };
    for v in vs {
        out.push_str(&format!("{v:>4} | "));
        for u in u0..=u1 {
            let lbl = visible_label(raw[u as usize + w_full * v as usize], opts);
            let ch = match lbl {
                0 => '.',
                1..=9 => char::from_digit(u32::from(lbl), 10).unwrap(),
                10..=35 => (b'A' + (lbl as u8 - 10)) as char,
                _ => '#',
            };
            out.push(ch);
        }
        out.push('\n');
    }
    Ok(out)
}

/// Map a final-image pixel `(px, py)` inside a `SliceTileMeta` back to exact `[i, j, k]`.
pub fn pick_slice_tile(tile: &SliceTileMeta, px: f64, py: f64) -> Option<[u32; 3]> {
    let [x0, y0, w, h] = tile.data_viewport;
    if px < f64::from(x0)
        || py < f64::from(y0)
        || px >= f64::from(x0 + w)
        || py >= f64::from(y0 + h)
    {
        return None;
    }
    let uf = (px - f64::from(x0)) / f64::from(w.max(1));
    let mut vf = (py - f64::from(y0)) / f64::from(h.max(1));
    if tile.v_flipped {
        vf = 1.0 - vf;
    }
    let uw = (tile.u_range[1] - tile.u_range[0] + 1) as f64;
    let vh = (tile.v_range[1] - tile.v_range[0] + 1) as f64;
    let u = tile.u_range[0] + (uf * uw).floor().clamp(0.0, uw - 1.0) as u32;
    let v = tile.v_range[0] + (vf * vh).floor().clamp(0.0, vh - 1.0) as u32;
    let p = match tile.axis {
        0 => [tile.slice_index, u, v],
        1 => [u, tile.slice_index, v],
        _ => [u, v, tile.slice_index],
    };
    Some(p)
}
