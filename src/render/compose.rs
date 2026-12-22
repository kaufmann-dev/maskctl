//! Contact-sheet compositor (headers, scale bars, RAS triad, pixel ticks, legends) + sidecar JSON.

use std::fs;
use std::path::{Path, PathBuf};

use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::Result;
use crate::geometry::VoxelBox;
use crate::render::camera::Camera;
use crate::render::font::RgbaImage;
use crate::render::raycast::VisibilityFilter;
use crate::render::slice::SliceTileMeta;

const HEADER_H: u32 = 24;
const TICK_TOP: u32 = 18;
const TICK_LEFT: u32 = 38;
const LEGEND_H: u32 = 34;
const GAP_PX: u32 = 4;
const GAP_COLOR: [u8; 4] = [12, 14, 18, 255];
const TEXT_COLOR: [u8; 4] = [240, 242, 245, 255];

pub struct Tile3D {
    pub name: String,
    pub label: String,
    pub camera: Camera,
    pub image: RgbaImage,
    pub subtitle: Option<String>,
    /// Set when this tile is clipped differently from the rest of the sheet.
    pub clip_box: Option<VoxelBox>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LegendEntry {
    pub label: String,
    pub color: [u8; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tile3DSidecar {
    pub name: String,
    pub label: String,
    pub viewport: [u32; 4],
    pub camera: Camera,
    pub rev: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_box: Option<VoxelBox>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum RenderSidecar {
    Render3D {
        revision: u64,
        branch: String,
        mode: String,
        image: String,
        width: u32,
        height: u32,
        filter: VisibilityFilter,
        tiles: Vec<Tile3DSidecar>,
    },
    Slice2D {
        revision: u64,
        branch: String,
        image: String,
        width: u32,
        height: u32,
        tiles: Vec<SliceTileMeta>,
    },
}

fn nice_length(max_len: f64) -> f64 {
    if max_len <= 0.0 || !max_len.is_finite() {
        return 0.0;
    }
    let base = 10.0f64.powf(max_len.log10().floor());
    for m in [5.0, 2.0, 1.0] {
        if m * base <= max_len {
            return m * base;
        }
    }
    base
}

fn draw_scale_bar(
    img: &mut RgbaImage,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    cam: &Camera,
    units: &str,
) {
    let px = cam.pixel_size_mm();
    let len = nice_length(0.24 * f64::from(w) * px);
    if len <= 0.0 {
        return;
    }
    let bar = (len / px).round() as i32;
    let bx = x0 as i32 + 12;
    let by = (y0 + h) as i32 - 14;
    let caption = format!("{len:.4} {units}").replace(".0000", "");
    let (tw, _) = RgbaImage::text_size(&caption, 1);
    img.fill_rect(bx - 5, by - 20, bar.max(tw) + 10, 26, [0, 0, 0, 150]);
    img.fill_rect(bx, by, bar, 2, TEXT_COLOR);
    img.fill_rect(bx, by - 4, 2, 8, TEXT_COLOR);
    img.fill_rect(bx + bar - 1, by - 4, 2, 8, TEXT_COLOR);
    img.draw_text(bx, by - 16, &caption, 1, TEXT_COLOR);
}

fn draw_triad(img: &mut RgbaImage, x0: u32, y0: u32, w: u32, h: u32, cam: &Camera) {
    let (right, up, fwd) = cam.basis();
    let cx = (x0 + w) as i32 - 36;
    let cy = (y0 + h) as i32 - 36;
    img.fill_circle(cx, cy, 30, [0, 0, 0, 125]);
    let axes = [
        ("R", DVec3::X, [235u8, 80, 80, 255]),
        ("A", DVec3::Y, [95u8, 210, 105, 255]),
        ("S", DVec3::Z, [95u8, 155, 250, 255]),
    ];
    let mut items: Vec<(f64, &str, f64, f64, [u8; 4])> = axes
        .iter()
        .map(|&(name, v, col)| (v.dot(fwd), name, v.dot(right), -v.dot(up), col))
        .collect();
    items.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (depth, name, sx, sy, col) in items {
        let col = if depth > 0.25 {
            [col[0] / 2, col[1] / 2, col[2] / 2, 255]
        } else {
            col
        };
        let ex = cx + (sx * 20.0).round() as i32;
        let ey = cy + (sy * 20.0).round() as i32;
        img.draw_line(cx, cy, ex, ey, col, 2);
        if sx.hypot(sy) > 0.2 {
            let tx = cx + (sx * 26.0).round() as i32 - 3;
            let ty = cy + (sy * 26.0).round() as i32 - 4;
            img.draw_text(tx, ty, name, 1, col);
        }
    }
}

fn draw_pixel_ticks(img: &mut RgbaImage, top: u32, left: u32, grid_h: u32) {
    let w = img.width;
    for x in (0..w).step_by(50) {
        if x < left {
            continue;
        }
        let major = x % 100 == 0;
        let tick_h = if major { 7 } else { 4 };
        img.fill_rect(
            x as i32,
            (top - tick_h) as i32,
            1,
            tick_h as i32,
            TEXT_COLOR,
        );
        if major {
            img.draw_text(
                x as i32 + 2,
                (top - TICK_TOP + 2) as i32,
                &x.to_string(),
                1,
                TEXT_COLOR,
            );
        }
    }
    let y_end = top + grid_h;
    for y in (0..y_end).step_by(50) {
        if y < top {
            continue;
        }
        let major = y % 100 == 0;
        let tick_w = if major { 7 } else { 4 };
        img.fill_rect(
            (left - tick_w) as i32,
            y as i32,
            tick_w as i32,
            1,
            TEXT_COLOR,
        );
        if major {
            img.draw_text(2, y as i32 + 1, &y.to_string(), 1, TEXT_COLOR);
        }
    }
}

fn draw_legend(img: &mut RgbaImage, x: i32, y: i32, entries: &[LegendEntry]) {
    let mut cx = x;
    for e in entries {
        img.fill_rect(cx, y + 2, 12, 12, [e.color[0], e.color[1], e.color[2], 255]);
        img.stroke_rect(cx, y + 2, 12, 12, [210, 210, 210, 200]);
        img.draw_text(cx + 16, y + 4, &e.label, 1, TEXT_COLOR);
        let (tw, _) = RgbaImage::text_size(&e.label, 1);
        cx += 16 + tw + 14;
        if cx > img.width as i32 - 80 {
            break;
        }
    }
}

pub fn compose_3d_sheet(
    tiles: &[Tile3D],
    tile_revs: &[u64],
    cols: usize,
    header: &str,
    units: &str,
    ticks: bool,
    legend: &[LegendEntry],
) -> (RgbaImage, Vec<Tile3DSidecar>) {
    let cols = cols.max(1).min(tiles.len().max(1));
    let rows = tiles.len().div_ceil(cols);
    let tw = tiles[0].image.width;
    let th = tiles[0].image.height;
    let left = if ticks { TICK_LEFT } else { 0 };
    let top = HEADER_H + if ticks { TICK_TOP } else { 0 };
    let grid_w = cols as u32 * tw + (cols as u32 - 1) * GAP_PX;
    let grid_h = rows as u32 * th + (rows as u32 - 1) * GAP_PX;
    let width = left + grid_w;
    let height = top + grid_h + if legend.is_empty() { 0 } else { LEGEND_H };

    let mut canvas = RgbaImage::new(width, height, GAP_COLOR);
    canvas.draw_text(8, 7, header, 1, TEXT_COLOR);

    let mut sidecars = Vec::with_capacity(tiles.len());
    for (i, tile) in tiles.iter().enumerate() {
        let r = (i / cols) as u32;
        let c = (i % cols) as u32;
        let x0 = left + c * (tw + GAP_PX);
        let y0 = top + r * (th + GAP_PX);
        canvas.blit(&tile.image, x0, y0);
        canvas.draw_text_pill(
            x0 as i32 + 8,
            y0 as i32 + 8,
            &tile.label,
            1,
            TEXT_COLOR,
            [0, 0, 0, 165],
        );
        if let Some(ref sub) = tile.subtitle {
            canvas.draw_text_pill(
                x0 as i32 + 8,
                y0 as i32 + 24,
                sub,
                1,
                [255, 230, 140, 255],
                [0, 0, 0, 165],
            );
        }
        draw_scale_bar(&mut canvas, x0, y0, tw, th, &tile.camera, units);
        draw_triad(&mut canvas, x0, y0, tw, th, &tile.camera);
        sidecars.push(Tile3DSidecar {
            name: tile.name.clone(),
            label: tile.label.clone(),
            viewport: [x0, y0, tw, th],
            camera: tile.camera.clone(),
            rev: tile_revs.get(i).copied().unwrap_or(0),
            clip_box: tile.clip_box,
        });
    }

    if ticks {
        draw_pixel_ticks(&mut canvas, top, left, grid_h);
    }
    if !legend.is_empty() {
        draw_legend(
            &mut canvas,
            left as i32 + 10,
            (top + grid_h + 8) as i32,
            legend,
        );
    }
    (canvas, sidecars)
}

pub fn compose_slice_sheet(
    tiles: &[crate::render::slice::RenderedSliceTile],
    cols: usize,
    header: &str,
    legend: &[LegendEntry],
) -> (RgbaImage, Vec<SliceTileMeta>) {
    let cols = cols.max(1).min(tiles.len().max(1));
    let rows = tiles.len().div_ceil(cols);
    let tw = tiles[0].image.width;
    let th = tiles[0].image.height;
    let top = HEADER_H;
    let grid_w = cols as u32 * tw + (cols as u32 - 1) * GAP_PX;
    let grid_h = rows as u32 * th + (rows as u32 - 1) * GAP_PX;
    let width = grid_w;
    let height = top + grid_h + if legend.is_empty() { 0 } else { LEGEND_H };

    let mut canvas = RgbaImage::new(width, height, GAP_COLOR);
    canvas.draw_text(8, 7, header, 1, TEXT_COLOR);

    let mut metas = Vec::with_capacity(tiles.len());
    for (i, tile) in tiles.iter().enumerate() {
        let r = (i / cols) as u32;
        let c = (i % cols) as u32;
        let x0 = c * (tw + GAP_PX);
        let y0 = top + r * (th + GAP_PX);
        canvas.blit(&tile.image, x0, y0);
        let mut m = tile.meta.clone();
        m.data_viewport = [
            x0 + tile.local_data_rect[0],
            y0 + tile.local_data_rect[1],
            tile.local_data_rect[2],
            tile.local_data_rect[3],
        ];
        metas.push(m);
    }
    if !legend.is_empty() {
        draw_legend(&mut canvas, 10, (top + grid_h + 8) as i32, legend);
    }
    (canvas, metas)
}

pub fn save_with_sidecar(
    image: &RgbaImage,
    png_path: &Path,
    sidecar: &RenderSidecar,
) -> Result<(PathBuf, PathBuf)> {
    image.save_png(png_path)?;
    let meta_path = png_path.with_extension("json");
    let json = serde_json::to_string_pretty(sidecar)?;
    fs::write(&meta_path, json)?;
    let abs_img = fs::canonicalize(png_path).unwrap_or_else(|_| png_path.to_path_buf());
    let abs_meta = fs::canonicalize(&meta_path).unwrap_or(meta_path);
    Ok((abs_img, abs_meta))
}

pub fn read_sidecar(path: &Path) -> Result<RenderSidecar> {
    let text = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&text)?)
}

/// Optional unused import placeholder.
#[allow(dead_code)]
fn _keep(_: Value) {}
