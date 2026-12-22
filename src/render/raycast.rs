//! Parallel 2-level brick-accelerated pure-CPU 3D DDA raycaster & exact ray picker.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::analyze::jumps::{JumpAxis, compute_jump_map};
use crate::error::Result;
use crate::geometry::VoxelBox;
use crate::math::edt::sdf_3d;
use crate::math::sdf::estimate_thickness_3d;
use crate::parallel::claim::{Claim, list_claims};
use crate::render::camera::Camera;
use crate::render::font::RgbaImage;
use crate::render::surface::Surface;
use crate::selection::Selection;
use crate::store::chunk::{CHUNK_SIZE, ChunkData, local_index};
use crate::store::manifest::{ManifestChunk, RevisionManifest};
use crate::store::workspace::{Workspace, default_label_color};

pub const BG_RGB: [u8; 3] = [30, 34, 42];
const CLAY_RGB: [f32; 3] = [0.85, 0.82, 0.77];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RenderMode {
    Smooth,
    Raking,
    Voxel,
    Labels,
    Selection,
    Diff,
    Jumps,
    Thickness,
    Leak,
    Claims,
    Branches,
}

impl RenderMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Smooth => "smooth",
            Self::Raking => "raking",
            Self::Voxel => "voxel",
            Self::Labels => "labels",
            Self::Selection => "selection",
            Self::Diff => "diff",
            Self::Jumps => "jumps",
            Self::Thickness => "thickness",
            Self::Leak => "leak",
            Self::Claims => "claims",
            Self::Branches => "branches",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VisibilityFilter {
    pub only_labels: Option<Vec<u16>>,
    pub hide_labels: Vec<u16>,
    pub ghost_labels: Vec<u16>,
    pub clip_box: Option<VoxelBox>,
    pub clip_sphere_world: Option<([f64; 3], f64)>,
    /// `(voxel_axis, plane_coord, keep_greater)`
    pub cut_plane: Option<(usize, f64, bool)>,
}

impl VisibilityFilter {
    #[inline]
    pub fn is_visible_label(&self, lbl: u16) -> bool {
        if lbl == 0 {
            return false;
        }
        if let Some(ref only) = self.only_labels
            && !only.contains(&lbl)
            && !self.ghost_labels.contains(&lbl)
        {
            return false;
        }
        !self.hide_labels.contains(&lbl)
    }

    #[inline]
    pub fn is_ghost(&self, lbl: u16) -> bool {
        self.ghost_labels.contains(&lbl)
    }

    #[inline]
    pub fn passes_spatial(&self, vx: u32, vy: u32, vz: u32, world_p: DVec3) -> bool {
        if let Some(bb) = self.clip_box
            && !bb.contains([vx, vy, vz])
        {
            return false;
        }
        if let Some((ax, pos, keep_gt)) = self.cut_plane {
            let c = f64::from([vx, vy, vz][ax]);
            if keep_gt {
                if c < pos {
                    return false;
                }
            } else if c > pos {
                return false;
            }
        }
        if let Some((center, r)) = self.clip_sphere_world
            && (world_p - DVec3::from_array(center)).length_squared() > r * r
        {
            return false;
        }
        true
    }
}

/// Prepared chunk-cached raytracing acceleration structure.
pub struct RayScene {
    pub manifest: RevisionManifest,
    pub chunks: Vec<Option<Arc<ChunkData>>>,
    /// Per chunk: 64-bit bitmask of `4x4x4` sub-bricks of size `8x8x8`.
    pub submasks: Vec<u64>,
    pub(super) surface: OnceLock<Surface>,
    pub filter: VisibilityFilter,
    pub label_colors: BTreeMap<u16, [u8; 3]>,
    pub selection_mask: Option<(VoxelBox, Vec<bool>)>,
    pub diff_scene: Option<Box<RayScene>>,
    pub scalar_overlay: Option<(VoxelBox, Vec<f32>, f32)>, // (bbox, values, vmax)
    pub claims: Vec<Claim>,
    pub branch_dirty_chunks: BTreeMap<usize, Vec<usize>>, // chunk_idx -> branch indices
    pub branch_names: Vec<String>,
}

impl RayScene {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ws: &Workspace,
        manifest: RevisionManifest,
        filter: VisibilityFilter,
        mode: RenderMode,
        selection: Option<&Selection>,
        against_manifest: Option<RevisionManifest>,
    ) -> Result<Self> {
        let objects_dir = ws.objects_dir();
        let n = manifest.chunks.len();

        // Filter chunks upfront via manifest summaries (skipping empty & hidden-only chunks!).
        let loaded: Result<Vec<(Option<Arc<ChunkData>>, u64)>> = (0..n)
            .into_par_iter()
            .map(|cidx| {
                let mc = &manifest.chunks[cidx];
                if !mc.has_any_nonzero() {
                    return Ok((None, 0u64));
                }
                let [cx, cy, cz] = manifest.chunk_coords(cidx);
                if let Some(bb) = filter.clip_box {
                    let x0 = cx * CHUNK_SIZE as u32;
                    let y0 = cy * CHUNK_SIZE as u32;
                    let z0 = cz * CHUNK_SIZE as u32;
                    let cbox = VoxelBox {
                        min: [x0, y0, z0],
                        max: [x0 + 31, y0 + 31, z0 + 31],
                    };
                    if cbox.intersect(bb).is_none() {
                        return Ok((None, 0u64));
                    }
                }
                if let Some(ref only) = filter.only_labels
                    && !only.iter().any(|&l| mc.has_label(l))
                    && !filter.ghost_labels.iter().any(|&l| mc.has_label(l))
                {
                    return Ok((None, 0u64));
                }
                let data = manifest.load_chunk(&objects_dir, cidx)?;
                let [vx, vy, vz] = manifest.valid_chunk_size(cx, cy, cz);
                let mut mask = 0u64;
                for lz in 0..vz {
                    let bz = lz >> 3;
                    for ly in 0..vy {
                        let by = ly >> 3;
                        for lx in 0..vx {
                            let lbl = data.get(lx, ly, lz);
                            if filter.is_visible_label(lbl) {
                                let bx = lx >> 3;
                                mask |= 1u64 << (bx + 4 * (by + 4 * bz));
                            }
                        }
                    }
                }
                if mask == 0 {
                    Ok((None, 0u64))
                } else {
                    Ok((Some(Arc::new(data)), mask))
                }
            })
            .collect();

        let (chunks, submasks): (Vec<_>, Vec<_>) = loaded?.into_iter().unzip();

        let cfg = ws.config()?;
        let label_colors: BTreeMap<u16, [u8; 3]> = cfg
            .labels
            .iter()
            .map(|(&id, info)| (id, info.color))
            .collect();

        let selection_mask = selection.and_then(|s| s.meta.bbox.map(|bb| (bb, s.to_mask(bb))));

        let diff_scene = if mode == RenderMode::Diff
            && let Some(ag) = against_manifest
        {
            Some(Box::new(Self::build(
                ws,
                ag,
                filter.clone(),
                RenderMode::Smooth,
                None,
                None,
            )?))
        } else {
            None
        };

        let scalar_overlay = match mode {
            RenderMode::Jumps => {
                let bb = filter
                    .clip_box
                    .or_else(|| selection.and_then(|s| s.meta.bbox))
                    .or_else(|| manifest.foreground_bbox());
                if let Some(b) = bb {
                    let roi = manifest.load_roi(&objects_dir, b)?;
                    let fg: Vec<bool> = roi
                        .data
                        .iter()
                        .map(|&v| filter.is_visible_label(v))
                        .collect();
                    let sp = [
                        manifest.geometry.spacing[0] as f32,
                        manifest.geometry.spacing[1] as f32,
                        manifest.geometry.spacing[2] as f32,
                    ];
                    let jm = compute_jump_map(&fg, roi.size(), sp, JumpAxis::Auto, 1.5, 6.5);
                    Some((b, jm, 4.0))
                } else {
                    None
                }
            }
            RenderMode::Thickness => {
                let bb = filter
                    .clip_box
                    .or_else(|| selection.and_then(|s| s.meta.bbox))
                    .or_else(|| manifest.foreground_bbox());
                if let Some(b) = bb {
                    let roi = manifest.load_roi(&objects_dir, b)?;
                    let fg: Vec<bool> = roi
                        .data
                        .iter()
                        .map(|&v| filter.is_visible_label(v))
                        .collect();
                    let sp = [
                        manifest.geometry.spacing[0] as f32,
                        manifest.geometry.spacing[1] as f32,
                        manifest.geometry.spacing[2] as f32,
                    ];
                    let phi = sdf_3d(&fg, roi.size(), sp);
                    let th = estimate_thickness_3d(&fg, &phi, roi.size(), sp, 6.0);
                    Some((b, th, 5.0))
                } else {
                    None
                }
            }
            RenderMode::Leak => {
                let bb = filter
                    .clip_box
                    .or_else(|| selection.and_then(|s| s.meta.bbox))
                    .or_else(|| manifest.foreground_bbox());
                if let Some(b) = bb {
                    let roi = manifest.load_roi(&objects_dir, b)?;
                    let fg: Vec<bool> = roi
                        .data
                        .iter()
                        .map(|&v| filter.is_visible_label(v))
                        .collect();
                    let leak = compute_leak_field(&fg, roi.size());
                    Some((b, leak, 40.0))
                } else {
                    None
                }
            }
            _ => None,
        };

        let claims = if mode == RenderMode::Claims {
            list_claims(ws)?
        } else {
            Vec::new()
        };

        let mut branch_dirty_chunks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut branch_names = Vec::new();
        if mode == RenderMode::Branches {
            let refs = ws.list_branch_refs()?;
            for b in refs {
                if b.name == "main" {
                    continue;
                }
                let b_idx = branch_names.len();
                branch_names.push(b.name.clone());
                let base_m = ws.manifest(b.base)?;
                let head_m = ws.manifest(b.head)?;
                for (ci, (a, c)) in base_m.chunks.iter().zip(head_m.chunks.iter()).enumerate() {
                    if !a.eq_content(c) {
                        branch_dirty_chunks.entry(ci).or_default().push(b_idx);
                    }
                }
            }
        }

        Ok(Self {
            manifest,
            chunks,
            submasks,
            surface: OnceLock::new(),
            filter,
            label_colors,
            selection_mask,
            diff_scene,
            scalar_overlay,
            claims,
            branch_dirty_chunks,
            branch_names,
        })
    }

    #[inline]
    pub fn sample_raw(&self, x: i32, y: i32, z: i32) -> u16 {
        let d = self.manifest.geometry.dimensions;
        if x < 0 || y < 0 || z < 0 || x >= d[0] as i32 || y >= d[1] as i32 || z >= d[2] as i32 {
            return 0;
        }
        let ux = x as u32;
        let uy = y as u32;
        let uz = z as u32;
        let cidx = self.manifest.chunk_index(ux >> 5, uy >> 5, uz >> 5);
        match &self.chunks[cidx] {
            None => 0,
            Some(c) => c.get((ux & 31) as usize, (uy & 31) as usize, (uz & 31) as usize),
        }
    }

    #[inline]
    pub fn is_opaque_at(&self, x: i32, y: i32, z: i32) -> bool {
        let v = self.sample_raw(x, y, z);
        if !self.filter.is_visible_label(v) || self.filter.is_ghost(v) {
            return false;
        }
        if self.filter.clip_box.is_none()
            && self.filter.cut_plane.is_none()
            && self.filter.clip_sphere_world.is_none()
        {
            return true;
        }
        let wp = self.manifest.geometry.voxel_to_world_vec(DVec3::new(
            f64::from(x),
            f64::from(y),
            f64::from(z),
        ));
        self.filter.passes_spatial(x as u32, y as u32, z as u32, wp)
    }

    /// 3x3x3 Gaussian-weighted occupancy gradient normal (outward pointing, in voxel space).
    pub fn smooth_normal_voxel(&self, x: i32, y: i32, z: i32, fallback: DVec3) -> DVec3 {
        let mut g = DVec3::ZERO;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    if self.is_opaque_at(x + dx, y + dy, z + dz) {
                        let w = match dx.abs() + dy.abs() + dz.abs() {
                            1 => 4.0,
                            2 => 2.0,
                            _ => 1.0,
                        };
                        g -= DVec3::new(f64::from(dx), f64::from(dy), f64::from(dz)) * w;
                    }
                }
            }
        }
        if g.length_squared() > 1e-6 {
            g.normalize()
        } else {
            fallback
        }
    }

    /// Short-range volumetric ambient occlusion (6 + 8 diagonal samples over 1..=4 voxels).
    fn ambient_occlusion(&self, x: i32, y: i32, z: i32, n: DVec3) -> f32 {
        const DIRS: &[[f64; 3]] = &[
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.577, 0.577, 0.577],
            [-0.577, 0.577, 0.577],
            [0.577, -0.577, 0.577],
            [0.577, 0.577, -0.577],
            [-0.577, -0.577, 0.577],
            [-0.577, 0.577, -0.577],
            [0.577, -0.577, -0.577],
            [-0.577, -0.577, -0.577],
        ];
        let mut occ = 0.0f32;
        let mut total = 0.0f32;
        for &d in DIRS {
            let dv = DVec3::from_array(d);
            if dv.dot(n) <= 0.05 {
                continue;
            }
            total += 1.0;
            for step in [1.5, 3.0, 5.0] {
                let sx = (f64::from(x) + dv.x * step).round() as i32;
                let sy = (f64::from(y) + dv.y * step).round() as i32;
                let sz = (f64::from(z) + dv.z * step).round() as i32;
                if self.is_opaque_at(sx, sy, sz) {
                    occ += if step < 2.0 {
                        1.0
                    } else if step < 4.0 {
                        0.6
                    } else {
                        0.3
                    };
                    break;
                }
            }
        }
        if total <= 0.0 {
            1.0
        } else {
            (1.0 - (occ / total) * 0.65).clamp(0.32, 1.0)
        }
    }

    /// Fast 2-level brick-skipped 3D DDA raycast in voxel space.
    pub fn trace_ray(&self, origin_world: DVec3, dir_world: DVec3) -> Option<RayHit> {
        let ro = self.manifest.geometry.world_to_voxel_vec(origin_world);
        let rd_raw = self.manifest.geometry.world_dir_to_voxel(dir_world);
        let rd_len = rd_raw.length();
        if rd_len < 1e-12 {
            return None;
        }
        let rd = rd_raw / rd_len;
        let d = self.manifest.geometry.dimensions;

        let bmin = DVec3::new(-0.5, -0.5, -0.5);
        let bmax = DVec3::new(
            f64::from(d[0]) - 0.5,
            f64::from(d[1]) - 0.5,
            f64::from(d[2]) - 0.5,
        );
        let (mut t_enter, t_exit) = intersect_aabb(ro, rd, bmin, bmax)?;
        t_enter = t_enter.max(0.0);

        let inv_rd = DVec3::new(
            if rd.x.abs() > 1e-12 {
                1.0 / rd.x
            } else {
                f64::INFINITY
            },
            if rd.y.abs() > 1e-12 {
                1.0 / rd.y
            } else {
                f64::INFINITY
            },
            if rd.z.abs() > 1e-12 {
                1.0 / rd.z
            } else {
                f64::INFINITY
            },
        );
        let step_x = if rd.x >= 0.0 { 1i32 } else { -1i32 };
        let step_y = if rd.y >= 0.0 { 1i32 } else { -1i32 };
        let step_z = if rd.z >= 0.0 { 1i32 } else { -1i32 };

        let mut t = t_enter + 1e-5;
        let mut p = ro + rd * t;
        let mut vx = (p.x + 0.5).floor() as i32;
        let mut vy = (p.y + 0.5).floor() as i32;
        let mut vz = (p.z + 0.5).floor() as i32;
        vx = vx.clamp(0, d[0] as i32 - 1);
        vy = vy.clamp(0, d[1] as i32 - 1);
        vz = vz.clamp(0, d[2] as i32 - 1);

        let mut face_normal = -rd;
        let mut ghost_acc = 0.0f32;
        let mut ghost_rgb = [0.0f32; 3];
        let max_iters = (d[0] + d[1] + d[2]) as usize * 3;

        for _ in 0..max_iters {
            if vx < 0
                || vy < 0
                || vz < 0
                || vx >= d[0] as i32
                || vy >= d[1] as i32
                || vz >= d[2] as i32
                || t > t_exit + 1e-3
            {
                break;
            }
            let cx = (vx as u32) >> 5;
            let cy = (vy as u32) >> 5;
            let cz = (vz as u32) >> 5;
            let cidx = self.manifest.chunk_index(cx, cy, cz);

            if self.chunks[cidx].is_none() {
                // Skip whole empty 32^3 chunk!
                let (nt, nrm) = step_out_of_cell(
                    ro,
                    inv_rd,
                    step_x,
                    step_y,
                    step_z,
                    (cx * 32) as f64 - 0.5,
                    (cy * 32) as f64 - 0.5,
                    (cz * 32) as f64 - 0.5,
                    32.0,
                );
                t = nt + 1e-5;
                p = ro + rd * t;
                vx = (p.x + 0.5).floor() as i32;
                vy = (p.y + 0.5).floor() as i32;
                vz = (p.z + 0.5).floor() as i32;
                face_normal = nrm;
                continue;
            }

            let lx = (vx as u32) & 31;
            let ly = (vy as u32) & 31;
            let lz = (vz as u32) & 31;
            let bx = lx >> 3;
            let by = ly >> 3;
            let bz = lz >> 3;
            let sbit = 1u64 << (bx + 4 * (by + 4 * bz));
            if (self.submasks[cidx] & sbit) == 0 {
                // Skip whole empty 8^3 sub-brick!
                let (nt, nrm) = step_out_of_cell(
                    ro,
                    inv_rd,
                    step_x,
                    step_y,
                    step_z,
                    (cx * 32 + bx * 8) as f64 - 0.5,
                    (cy * 32 + by * 8) as f64 - 0.5,
                    (cz * 32 + bz * 8) as f64 - 0.5,
                    8.0,
                );
                t = nt + 1e-5;
                p = ro + rd * t;
                vx = (p.x + 0.5).floor() as i32;
                vy = (p.y + 0.5).floor() as i32;
                vz = (p.z + 0.5).floor() as i32;
                face_normal = nrm;
                continue;
            }

            // Inside active 8^3 sub-brick: check exact voxel!
            let lbl =
                self.chunks[cidx]
                    .as_ref()
                    .unwrap()
                    .get(lx as usize, ly as usize, lz as usize);
            if self.filter.is_visible_label(lbl) {
                let hit_vox_f = ro + rd * t;
                let hit_world = self.manifest.geometry.voxel_to_world_vec(hit_vox_f);
                if self
                    .filter
                    .passes_spatial(vx as u32, vy as u32, vz as u32, hit_world)
                {
                    if self.filter.is_ghost(lbl) {
                        if ghost_acc < 0.35 {
                            let c = self
                                .label_colors
                                .get(&lbl)
                                .copied()
                                .unwrap_or_else(|| default_label_color(lbl));
                            let a = 0.08f32;
                            for k in 0..3 {
                                ghost_rgb[k] += (c[k] as f32 / 255.0) * a * (1.0 - ghost_acc);
                            }
                            ghost_acc += a;
                        }
                    } else {
                        let adj = [
                            (vx + face_normal.x.round() as i32).clamp(0, d[0] as i32 - 1) as u32,
                            (vy + face_normal.y.round() as i32).clamp(0, d[1] as i32 - 1) as u32,
                            (vz + face_normal.z.round() as i32).clamp(0, d[2] as i32 - 1) as u32,
                        ];
                        return Some(RayHit {
                            voxel: [vx as u32, vy as u32, vz as u32],
                            adjacent_air: adj,
                            hit_voxel_f: hit_vox_f,
                            hit_world,
                            label: lbl,
                            face_normal_voxel: face_normal,
                            t_vox: t,
                            ghost_acc,
                            ghost_rgb,
                        });
                    }
                }
            }

            // Step 1 voxel forward!
            let (nt, nrm) = step_out_of_cell(
                ro,
                inv_rd,
                step_x,
                step_y,
                step_z,
                f64::from(vx) - 0.5,
                f64::from(vy) - 0.5,
                f64::from(vz) - 0.5,
                1.0,
            );
            t = nt + 1e-5;
            if nrm.x != 0.0 {
                vx += step_x;
            } else if nrm.y != 0.0 {
                vy += step_y;
            } else {
                vz += step_z;
            }
            face_normal = nrm;
        }

        if ghost_acc > 0.01 {
            return Some(RayHit {
                voxel: [0, 0, 0],
                adjacent_air: [0, 0, 0],
                hit_voxel_f: DVec3::ZERO,
                hit_world: DVec3::ZERO,
                label: 0,
                face_normal_voxel: DVec3::Z,
                t_vox: f64::INFINITY,
                ghost_acc,
                ghost_rgb,
            });
        }
        None
    }

    pub fn render_tile(&self, cam: &Camera, mode: RenderMode) -> RgbaImage {
        let w = cam.width as usize;
        let h = cam.height as usize;
        let (right, up, fwd) = cam.basis();
        let view_dir_w = -fwd;

        // Lighting directions in RAS+ world space.
        let (key_dir, fill_dir, rim_dir) = if mode == RenderMode::Raking {
            // Harsh low-angle grazing light (mostly horizontal / slightly from above) to make
            // slice stair-step terraces cast strong shading bands!
            let key = (right * 0.65 + up * 0.72 + view_dir_w * 0.24).normalize();
            let fill = (-right * 0.7 - up * 0.3 + view_dir_w * 0.15).normalize();
            let rim = (-up * 0.8 + view_dir_w * 0.3).normalize();
            (key, fill, rim)
        } else {
            let key = (right * 0.45 + up * 0.55 + view_dir_w * 0.70).normalize();
            let fill = (-right * 0.6 + up * 0.15 + view_dir_w * 0.5).normalize();
            let rim = (-up * 0.5 + right * 0.3 - view_dir_w * 0.2).normalize();
            (key, fill, rim)
        };

        let mut pixels = vec![0u8; w * h * 4];
        pixels
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(py, row)| {
                for px in 0..w {
                    let (ro, rd) = cam.pixel_to_ray(px as f64, py as f64);
                    let mut rgb = [
                        BG_RGB[0] as f32 / 255.0,
                        BG_RGB[1] as f32 / 255.0,
                        BG_RGB[2] as f32 / 255.0,
                    ];

                    let primary = if mode == RenderMode::Smooth {
                        self.trace_surface(ro, rd)
                    } else {
                        self.trace_ray(ro, rd)
                    };
                    let secondary = if mode == RenderMode::Diff {
                        self.diff_scene.as_ref().and_then(|ds| ds.trace_ray(ro, rd))
                    } else {
                        None
                    };

                    // In Diff mode, show whichever surface is closer (removed from old rev in red,
                    // added in new rev in green, relabeled in amber).
                    let chosen: Option<(RayHit, bool, u16)> = match (primary, secondary) {
                        (Some(h_new), Some(h_old)) => {
                            if h_new.label == 0 && h_old.label > 0 {
                                Some((h_old, true, 0))
                            } else if h_old.t_vox + 0.15 < h_new.t_vox && h_old.label > 0 {
                                // Old voxel was closer -> removed!
                                Some((h_old, true, h_old.label))
                            } else {
                                let old_at_new = self
                                    .diff_scene
                                    .as_ref()
                                    .map(|ds| {
                                        ds.sample_raw(
                                            h_new.voxel[0] as i32,
                                            h_new.voxel[1] as i32,
                                            h_new.voxel[2] as i32,
                                        )
                                    })
                                    .unwrap_or(h_new.label);
                                Some((h_new, false, old_at_new))
                            }
                        }
                        (Some(h_new), None) => Some((h_new, false, 0)),
                        (None, Some(h_old)) if h_old.label > 0 => Some((h_old, true, h_old.label)),
                        _ => None,
                    };

                    if let Some((hit, is_removed, other_lbl)) = chosen {
                        if hit.label == 0 {
                            // Pure ghost ray
                            for (dst, &g) in rgb.iter_mut().zip(hit.ghost_rgb.iter()) {
                                *dst = *dst * (1.0 - hit.ghost_acc) + g;
                            }
                        } else {
                            let scene_for_n = if is_removed {
                                self.diff_scene.as_deref().unwrap_or(self)
                            } else {
                                self
                            };
                            let n_vox = if mode == RenderMode::Voxel {
                                hit.face_normal_voxel
                            } else if mode == RenderMode::Smooth {
                                self.surface_normal(hit.hit_voxel_f, hit.face_normal_voxel)
                            } else {
                                scene_for_n.smooth_normal_voxel(
                                    hit.voxel[0] as i32,
                                    hit.voxel[1] as i32,
                                    hit.voxel[2] as i32,
                                    hit.face_normal_voxel,
                                )
                            };
                            let n_w = self
                                .manifest
                                .geometry
                                .voxel_dir_to_world(n_vox)
                                .normalize_or_zero();
                            let n_w = if n_w.dot(view_dir_w) < 0.0 { -n_w } else { n_w };

                            let mut base = self.base_color(&hit, mode, is_removed, other_lbl);
                            if mode == RenderMode::Voxel {
                                // Subtle crisp edge bevel darkening so every voxel step stands out.
                                let fx = (hit.hit_voxel_f.x + 0.5).fract().abs();
                                let fy = (hit.hit_voxel_f.y + 0.5).fract().abs();
                                let fz = (hit.hit_voxel_f.z + 0.5).fract().abs();
                                let near_edge = [fx, fy, fz]
                                    .iter()
                                    .filter(|&&f| f < 0.07 || f > 0.93)
                                    .count()
                                    >= 2;
                                if near_edge {
                                    for c in &mut base {
                                        *c *= 0.78;
                                    }
                                }
                            }

                            let ao = if mode == RenderMode::Voxel {
                                1.0
                            } else if mode == RenderMode::Smooth {
                                self.surface_occlusion(hit.hit_voxel_f, n_vox)
                            } else {
                                scene_for_n.ambient_occlusion(
                                    hit.voxel[0] as i32,
                                    hit.voxel[1] as i32,
                                    hit.voxel[2] as i32,
                                    n_vox,
                                )
                            };

                            let ndl_key = n_w.dot(key_dir).max(0.0) as f32;
                            let ndl_fill = n_w.dot(fill_dir).max(0.0) as f32;
                            let ndl_rim = n_w.dot(rim_dir).max(0.0) as f32;
                            let half_v = (key_dir + view_dir_w).normalize_or_zero();
                            let spec = if mode == RenderMode::Raking {
                                (n_w.dot(half_v).max(0.0) as f32).powf(28.0) * 0.28
                            } else {
                                (n_w.dot(half_v).max(0.0) as f32).powf(24.0) * 0.12
                            };

                            let diffuse = if mode == RenderMode::Raking {
                                0.10 * ao + 0.88 * ndl_key * ao + 0.12 * ndl_fill
                            } else {
                                0.18 * ao + 0.72 * ndl_key * ao + 0.22 * ndl_fill + 0.08 * ndl_rim
                            };

                            for k in 0..3 {
                                let shaded = (base[k] * diffuse + spec).clamp(0.0, 1.0);
                                rgb[k] = shaded * (1.0 - hit.ghost_acc) + hit.ghost_rgb[k];
                            }
                        }
                    }

                    let off = px * 4;
                    row[off] = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                    row[off + 1] = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                    row[off + 2] = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                    row[off + 3] = 255;
                }
            });

        RgbaImage {
            width: cam.width,
            height: cam.height,
            pixels,
        }
    }

    fn base_color(
        &self,
        hit: &RayHit,
        mode: RenderMode,
        is_removed: bool,
        other_lbl: u16,
    ) -> [f32; 3] {
        match mode {
            RenderMode::Smooth | RenderMode::Raking | RenderMode::Voxel => CLAY_RGB,
            RenderMode::Labels => {
                let c = self
                    .label_colors
                    .get(&hit.label)
                    .copied()
                    .unwrap_or_else(|| default_label_color(hit.label));
                [
                    c[0] as f32 / 255.0,
                    c[1] as f32 / 255.0,
                    c[2] as f32 / 255.0,
                ]
            }
            RenderMode::Selection => {
                if let Some((bb, ref mask)) = self.selection_mask
                    && bb.contains(hit.voxel)
                {
                    let s = bb.size();
                    let lx = (hit.voxel[0] - bb.min[0]) as usize;
                    let ly = (hit.voxel[1] - bb.min[1]) as usize;
                    let lz = (hit.voxel[2] - bb.min[2]) as usize;
                    if mask[lx + s[0] as usize * (ly + s[1] as usize * lz)] {
                        return [1.0, 0.50, 0.12];
                    }
                }
                [0.62, 0.64, 0.68]
            }
            RenderMode::Diff => {
                if is_removed {
                    [0.92, 0.25, 0.25] // red = removed
                } else if other_lbl == 0 {
                    [0.22, 0.88, 0.38] // green = added
                } else if other_lbl != hit.label {
                    [0.96, 0.76, 0.22] // amber = relabeled
                } else {
                    [0.68, 0.68, 0.70] // unchanged
                }
            }
            RenderMode::Jumps => {
                let v = self.sample_overlay(hit.voxel);
                if v < 1.5 {
                    [0.66, 0.68, 0.72]
                } else if v < 2.5 {
                    [0.98, 0.86, 0.24] // 2-vox jump = yellow
                } else if v < 3.5 {
                    [0.98, 0.50, 0.14] // 3-vox jump = orange
                } else {
                    [0.92, 0.14, 0.18] // 4+ jump = crimson
                }
            }
            RenderMode::Thickness => {
                let v = self.sample_overlay(hit.voxel);
                if v <= 0.01 {
                    CLAY_RGB
                } else if v < 1.0 {
                    [0.92, 0.16, 0.20]
                } else if v < 2.0 {
                    [0.98, 0.60, 0.16]
                } else if v < 3.5 {
                    [0.94, 0.88, 0.30]
                } else {
                    [0.45, 0.70, 0.90]
                }
            }
            RenderMode::Leak => {
                let v = self.sample_overlay(hit.voxel);
                if v <= 0.0 {
                    [0.14, 0.12, 0.20]
                } else {
                    let t = (v / 40.0).clamp(0.0, 1.0);
                    heat_palette(1.0 - t)
                }
            }
            RenderMode::Claims => {
                for (i, c) in self.claims.iter().enumerate() {
                    let in_box = c.box_ijk.map(|b| b.contains(hit.voxel)).unwrap_or(true);
                    let in_lbl = c.labels.is_empty() || c.labels.contains(&hit.label);
                    if in_box && in_lbl {
                        let col = default_label_color((i as u16) + 2);
                        return [
                            col[0] as f32 / 255.0,
                            col[1] as f32 / 255.0,
                            col[2] as f32 / 255.0,
                        ];
                    }
                }
                [0.52, 0.54, 0.58]
            }
            RenderMode::Branches => {
                let cidx = self.manifest.chunk_index(
                    hit.voxel[0] >> 5,
                    hit.voxel[1] >> 5,
                    hit.voxel[2] >> 5,
                );
                if let Some(branches) = self.branch_dirty_chunks.get(&cidx) {
                    if branches.len() > 1 {
                        return [0.95, 0.18, 0.85]; // overlap warning magenta
                    }
                    let col = default_label_color((branches[0] as u16) + 2);
                    return [
                        col[0] as f32 / 255.0,
                        col[1] as f32 / 255.0,
                        col[2] as f32 / 255.0,
                    ];
                }
                [0.55, 0.57, 0.60]
            }
        }
    }

    fn sample_overlay(&self, p: [u32; 3]) -> f32 {
        if let Some((bb, ref data, _)) = self.scalar_overlay
            && bb.contains(p)
        {
            let s = bb.size();
            let lx = (p[0] - bb.min[0]) as usize;
            let ly = (p[1] - bb.min[1]) as usize;
            let lz = (p[2] - bb.min[2]) as usize;
            return data[lx + s[0] as usize * (ly + s[1] as usize * lz)];
        }
        0.0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub voxel: [u32; 3],
    pub adjacent_air: [u32; 3],
    pub hit_voxel_f: DVec3,
    pub hit_world: DVec3,
    pub label: u16,
    pub face_normal_voxel: DVec3,
    pub t_vox: f64,
    pub ghost_acc: f32,
    pub ghost_rgb: [f32; 3],
}

pub(super) fn intersect_aabb(ro: DVec3, rd: DVec3, bmin: DVec3, bmax: DVec3) -> Option<(f64, f64)> {
    let mut tmin = f64::NEG_INFINITY;
    let mut tmax = f64::INFINITY;
    for a in 0..3 {
        if rd[a].abs() < 1e-12 {
            if ro[a] < bmin[a] || ro[a] > bmax[a] {
                return None;
            }
        } else {
            let inv = 1.0 / rd[a];
            let mut t0 = (bmin[a] - ro[a]) * inv;
            let mut t1 = (bmax[a] - ro[a]) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
    }
    if tmax < 0.0 { None } else { Some((tmin, tmax)) }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn step_out_of_cell(
    ro: DVec3,
    inv_rd: DVec3,
    sx: i32,
    sy: i32,
    sz: i32,
    x0: f64,
    y0: f64,
    z0: f64,
    size: f64,
) -> (f64, DVec3) {
    let bx = if sx > 0 { x0 + size } else { x0 };
    let by = if sy > 0 { y0 + size } else { y0 };
    let bz = if sz > 0 { z0 + size } else { z0 };
    let tx = if inv_rd.x.is_finite() {
        (bx - ro.x) * inv_rd.x
    } else {
        f64::INFINITY
    };
    let ty = if inv_rd.y.is_finite() {
        (by - ro.y) * inv_rd.y
    } else {
        f64::INFINITY
    };
    let tz = if inv_rd.z.is_finite() {
        (bz - ro.z) * inv_rd.z
    } else {
        f64::INFINITY
    };
    if tx <= ty && tx <= tz {
        (tx, DVec3::new(f64::from(-sx), 0.0, 0.0))
    } else if ty <= tz {
        (ty, DVec3::new(0.0, f64::from(-sy), 0.0))
    } else {
        (tz, DVec3::new(0.0, 0.0, f64::from(-sz)))
    }
}

fn heat_palette(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.33 {
        let u = t / 0.33;
        [0.40 + 0.45 * u, 0.12 + 0.08 * u, 0.55 - 0.35 * u]
    } else if t < 0.66 {
        let u = (t - 0.33) / 0.33;
        [0.85 + 0.13 * u, 0.20 + 0.42 * u, 0.20 - 0.10 * u]
    } else {
        let u = (t - 0.66) / 0.34;
        [0.98, 0.62 + 0.34 * u, 0.10 + 0.65 * u]
    }
}

/// Exterior BFS leak light field: distance from outer ROI faces in air voxels (mapped to adjacent surface).
fn compute_leak_field(fg: &[bool], dims: [usize; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let total = plane * nz;
    let mut dist = vec![-1i32; total];
    let mut q = VecDeque::new();
    let mut seed = |x: usize, y: usize, z: usize| {
        let i = x + nx * (y + ny * z);
        if !fg[i] && dist[i] < 0 {
            dist[i] = 0;
            q.push_back(i);
        }
    };
    for z in 0..nz {
        for y in 0..ny {
            seed(0, y, z);
            if nx > 1 {
                seed(nx - 1, y, z);
            }
        }
    }
    for z in 0..nz {
        for x in 0..nx {
            seed(x, 0, z);
            if ny > 1 {
                seed(x, ny - 1, z);
            }
        }
    }
    for y in 0..ny {
        for x in 0..nx {
            seed(x, y, 0);
            if nz > 1 {
                seed(x, y, nz - 1);
            }
        }
    }
    while let Some(cur) = q.pop_front() {
        let d = dist[cur];
        if d >= 80 {
            continue;
        }
        let x = cur % nx;
        let y = (cur / nx) % ny;
        let z = cur / plane;
        let mut try_p = |ni: usize| {
            if !fg[ni] && dist[ni] < 0 {
                dist[ni] = d + 1;
                q.push_back(ni);
            }
        };
        if x > 0 {
            try_p(cur - 1);
        }
        if x + 1 < nx {
            try_p(cur + 1);
        }
        if y > 0 {
            try_p(cur - nx);
        }
        if y + 1 < ny {
            try_p(cur + nx);
        }
        if z > 0 {
            try_p(cur - plane);
        }
        if z + 1 < nz {
            try_p(cur + plane);
        }
    }
    // Map minimum adjacent air distance onto each foreground surface voxel.
    let mut out = vec![0.0f32; total];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if !fg[i] {
                    continue;
                }
                let mut best = i32::MAX;
                for ni in [
                    (x > 0).then_some(i - 1),
                    (x + 1 < nx).then_some(i + 1),
                    (y > 0).then_some(i - nx),
                    (y + 1 < ny).then_some(i + nx),
                    (z > 0).then_some(i - plane),
                    (z + 1 < nz).then_some(i + plane),
                ]
                .into_iter()
                .flatten()
                {
                    if dist[ni] >= 0 && dist[ni] < best {
                        best = dist[ni];
                    }
                }
                if best < i32::MAX {
                    out[i] = best as f32 + 1.0;
                }
            }
        }
    }
    out
}

/// Automatically select a single exterior camera `(az, el)` that has unobstructed front-facing sight
/// of `target_world` (avoiding upside-down views looking into clipped hollow cavities).
pub fn auto_camera_angles(scene: &RayScene, target_world: DVec3, radius_mm: f64) -> (f64, f64) {
    let candidates = [
        (25.0, 20.0),
        (-25.0, 20.0),
        (0.0, 15.0),
        (0.0, 0.0),
        (35.0, -15.0),
        (-35.0, -15.0),
        (90.0, 15.0),
        (-90.0, 15.0),
        (0.0, 45.0),
        (180.0, 15.0),
        (135.0, 25.0),
        (-135.0, 25.0),
        (0.0, 80.0),
    ];
    let dist = radius_mm * 3.0 + 150.0;
    let mut best = (25.0, 20.0);
    let mut best_score = f64::INFINITY;
    for &(az, el) in &candidates {
        let (to_cam, _) = crate::render::camera::direction_from_angles(az, el);
        let ro = target_world + to_cam * dist;
        let rd = -to_cam;
        if let Some(hit) = scene.trace_ray(ro, rd) {
            let ray_d = (hit.hit_world - ro).length();
            // Penalize rays that shoot through a hollow clipped interior and hit the far back wall!
            let backwall_penalty = if ray_d > dist + 1.0 { 1000.0 } else { 0.0 };
            let angle_penalty = if el.abs() > 60.0 { 25.0 } else { 0.0 };
            let score = (hit.hit_world - target_world).length() + backwall_penalty + angle_penalty;
            if score < best_score {
                best_score = score;
                best = (az, el);
            }
        }
    }
    best
}

/// Unused helper guard for imports.
#[allow(dead_code)]
fn _touch_imports(_: HashSet<u16>, _: usize) {
    let _ = local_index(0, 0, 0);
    let _ = ManifestChunk::Uniform(0);
}
