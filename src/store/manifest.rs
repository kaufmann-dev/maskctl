//! Revision manifests, ROI extraction, slice extraction, and sparse chunk commits.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::codecs::VoxelBuffer;
use crate::error::{MaskctlError, Result};
use crate::geometry::{VolumeGeometry, VoxelBox};
use crate::store::chunk::{
    CHUNK_SIZE, CHUNK_VOXELS, ChunkData, ChunkSummary, local_index, read_object, write_object,
};

const MANIFEST_MAGIC: &[u8; 4] = b"MMF1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ManifestChunk {
    Uniform(u16),
    Object {
        hash: [u8; 32],
        summary: ChunkSummary,
    },
}

impl ManifestChunk {
    pub fn has_any_nonzero(&self) -> bool {
        match self {
            Self::Uniform(v) => *v != 0,
            Self::Object { summary, .. } => summary.has_any_nonzero(),
        }
    }

    pub fn has_label(&self, label: u16) -> bool {
        match self {
            Self::Uniform(v) => *v == label,
            Self::Object { summary, .. } => summary.has_label(label),
        }
    }

    pub fn eq_content(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Uniform(a), Self::Uniform(b)) => a == b,
            (Self::Object { hash: a, .. }, Self::Object { hash: b, .. }) => a == b,
            _ => false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RevisionManifest {
    pub geometry: VolumeGeometry,
    pub chunk_dims: [u32; 3],
    pub chunks: Vec<ManifestChunk>,
    pub tree_hash: [u8; 32],
}

impl RevisionManifest {
    pub fn chunk_dims_for(dims: [u32; 3]) -> [u32; 3] {
        [
            dims[0].div_ceil(CHUNK_SIZE as u32),
            dims[1].div_ceil(CHUNK_SIZE as u32),
            dims[2].div_ceil(CHUNK_SIZE as u32),
        ]
    }

    #[inline]
    pub fn chunk_index(&self, cx: u32, cy: u32, cz: u32) -> usize {
        (cx + self.chunk_dims[0] * (cy + self.chunk_dims[1] * cz)) as usize
    }

    #[inline]
    pub fn chunk_coords(&self, idx: usize) -> [u32; 3] {
        let idx = idx as u32;
        let nx = self.chunk_dims[0];
        let ny = self.chunk_dims[1];
        let cx = idx % nx;
        let cy = (idx / nx) % ny;
        let cz = idx / (nx * ny);
        [cx, cy, cz]
    }

    pub fn valid_chunk_size(&self, cx: u32, cy: u32, cz: u32) -> [usize; 3] {
        let d = self.geometry.dimensions;
        let vx = (d[0] - cx * CHUNK_SIZE as u32).min(CHUNK_SIZE as u32) as usize;
        let vy = (d[1] - cy * CHUNK_SIZE as u32).min(CHUNK_SIZE as u32) as usize;
        let vz = (d[2] - cz * CHUNK_SIZE as u32).min(CHUNK_SIZE as u32) as usize;
        [vx, vy, vz]
    }

    pub fn compute_tree_hash(geometry: &VolumeGeometry, chunks: &[ManifestChunk]) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        for &d in &geometry.dimensions {
            hasher.update(&d.to_le_bytes());
        }
        for c in chunks {
            match c {
                ManifestChunk::Uniform(v) => {
                    hasher.update(&[0u8]);
                    hasher.update(&v.to_le_bytes());
                }
                ManifestChunk::Object { hash, .. } => {
                    hasher.update(&[1u8]);
                    hasher.update(hash);
                }
            }
        }
        *hasher.finalize().as_bytes()
    }

    pub fn new(geometry: VolumeGeometry, chunks: Vec<ManifestChunk>) -> Self {
        let chunk_dims = Self::chunk_dims_for(geometry.dimensions);
        let tree_hash = Self::compute_tree_hash(&geometry, &chunks);
        Self {
            geometry,
            chunk_dims,
            chunks,
            tree_hash,
        }
    }

    /// Build a manifest from a dense decoded `VoxelBuffer`, compressing non-uniform chunks in parallel.
    pub fn from_voxel_buffer(
        objects_dir: &Path,
        geometry: VolumeGeometry,
        voxels: &VoxelBuffer,
    ) -> Result<Self> {
        let dims = geometry.dimensions;
        let chunk_dims = Self::chunk_dims_for(dims);
        let total = (chunk_dims[0] * chunk_dims[1] * chunk_dims[2]) as usize;
        let nx = dims[0] as usize;
        let ny = dims[1] as usize;

        let chunks: Result<Vec<ManifestChunk>> = (0..total)
            .into_par_iter()
            .map(|cidx| {
                let cidx_u = cidx as u32;
                let cx = cidx_u % chunk_dims[0];
                let cy = (cidx_u / chunk_dims[0]) % chunk_dims[1];
                let cz = cidx_u / (chunk_dims[0] * chunk_dims[1]);
                let x0 = cx as usize * CHUNK_SIZE;
                let y0 = cy as usize * CHUNK_SIZE;
                let z0 = cz as usize * CHUNK_SIZE;
                let vx = (dims[0] as usize - x0).min(CHUNK_SIZE);
                let vy = (dims[1] as usize - y0).min(CHUNK_SIZE);
                let vz = (dims[2] as usize - z0).min(CHUNK_SIZE);

                match voxels {
                    VoxelBuffer::U8(raw) => {
                        let mut buf = [0u8; CHUNK_VOXELS];
                        for lz in 0..vz {
                            let z = z0 + lz;
                            for ly in 0..vy {
                                let y = y0 + ly;
                                let src_off = x0 + nx * (y + ny * z);
                                let dst_off = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                                buf[dst_off..dst_off + vx]
                                    .copy_from_slice(&raw[src_off..src_off + vx]);
                            }
                        }
                        let (data, summary) = ChunkData::from_u8_array(&buf, [vx, vy, vz]);
                        match (data, summary) {
                            (ChunkData::Uniform(v), _) => Ok(ManifestChunk::Uniform(v)),
                            (dense, Some(summary)) => {
                                let hash = write_object(objects_dir, &dense)?;
                                Ok(ManifestChunk::Object { hash, summary })
                            }
                            _ => unreachable!(),
                        }
                    }
                    VoxelBuffer::U16(raw) => {
                        let mut buf = [0u16; CHUNK_VOXELS];
                        for lz in 0..vz {
                            let z = z0 + lz;
                            for ly in 0..vy {
                                let y = y0 + ly;
                                let src_off = x0 + nx * (y + ny * z);
                                let dst_off = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                                buf[dst_off..dst_off + vx]
                                    .copy_from_slice(&raw[src_off..src_off + vx]);
                            }
                        }
                        let (data, summary) = ChunkData::from_u16_array(&buf, [vx, vy, vz]);
                        match (data, summary) {
                            (ChunkData::Uniform(v), _) => Ok(ManifestChunk::Uniform(v)),
                            (dense, Some(summary)) => {
                                let hash = write_object(objects_dir, &dense)?;
                                Ok(ManifestChunk::Object { hash, summary })
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            })
            .collect();

        Ok(Self::new(geometry, chunks?))
    }

    pub fn write_to_file(&self, path: &Path) -> Result<()> {
        let json = serde_json::to_vec(self)?;
        let compressed = lz4_flex::compress_prepend_size(&json);
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let mut tmp = tempfile::Builder::new()
            .prefix(".tmp-manifest-")
            .tempfile_in(parent)?;
        tmp.write_all(MANIFEST_MAGIC)?;
        tmp.write_all(&compressed)?;
        tmp.flush()?;
        tmp.persist(path).map_err(|e| MaskctlError::Io(e.error))?;
        Ok(())
    }

    pub fn read_from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() < 4 || &bytes[0..4] != MANIFEST_MAGIC {
            return Err(MaskctlError::invalid_format("corrupt manifest magic"));
        }
        let json = lz4_flex::decompress_size_prepended(&bytes[4..])
            .map_err(|e| MaskctlError::invalid_format(format!("corrupt manifest LZ4: {e}")))?;
        Ok(serde_json::from_slice(&json)?)
    }

    pub fn load_chunk(&self, objects_dir: &Path, idx: usize) -> Result<ChunkData> {
        match &self.chunks[idx] {
            ManifestChunk::Uniform(v) => Ok(ChunkData::Uniform(*v)),
            ManifestChunk::Object { hash, .. } => read_object(objects_dir, hash),
        }
    }

    /// Reconstruct the complete dense volume in Fortran order (`x + nx*(y + ny*z)`).
    pub fn load_full_volume(&self, objects_dir: &Path) -> Result<VoxelBuffer> {
        let dims = self.geometry.dimensions;
        let nx = dims[0] as usize;
        let ny = dims[1] as usize;
        let nz = dims[2] as usize;
        let total = nx * ny * nz;

        let needs_u16 = self.chunks.iter().any(|c| match c {
            ManifestChunk::Uniform(v) => *v > 255,
            ManifestChunk::Object { summary, .. } => summary.extra_labels.iter().any(|&l| l > 255),
        });

        // Decompress all active chunks in parallel first, then copy cleanly into flat buffer.
        let active: Result<Vec<(usize, ChunkData)>> = self
            .chunks
            .par_iter()
            .enumerate()
            .filter_map(|(idx, c)| match c {
                ManifestChunk::Uniform(0) => None,
                ManifestChunk::Uniform(v) => Some(Ok((idx, ChunkData::Uniform(*v)))),
                ManifestChunk::Object { hash, .. } => {
                    Some(read_object(objects_dir, hash).map(|d| (idx, d)))
                }
            })
            .collect();
        let active = active?;

        if !needs_u16 {
            let mut out = vec![0u8; total];
            for (cidx, data) in active {
                let [cx, cy, cz] = self.chunk_coords(cidx);
                let [vx, vy, vz] = self.valid_chunk_size(cx, cy, cz);
                let x0 = cx as usize * CHUNK_SIZE;
                let y0 = cy as usize * CHUNK_SIZE;
                let z0 = cz as usize * CHUNK_SIZE;
                match data {
                    ChunkData::Uniform(v) => {
                        let vb = v as u8;
                        for lz in 0..vz {
                            for ly in 0..vy {
                                let off = x0 + nx * ((y0 + ly) + ny * (z0 + lz));
                                out[off..off + vx].fill(vb);
                            }
                        }
                    }
                    ChunkData::DenseU8(b) => {
                        for lz in 0..vz {
                            for ly in 0..vy {
                                let dst = x0 + nx * ((y0 + ly) + ny * (z0 + lz));
                                let src = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                                out[dst..dst + vx].copy_from_slice(&b[src..src + vx]);
                            }
                        }
                    }
                    ChunkData::DenseU16(b) => {
                        for lz in 0..vz {
                            for ly in 0..vy {
                                let dst = x0 + nx * ((y0 + ly) + ny * (z0 + lz));
                                let src = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                                for lx in 0..vx {
                                    out[dst + lx] = b[src + lx] as u8;
                                }
                            }
                        }
                    }
                }
            }
            Ok(VoxelBuffer::U8(out))
        } else {
            let mut out = vec![0u16; total];
            for (cidx, data) in active {
                let [cx, cy, cz] = self.chunk_coords(cidx);
                let [vx, vy, vz] = self.valid_chunk_size(cx, cy, cz);
                let x0 = cx as usize * CHUNK_SIZE;
                let y0 = cy as usize * CHUNK_SIZE;
                let z0 = cz as usize * CHUNK_SIZE;
                match data {
                    ChunkData::Uniform(v) => {
                        for lz in 0..vz {
                            for ly in 0..vy {
                                let off = x0 + nx * ((y0 + ly) + ny * (z0 + lz));
                                out[off..off + vx].fill(v);
                            }
                        }
                    }
                    ChunkData::DenseU8(b) => {
                        for lz in 0..vz {
                            for ly in 0..vy {
                                let dst = x0 + nx * ((y0 + ly) + ny * (z0 + lz));
                                let src = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                                for lx in 0..vx {
                                    out[dst + lx] = u16::from(b[src + lx]);
                                }
                            }
                        }
                    }
                    ChunkData::DenseU16(b) => {
                        for lz in 0..vz {
                            for ly in 0..vy {
                                let dst = x0 + nx * ((y0 + ly) + ny * (z0 + lz));
                                let src = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                                out[dst..dst + vx].copy_from_slice(&b[src..src + vx]);
                            }
                        }
                    }
                }
            }
            Ok(VoxelBuffer::U16(out))
        }
    }

    /// Compute exact per-label voxel counts and bounding boxes directly from chunks in parallel.
    pub fn label_stats(&self, objects_dir: &Path) -> Result<BTreeMap<u16, (u64, VoxelBox)>> {
        let partial: Result<Vec<BTreeMap<u16, (u64, VoxelBox)>>> = self
            .chunks
            .par_iter()
            .enumerate()
            .filter(|(_, c)| c.has_any_nonzero())
            .map(|(cidx, c)| {
                let [cx, cy, cz] = self.chunk_coords(cidx);
                let [vx, vy, vz] = self.valid_chunk_size(cx, cy, cz);
                let x0 = cx * CHUNK_SIZE as u32;
                let y0 = cy * CHUNK_SIZE as u32;
                let z0 = cz * CHUNK_SIZE as u32;
                let mut local: BTreeMap<u16, (u64, VoxelBox)> = BTreeMap::new();
                match c {
                    ManifestChunk::Uniform(v) if *v != 0 => {
                        let cnt = (vx * vy * vz) as u64;
                        let bb = VoxelBox {
                            min: [x0, y0, z0],
                            max: [x0 + vx as u32 - 1, y0 + vy as u32 - 1, z0 + vz as u32 - 1],
                        };
                        local.insert(*v, (cnt, bb));
                    }
                    ManifestChunk::Object { hash, summary } => {
                        // Fast path: if only one nonzero label is present in the chunk, use its
                        // manifest summary without decompressing!
                        let nz_labels = summary.present_nonzero_labels();
                        if nz_labels.len() == 1 {
                            let lbl = nz_labels[0];
                            let bb = VoxelBox {
                                min: [
                                    x0 + u32::from(summary.min_local[0]),
                                    y0 + u32::from(summary.min_local[1]),
                                    z0 + u32::from(summary.min_local[2]),
                                ],
                                max: [
                                    x0 + u32::from(summary.max_local[0]),
                                    y0 + u32::from(summary.max_local[1]),
                                    z0 + u32::from(summary.max_local[2]),
                                ],
                            };
                            local.insert(lbl, (u64::from(summary.nonzero), bb));
                        } else {
                            let data = read_object(objects_dir, hash)?;
                            for lz in 0..vz {
                                for ly in 0..vy {
                                    for lx in 0..vx {
                                        let v = data.get(lx, ly, lz);
                                        if v == 0 {
                                            continue;
                                        }
                                        let p = [x0 + lx as u32, y0 + ly as u32, z0 + lz as u32];
                                        local
                                            .entry(v)
                                            .and_modify(|(cnt, bb)| {
                                                *cnt += 1;
                                                for (a, &pa) in p.iter().enumerate() {
                                                    bb.min[a] = bb.min[a].min(pa);
                                                    bb.max[a] = bb.max[a].max(pa);
                                                }
                                            })
                                            .or_insert((1, VoxelBox { min: p, max: p }));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
                Ok(local)
            })
            .collect();

        let mut merged: BTreeMap<u16, (u64, VoxelBox)> = BTreeMap::new();
        for map in partial? {
            for (lbl, (cnt, bb)) in map {
                merged
                    .entry(lbl)
                    .and_modify(|(mc, mbb)| {
                        *mc += cnt;
                        *mbb = mbb.union(bb);
                    })
                    .or_insert((cnt, bb));
            }
        }
        Ok(merged)
    }

    /// Tight bounding box of all nonzero voxels across the volume (O(chunks), zero decompression!).
    pub fn foreground_bbox(&self) -> Option<VoxelBox> {
        let mut out: Option<VoxelBox> = None;
        for (cidx, c) in self.chunks.iter().enumerate() {
            if !c.has_any_nonzero() {
                continue;
            }
            let [cx, cy, cz] = self.chunk_coords(cidx);
            let [vx, vy, vz] = self.valid_chunk_size(cx, cy, cz);
            let x0 = cx * CHUNK_SIZE as u32;
            let y0 = cy * CHUNK_SIZE as u32;
            let z0 = cz * CHUNK_SIZE as u32;
            let bb = match c {
                ManifestChunk::Uniform(_) => VoxelBox {
                    min: [x0, y0, z0],
                    max: [x0 + vx as u32 - 1, y0 + vy as u32 - 1, z0 + vz as u32 - 1],
                },
                ManifestChunk::Object { summary, .. } => VoxelBox {
                    min: [
                        x0 + u32::from(summary.min_local[0]),
                        y0 + u32::from(summary.min_local[1]),
                        z0 + u32::from(summary.min_local[2]),
                    ],
                    max: [
                        x0 + u32::from(summary.max_local[0]),
                        y0 + u32::from(summary.max_local[1]),
                        z0 + u32::from(summary.max_local[2]),
                    ],
                },
            };
            out = Some(match out {
                None => bb,
                Some(prev) => prev.union(bb),
            });
        }
        out
    }

    /// Extract a contiguous `RoiVolume` covering `roi` (decompressing only overlapping chunks).
    pub fn load_roi(&self, objects_dir: &Path, roi: VoxelBox) -> Result<RoiVolume> {
        let size = roi.size();
        let sx = size[0] as usize;
        let sy = size[1] as usize;
        let sz = size[2] as usize;

        let cx0 = roi.min[0] / CHUNK_SIZE as u32;
        let cy0 = roi.min[1] / CHUNK_SIZE as u32;
        let cz0 = roi.min[2] / CHUNK_SIZE as u32;
        let cx1 = roi.max[0] / CHUNK_SIZE as u32;
        let cy1 = roi.max[1] / CHUNK_SIZE as u32;
        let cz1 = roi.max[2] / CHUNK_SIZE as u32;

        let mut coords = Vec::new();
        for cz in cz0..=cz1 {
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    let cidx = self.chunk_index(cx, cy, cz);
                    if self.chunks[cidx].has_any_nonzero() {
                        coords.push((cx, cy, cz, cidx));
                    }
                }
            }
        }

        let loaded: Result<Vec<(u32, u32, u32, ChunkData)>> = coords
            .into_par_iter()
            .map(|(cx, cy, cz, cidx)| {
                let d = self.load_chunk(objects_dir, cidx)?;
                Ok((cx, cy, cz, d))
            })
            .collect();

        let mut data = vec![0u16; sx * sy * sz];
        for (cx, cy, cz, chunk) in loaded? {
            let x0 = cx * CHUNK_SIZE as u32;
            let y0 = cy * CHUNK_SIZE as u32;
            let z0 = cz * CHUNK_SIZE as u32;
            let ix0 = x0.max(roi.min[0]);
            let iy0 = y0.max(roi.min[1]);
            let iz0 = z0.max(roi.min[2]);
            let ix1 = (x0 + CHUNK_SIZE as u32 - 1).min(roi.max[0]);
            let iy1 = (y0 + CHUNK_SIZE as u32 - 1).min(roi.max[1]);
            let iz1 = (z0 + CHUNK_SIZE as u32 - 1).min(roi.max[2]);
            for z in iz0..=iz1 {
                let lz = (z - z0) as usize;
                let rz = (z - roi.min[2]) as usize;
                for y in iy0..=iy1 {
                    let ly = (y - y0) as usize;
                    let ry = (y - roi.min[1]) as usize;
                    let row_dst = (ix0 - roi.min[0]) as usize + sx * (ry + sy * rz);
                    for x in ix0..=ix1 {
                        let lx = (x - x0) as usize;
                        data[row_dst + (x - ix0) as usize] = chunk.get(lx, ly, lz);
                    }
                }
            }
        }

        Ok(RoiVolume { bbox: roi, data })
    }

    /// Extract a single 2D slice along `axis` (`0=x, 1=y, 2=z`) at integer index `slice_idx`.
    /// Returns `(width, height, pixels_u16)` where:
    /// - axis 0 (X): u = Y, v = Z (`width = ny, height = nz`)
    /// - axis 1 (Y): u = X, v = Z (`width = nx, height = nz`)
    /// - axis 2 (Z): u = X, v = Y (`width = nx, height = ny`)
    pub fn load_slice(
        &self,
        objects_dir: &Path,
        axis: usize,
        slice_idx: u32,
    ) -> Result<(usize, usize, Vec<u16>)> {
        let d = self.geometry.dimensions;
        if axis > 2 || slice_idx >= d[axis] {
            return Err(MaskctlError::usage(format!(
                "slice index {slice_idx} out of bounds for axis {axis} (size {})",
                d[axis.min(2)]
            )));
        }
        let bbox = match axis {
            0 => VoxelBox {
                min: [slice_idx, 0, 0],
                max: [slice_idx, d[1] - 1, d[2] - 1],
            },
            1 => VoxelBox {
                min: [0, slice_idx, 0],
                max: [d[0] - 1, slice_idx, d[2] - 1],
            },
            _ => VoxelBox {
                min: [0, 0, slice_idx],
                max: [d[0] - 1, d[1] - 1, slice_idx],
            },
        };
        let roi = self.load_roi(objects_dir, bbox)?;
        let (w, h) = match axis {
            0 => (d[1] as usize, d[2] as usize),
            1 => (d[0] as usize, d[2] as usize),
            _ => (d[0] as usize, d[1] as usize),
        };
        // RoiVolume stores x fastest, then y, then z; for any single-voxel slice along axis,
        // that ALREADY matches (u, v) row-major order!
        Ok((w, h, roi.data))
    }

    /// Write modified voxels from `roi` onto `self`, persisting ONLY changed chunks in parallel.
    pub fn apply_roi(&self, objects_dir: &Path, roi: &RoiVolume) -> Result<(Self, ChangeStats)> {
        let b = roi.bbox;
        let cx0 = b.min[0] / CHUNK_SIZE as u32;
        let cy0 = b.min[1] / CHUNK_SIZE as u32;
        let cz0 = b.min[2] / CHUNK_SIZE as u32;
        let cx1 = b.max[0] / CHUNK_SIZE as u32;
        let cy1 = b.max[1] / CHUNK_SIZE as u32;
        let cz1 = b.max[2] / CHUNK_SIZE as u32;

        let mut touched_chunks = Vec::new();
        for cz in cz0..=cz1 {
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    touched_chunks.push((cx, cy, cz, self.chunk_index(cx, cy, cz)));
                }
            }
        }

        let size = b.size();
        let sx = size[0] as usize;
        let sy = size[1] as usize;

        struct ChunkUpdate {
            cidx: usize,
            new_chunk: ManifestChunk,
            changed_voxels: u64,
            added: u64,
            removed: u64,
            relabeled: u64,
            changed_bbox: Option<VoxelBox>,
            label_deltas: BTreeMap<u16, i64>,
            touched_labels: Vec<u16>,
        }

        let updates: Result<Vec<Option<ChunkUpdate>>> = touched_chunks
            .into_par_iter()
            .map(|(cx, cy, cz, cidx)| {
                let x0 = cx * CHUNK_SIZE as u32;
                let y0 = cy * CHUNK_SIZE as u32;
                let z0 = cz * CHUNK_SIZE as u32;
                let ix0 = x0.max(b.min[0]);
                let iy0 = y0.max(b.min[1]);
                let iz0 = z0.max(b.min[2]);
                let ix1 = (x0 + CHUNK_SIZE as u32 - 1).min(b.max[0]);
                let iy1 = (y0 + CHUNK_SIZE as u32 - 1).min(b.max[1]);
                let iz1 = (z0 + CHUNK_SIZE as u32 - 1).min(b.max[2]);

                let old_chunk = self.load_chunk(objects_dir, cidx)?;
                let mut buf = old_chunk.to_dense_u16();
                let mut changed_voxels = 0u64;
                let mut added = 0u64;
                let mut removed = 0u64;
                let mut relabeled = 0u64;
                let mut cmin = [u32::MAX; 3];
                let mut cmax = [0u32; 3];
                let mut label_deltas: BTreeMap<u16, i64> = BTreeMap::new();
                let mut touched_labels: Vec<u16> = Vec::new();

                for z in iz0..=iz1 {
                    let lz = (z - z0) as usize;
                    let rz = (z - b.min[2]) as usize;
                    for y in iy0..=iy1 {
                        let ly = (y - y0) as usize;
                        let ry = (y - b.min[1]) as usize;
                        let row_src = (ix0 - b.min[0]) as usize + sx * (ry + sy * rz);
                        for x in ix0..=ix1 {
                            let lx = (x - x0) as usize;
                            let li = local_index(lx, ly, lz);
                            let old_v = buf[li];
                            let new_v = roi.data[row_src + (x - ix0) as usize];
                            if old_v != new_v {
                                buf[li] = new_v;
                                changed_voxels += 1;
                                if old_v == 0 {
                                    added += 1;
                                } else if new_v == 0 {
                                    removed += 1;
                                } else {
                                    relabeled += 1;
                                }
                                if old_v != 0 {
                                    *label_deltas.entry(old_v).or_insert(0) -= 1;
                                    if let Err(pos) = touched_labels.binary_search(&old_v) {
                                        touched_labels.insert(pos, old_v);
                                    }
                                }
                                if new_v != 0 {
                                    *label_deltas.entry(new_v).or_insert(0) += 1;
                                    if let Err(pos) = touched_labels.binary_search(&new_v) {
                                        touched_labels.insert(pos, new_v);
                                    }
                                }
                                cmin[0] = cmin[0].min(x);
                                cmin[1] = cmin[1].min(y);
                                cmin[2] = cmin[2].min(z);
                                cmax[0] = cmax[0].max(x);
                                cmax[1] = cmax[1].max(y);
                                cmax[2] = cmax[2].max(z);
                            }
                        }
                    }
                }

                if changed_voxels == 0 {
                    return Ok(None);
                }

                let valid = self.valid_chunk_size(cx, cy, cz);
                let (data, summary) = ChunkData::from_u16_array(&buf, valid);
                let new_chunk = match (data, summary) {
                    (ChunkData::Uniform(v), _) => ManifestChunk::Uniform(v),
                    (dense, Some(summary)) => {
                        let hash = write_object(objects_dir, &dense)?;
                        ManifestChunk::Object { hash, summary }
                    }
                    _ => unreachable!(),
                };
                Ok(Some(ChunkUpdate {
                    cidx,
                    new_chunk,
                    changed_voxels,
                    added,
                    removed,
                    relabeled,
                    changed_bbox: Some(VoxelBox {
                        min: cmin,
                        max: cmax,
                    }),
                    label_deltas,
                    touched_labels,
                }))
            })
            .collect();

        let mut new_chunks = self.chunks.clone();
        let mut stats = ChangeStats::default();
        for upd in updates?.into_iter().flatten() {
            new_chunks[upd.cidx] = upd.new_chunk;
            stats.changed_chunks += 1;
            stats.changed_voxels += upd.changed_voxels;
            stats.added += upd.added;
            stats.removed += upd.removed;
            stats.relabeled += upd.relabeled;
            if let Some(bb) = upd.changed_bbox {
                stats.changed_bbox = Some(match stats.changed_bbox {
                    None => bb,
                    Some(prev) => prev.union(bb),
                });
            }
            for (lbl, delta) in upd.label_deltas {
                let entry = stats.label_deltas.entry(lbl).or_insert(0);
                *entry += delta;
            }
            for lbl in upd.touched_labels {
                if let Err(pos) = stats.touched_labels.binary_search(&lbl) {
                    stats.touched_labels.insert(pos, lbl);
                }
            }
        }
        stats.label_deltas.retain(|_, v| *v != 0);

        let next = Self::new(self.geometry.clone(), new_chunks);
        Ok((next, stats))
    }
}

/// Dense contiguous `u16` ROI array in Fortran order: `idx(lx, ly, lz) = lx + sx * (ly + sy * lz)`.
#[derive(Clone, Debug)]
pub struct RoiVolume {
    pub bbox: VoxelBox,
    pub data: Vec<u16>,
}

impl RoiVolume {
    pub fn empty(bbox: VoxelBox) -> Self {
        let s = bbox.size();
        Self {
            bbox,
            data: vec![0u16; (s[0] as usize) * (s[1] as usize) * (s[2] as usize)],
        }
    }

    pub fn size(&self) -> [usize; 3] {
        let s = self.bbox.size();
        [s[0] as usize, s[1] as usize, s[2] as usize]
    }

    #[inline]
    pub fn idx(&self, lx: usize, ly: usize, lz: usize) -> usize {
        let s = self.bbox.size();
        lx + s[0] as usize * (ly + s[1] as usize * lz)
    }

    #[inline]
    pub fn get_local(&self, lx: usize, ly: usize, lz: usize) -> u16 {
        self.data[self.idx(lx, ly, lz)]
    }

    #[inline]
    pub fn set_local(&mut self, lx: usize, ly: usize, lz: usize, val: u16) {
        let i = self.idx(lx, ly, lz);
        self.data[i] = val;
    }

    #[inline]
    pub fn get_global(&self, x: u32, y: u32, z: u32) -> Option<u16> {
        if self.bbox.contains([x, y, z]) {
            Some(self.get_local(
                (x - self.bbox.min[0]) as usize,
                (y - self.bbox.min[1]) as usize,
                (z - self.bbox.min[2]) as usize,
            ))
        } else {
            None
        }
    }

    #[inline]
    pub fn set_global(&mut self, x: u32, y: u32, z: u32, val: u16) -> bool {
        if self.bbox.contains([x, y, z]) {
            self.set_local(
                (x - self.bbox.min[0]) as usize,
                (y - self.bbox.min[1]) as usize,
                (z - self.bbox.min[2]) as usize,
                val,
            );
            true
        } else {
            false
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ChangeStats {
    pub changed_chunks: usize,
    pub changed_voxels: u64,
    pub added: u64,
    pub removed: u64,
    pub relabeled: u64,
    pub changed_bbox: Option<VoxelBox>,
    pub label_deltas: BTreeMap<u16, i64>,
    pub touched_labels: Vec<u16>,
    /// Changes undone by `--keep-topology`; `None` when it was not used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_back: Option<u64>,
}
