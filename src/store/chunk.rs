//! `32 x 32 x 32` voxel chunk representation, LZ4 compression, and BLAKE3 content addressing.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{MaskctlError, Result};

pub const CHUNK_SIZE: usize = 32;
pub const CHUNK_VOXELS: usize = CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE;
const CHUNK_MAGIC: &[u8; 4] = b"MCK1";

#[inline]
pub const fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
    lx + CHUNK_SIZE * (ly + CHUNK_SIZE * lz)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkSummary {
    pub nonzero: u32,
    /// Bit `l` is set iff label `l` (for `0 <= l < 64`) appears among valid voxels in this chunk.
    pub label_mask: u64,
    /// Sorted unique labels `>= 64` appearing in this chunk.
    pub extra_labels: Vec<u16>,
    /// Inclusive local min `[lx, ly, lz]` of nonzero voxels (or `[32, 32, 32]` if empty).
    pub min_local: [u8; 3],
    /// Inclusive local max `[lx, ly, lz]` of nonzero voxels (or `[0, 0, 0]` if empty).
    pub max_local: [u8; 3],
}

impl ChunkSummary {
    pub fn empty() -> Self {
        Self {
            nonzero: 0,
            label_mask: 1, // background 0 present
            extra_labels: Vec::new(),
            min_local: [CHUNK_SIZE as u8; 3],
            max_local: [0; 3],
        }
    }

    pub fn has_label(&self, label: u16) -> bool {
        if label < 64 {
            (self.label_mask & (1u64 << label)) != 0
        } else {
            self.extra_labels.binary_search(&label).is_ok()
        }
    }

    pub fn has_any_nonzero(&self) -> bool {
        self.nonzero > 0
    }

    pub fn present_nonzero_labels(&self) -> Vec<u16> {
        let mut out = Vec::new();
        let mut m = self.label_mask & !1u64;
        while m != 0 {
            let tz = m.trailing_zeros() as u16;
            out.push(tz);
            m &= m - 1;
        }
        out.extend_from_slice(&self.extra_labels);
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChunkData {
    Uniform(u16),
    DenseU8(Box<[u8; CHUNK_VOXELS]>),
    DenseU16(Box<[u16; CHUNK_VOXELS]>),
}

impl ChunkData {
    #[inline]
    pub fn get(&self, lx: usize, ly: usize, lz: usize) -> u16 {
        match self {
            Self::Uniform(v) => *v,
            Self::DenseU8(b) => u16::from(b[local_index(lx, ly, lz)]),
            Self::DenseU16(b) => b[local_index(lx, ly, lz)],
        }
    }

    pub fn to_dense_u16(&self) -> Box<[u16; CHUNK_VOXELS]> {
        match self {
            Self::Uniform(v) => Box::new([*v; CHUNK_VOXELS]),
            Self::DenseU8(b) => {
                let mut out = Box::new([0u16; CHUNK_VOXELS]);
                for i in 0..CHUNK_VOXELS {
                    out[i] = u16::from(b[i]);
                }
                out
            }
            Self::DenseU16(b) => b.clone(),
        }
    }

    /// Build compact `ChunkData` + `ChunkSummary` from a `32^3` buffer and valid extents `valid_size`.
    pub fn from_u16_array(
        buf: &[u16; CHUNK_VOXELS],
        valid_size: [usize; 3],
    ) -> (Self, Option<ChunkSummary>) {
        let mut first: Option<u16> = None;
        let mut uniform = true;
        let mut max_lbl = 0u16;
        let mut nonzero = 0u32;
        let mut label_mask = 0u64;
        let mut extra_labels: Vec<u16> = Vec::new();
        let mut min_local = [CHUNK_SIZE as u8; 3];
        let mut max_local = [0u8; 3];

        for lz in 0..valid_size[2] {
            for ly in 0..valid_size[1] {
                let row_base = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                for lx in 0..valid_size[0] {
                    let v = buf[row_base + lx];
                    match first {
                        None => first = Some(v),
                        Some(f) if f != v => uniform = false,
                        _ => {}
                    }
                    if v > max_lbl {
                        max_lbl = v;
                    }
                    if v < 64 {
                        label_mask |= 1u64 << v;
                    } else if let Err(pos) = extra_labels.binary_search(&v) {
                        extra_labels.insert(pos, v);
                    }
                    if v != 0 {
                        nonzero += 1;
                        let x8 = lx as u8;
                        let y8 = ly as u8;
                        let z8 = lz as u8;
                        if x8 < min_local[0] {
                            min_local[0] = x8;
                        }
                        if y8 < min_local[1] {
                            min_local[1] = y8;
                        }
                        if z8 < min_local[2] {
                            min_local[2] = z8;
                        }
                        if x8 > max_local[0] {
                            max_local[0] = x8;
                        }
                        if y8 > max_local[1] {
                            max_local[1] = y8;
                        }
                        if z8 > max_local[2] {
                            max_local[2] = z8;
                        }
                    }
                }
            }
        }

        let fv = first.unwrap_or(0);
        if uniform {
            return (Self::Uniform(fv), None);
        }

        let summary = ChunkSummary {
            nonzero,
            label_mask,
            extra_labels,
            min_local,
            max_local,
        };

        if max_lbl <= 255 {
            let mut out = Box::new([0u8; CHUNK_VOXELS]);
            for lz in 0..valid_size[2] {
                for ly in 0..valid_size[1] {
                    let base = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                    for lx in 0..valid_size[0] {
                        out[base + lx] = buf[base + lx] as u8;
                    }
                }
            }
            (Self::DenseU8(out), Some(summary))
        } else {
            let mut out = Box::new([0u16; CHUNK_VOXELS]);
            for lz in 0..valid_size[2] {
                for ly in 0..valid_size[1] {
                    let base = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                    out[base..base + valid_size[0]]
                        .copy_from_slice(&buf[base..base + valid_size[0]]);
                }
            }
            (Self::DenseU16(out), Some(summary))
        }
    }

    pub fn from_u8_array(
        buf: &[u8; CHUNK_VOXELS],
        valid_size: [usize; 3],
    ) -> (Self, Option<ChunkSummary>) {
        let mut first: Option<u8> = None;
        let mut uniform = true;
        let mut nonzero = 0u32;
        let mut label_mask = 0u64;
        let mut extra_labels: Vec<u16> = Vec::new();
        let mut min_local = [CHUNK_SIZE as u8; 3];
        let mut max_local = [0u8; 3];

        for lz in 0..valid_size[2] {
            for ly in 0..valid_size[1] {
                let row_base = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                for lx in 0..valid_size[0] {
                    let v = buf[row_base + lx];
                    match first {
                        None => first = Some(v),
                        Some(f) if f != v => uniform = false,
                        _ => {}
                    }
                    if v < 64 {
                        label_mask |= 1u64 << v;
                    } else {
                        let vu = u16::from(v);
                        if let Err(pos) = extra_labels.binary_search(&vu) {
                            extra_labels.insert(pos, vu);
                        }
                    }
                    if v != 0 {
                        nonzero += 1;
                        let x8 = lx as u8;
                        let y8 = ly as u8;
                        let z8 = lz as u8;
                        if x8 < min_local[0] {
                            min_local[0] = x8;
                        }
                        if y8 < min_local[1] {
                            min_local[1] = y8;
                        }
                        if z8 < min_local[2] {
                            min_local[2] = z8;
                        }
                        if x8 > max_local[0] {
                            max_local[0] = x8;
                        }
                        if y8 > max_local[1] {
                            max_local[1] = y8;
                        }
                        if z8 > max_local[2] {
                            max_local[2] = z8;
                        }
                    }
                }
            }
        }

        let fv = first.unwrap_or(0);
        if uniform {
            return (Self::Uniform(u16::from(fv)), None);
        }

        let summary = ChunkSummary {
            nonzero,
            label_mask,
            extra_labels,
            min_local,
            max_local,
        };
        let mut out = Box::new([0u8; CHUNK_VOXELS]);
        for lz in 0..valid_size[2] {
            for ly in 0..valid_size[1] {
                let base = CHUNK_SIZE * (ly + CHUNK_SIZE * lz);
                out[base..base + valid_size[0]].copy_from_slice(&buf[base..base + valid_size[0]]);
            }
        }
        (Self::DenseU8(out), Some(summary))
    }

    pub fn encode(&self) -> Result<(Vec<u8>, [u8; 32])> {
        let (kind, raw): (u8, Vec<u8>) = match self {
            Self::Uniform(_) => {
                return Err(MaskctlError::Internal(
                    "Uniform chunks are stored inline in manifests, not as object files".into(),
                ));
            }
            Self::DenseU8(b) => (1, b.as_slice().to_vec()),
            Self::DenseU16(b) => {
                let mut v = Vec::with_capacity(CHUNK_VOXELS * 2);
                for &x in b.iter() {
                    v.extend_from_slice(&x.to_le_bytes());
                }
                (2, v)
            }
        };
        let compressed = lz4_flex::compress_prepend_size(&raw);
        let mut out = Vec::with_capacity(5 + compressed.len());
        out.extend_from_slice(CHUNK_MAGIC);
        out.push(kind);
        out.extend_from_slice(&compressed);
        let hash = *blake3::hash(&out).as_bytes();
        Ok((out, hash))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 5 || &bytes[0..4] != CHUNK_MAGIC {
            return Err(MaskctlError::invalid_format("corrupt chunk object magic"));
        }
        let kind = bytes[4];
        let raw = lz4_flex::decompress_size_prepended(&bytes[5..])
            .map_err(|e| MaskctlError::invalid_format(format!("corrupt LZ4 chunk: {e}")))?;
        match kind {
            1 => {
                if raw.len() != CHUNK_VOXELS {
                    return Err(MaskctlError::invalid_format("corrupt u8 chunk length"));
                }
                let mut arr = Box::new([0u8; CHUNK_VOXELS]);
                arr.copy_from_slice(&raw);
                Ok(Self::DenseU8(arr))
            }
            2 => {
                if raw.len() != CHUNK_VOXELS * 2 {
                    return Err(MaskctlError::invalid_format("corrupt u16 chunk length"));
                }
                let mut arr = Box::new([0u16; CHUNK_VOXELS]);
                for (dst, &c) in arr.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *dst = u16::from_le_bytes(c);
                }
                Ok(Self::DenseU16(arr))
            }
            other => Err(MaskctlError::invalid_format(format!(
                "unknown chunk encoding kind {other}"
            ))),
        }
    }
}

pub fn hash_to_hex(hash: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in hash {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

pub fn hex_to_hash(hex: &str) -> Result<[u8; 32]> {
    if hex.len() != 64 {
        return Err(MaskctlError::invalid_format("expected 64-char hex hash"));
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
            .map_err(|_| MaskctlError::invalid_format("invalid hex hash"))?;
    }
    Ok(out)
}

pub fn object_path(objects_dir: &Path, hash: &[u8; 32]) -> PathBuf {
    let hex = hash_to_hex(hash);
    objects_dir.join(&hex[0..2]).join(format!("{hex}.chk"))
}

/// Atomically persist an encoded chunk into `.maskwork/objects/<hh>/<hash>.chk`.
/// Lock-free and idempotent across concurrent swarm workers.
pub fn write_object(objects_dir: &Path, data: &ChunkData) -> Result<[u8; 32]> {
    let (encoded, hash) = data.encode()?;
    let dst = object_path(objects_dir, &hash);
    if dst.is_file() {
        return Ok(hash);
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
        let mut tmp = tempfile::Builder::new()
            .prefix(".tmp-chk-")
            .tempfile_in(parent)?;
        tmp.write_all(&encoded)?;
        tmp.flush()?;
        match tmp.persist_noclobber(&dst) {
            Ok(_) => {}
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(MaskctlError::Io(e.error)),
        }
    }
    Ok(hash)
}

pub fn read_object(objects_dir: &Path, hash: &[u8; 32]) -> Result<ChunkData> {
    let p = object_path(objects_dir, hash);
    let bytes = fs::read(&p).map_err(|e| {
        MaskctlError::not_found(format!("missing chunk object {}: {e}", hash_to_hex(hash)))
    })?;
    ChunkData::decode(&bytes)
}
