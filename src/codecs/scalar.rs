//! Scalar types shared by every codec: one decoder for label IDs, one for image intensities.

use std::collections::BTreeMap;

use crate::codecs::{StorageDtype, VoxelBuffer};
use crate::error::{MaskctlError, Result};
use crate::geometry::VolumeGeometry;

#[derive(Clone, Copy, Debug)]
pub enum Endian {
    Little,
    Big,
}

impl Endian {
    pub fn i16(self, b: &[u8]) -> i16 {
        let arr = [b[0], b[1]];
        match self {
            Self::Little => i16::from_le_bytes(arr),
            Self::Big => i16::from_be_bytes(arr),
        }
    }
    pub fn u16(self, b: &[u8]) -> u16 {
        let arr = [b[0], b[1]];
        match self {
            Self::Little => u16::from_le_bytes(arr),
            Self::Big => u16::from_be_bytes(arr),
        }
    }
    pub fn i32(self, b: &[u8]) -> i32 {
        let arr = [b[0], b[1], b[2], b[3]];
        match self {
            Self::Little => i32::from_le_bytes(arr),
            Self::Big => i32::from_be_bytes(arr),
        }
    }
    pub fn u32(self, b: &[u8]) -> u32 {
        let arr = [b[0], b[1], b[2], b[3]];
        match self {
            Self::Little => u32::from_le_bytes(arr),
            Self::Big => u32::from_be_bytes(arr),
        }
    }
    pub fn i64(self, b: &[u8]) -> i64 {
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        match self {
            Self::Little => i64::from_le_bytes(arr),
            Self::Big => i64::from_be_bytes(arr),
        }
    }
    pub fn f32(self, b: &[u8]) -> f32 {
        let arr = [b[0], b[1], b[2], b[3]];
        match self {
            Self::Little => f32::from_le_bytes(arr),
            Self::Big => f32::from_be_bytes(arr),
        }
    }
    pub fn f64(self, b: &[u8]) -> f64 {
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        match self {
            Self::Little => f64::from_le_bytes(arr),
            Self::Big => f64::from_be_bytes(arr),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ScalarKind {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    I64,
    F32,
    F64,
}

impl ScalarKind {
    #[inline]
    pub fn decode(self, e: Endian, b: &[u8]) -> f64 {
        match self {
            Self::U8 => f64::from(b[0]),
            Self::I8 => f64::from(b[0] as i8),
            Self::U16 => f64::from(e.u16(b)),
            Self::I16 => f64::from(e.i16(b)),
            Self::U32 => f64::from(e.u32(b)),
            Self::I32 => f64::from(e.i32(b)),
            Self::I64 => e.i64(b) as f64,
            Self::F32 => f64::from(e.f32(b)),
            Self::F64 => e.f64(b),
        }
    }

    pub const fn byte_len(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

/// A volume as stored on disk: undecoded voxel bytes plus how to interpret them.
pub struct RawVolume {
    pub geometry: VolumeGeometry,
    pub scalar: ScalarKind,
    pub endian: Endian,
    pub slope: f64,
    pub inter: f64,
    pub raw: Vec<u8>,
    pub label_names: BTreeMap<u16, String>,
}

impl RawVolume {
    fn voxel_count(&self) -> usize {
        self.raw.len() / self.scalar.byte_len()
    }

    /// `(slope, intercept)` when the file asks for value scaling, `None` for identity.
    fn scale(&self) -> Option<(f64, f64)> {
        let (slope, inter) = (self.slope, self.inter);
        let used = slope.is_finite()
            && slope != 0.0
            && ((slope - 1.0).abs() > 1e-12 || inter.abs() > 1e-12);
        used.then_some((slope, inter))
    }

    #[inline]
    fn value(&self, b: &[u8], scale: Option<(f64, f64)>) -> f64 {
        let v = self.scalar.decode(self.endian, b);
        match scale {
            Some((slope, inter)) => v * slope + inter,
            None => v,
        }
    }

    /// Decode as image intensities, keeping sign and fractions.
    pub fn into_intensities(self) -> (VolumeGeometry, Vec<f32>) {
        let scale = self.scale();
        let vals = self
            .raw
            .chunks_exact(self.scalar.byte_len())
            .map(|b| self.value(b, scale) as f32)
            .collect();
        (self.geometry, vals)
    }

    /// Decode as label IDs; fractional, negative, or out-of-range values are rejected.
    pub fn decode_labels(&mut self) -> Result<(VoxelBuffer, StorageDtype)> {
        let (scalar, endian, scale) = (self.scalar, self.endian, self.scale());

        // Fast path for unscaled uint8 (the overwhelmingly common case for labelmaps!).
        if matches!(scalar, ScalarKind::U8) && scale.is_none() {
            return Ok((
                VoxelBuffer::U8(std::mem::take(&mut self.raw)),
                StorageDtype::U8,
            ));
        }
        // Fast path for unscaled uint16.
        if matches!(scalar, ScalarKind::U16) && scale.is_none() {
            let mut out = Vec::with_capacity(self.voxel_count());
            let mut max_v = 0u16;
            for chunk in self.raw.as_chunks::<2>().0 {
                let v = endian.u16(chunk);
                max_v = max_v.max(v);
                out.push(v);
            }
            return if max_v <= 255 {
                Ok((
                    VoxelBuffer::U8(out.into_iter().map(|v| v as u8).collect()),
                    StorageDtype::U16,
                ))
            } else {
                Ok((VoxelBuffer::U16(out), StorageDtype::U16))
            };
        }

        let mut vals = Vec::with_capacity(self.voxel_count());
        let mut max_v = 0u16;
        for chunk in self.raw.chunks_exact(scalar.byte_len()) {
            let v = self.value(chunk, scale);
            if !v.is_finite() {
                return Err(MaskctlError::invalid_format(
                    "labelmap contains non-finite voxel values",
                ));
            }
            let rounded = v.round();
            if (v - rounded).abs() > 1e-4 {
                return Err(MaskctlError::invalid_format(format!(
                    "labelmap contains non-integer voxel value {v} (fractional probability maps are rejected)"
                )));
            }
            if rounded < 0.0 || rounded > 65535.0 {
                return Err(MaskctlError::invalid_format(format!(
                    "labelmap voxel value {rounded} out of supported range 0..=65535"
                )));
            }
            let iv = rounded as u16;
            max_v = max_v.max(iv);
            vals.push(iv);
        }
        let src = if max_v <= 255 && matches!(scalar, ScalarKind::U8 | ScalarKind::I8) {
            StorageDtype::U8
        } else {
            StorageDtype::U16
        };
        if max_v <= 255 {
            Ok((
                VoxelBuffer::U8(vals.into_iter().map(|v| v as u8).collect()),
                src,
            ))
        } else {
            Ok((VoxelBuffer::U16(vals), src))
        }
    }
}
