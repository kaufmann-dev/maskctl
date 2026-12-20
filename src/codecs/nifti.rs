//! Pure-Rust NIfTI-1 and NIfTI-2 codec with Caret XML `LabelTable` support.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

use crate::codecs::{DecodedVolume, StorageDtype, VolumeFormat, VoxelBuffer};
use crate::error::{MaskctlError, Result};
use crate::geometry::{Matrix4, VolumeGeometry};

const NIFTI1_HEADER_SIZE: usize = 348;
const NIFTI2_HEADER_SIZE: usize = 540;
const EXTENDER_SIZE: usize = 4;

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn i16(self, b: &[u8]) -> i16 {
        let arr = [b[0], b[1]];
        match self {
            Self::Little => i16::from_le_bytes(arr),
            Self::Big => i16::from_be_bytes(arr),
        }
    }
    fn u16(self, b: &[u8]) -> u16 {
        let arr = [b[0], b[1]];
        match self {
            Self::Little => u16::from_le_bytes(arr),
            Self::Big => u16::from_be_bytes(arr),
        }
    }
    fn i32(self, b: &[u8]) -> i32 {
        let arr = [b[0], b[1], b[2], b[3]];
        match self {
            Self::Little => i32::from_le_bytes(arr),
            Self::Big => i32::from_be_bytes(arr),
        }
    }
    fn u32(self, b: &[u8]) -> u32 {
        let arr = [b[0], b[1], b[2], b[3]];
        match self {
            Self::Little => u32::from_le_bytes(arr),
            Self::Big => u32::from_be_bytes(arr),
        }
    }
    fn i64(self, b: &[u8]) -> i64 {
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        match self {
            Self::Little => i64::from_le_bytes(arr),
            Self::Big => i64::from_be_bytes(arr),
        }
    }
    fn f32(self, b: &[u8]) -> f32 {
        let arr = [b[0], b[1], b[2], b[3]];
        match self {
            Self::Little => f32::from_le_bytes(arr),
            Self::Big => f32::from_be_bytes(arr),
        }
    }
    fn f64(self, b: &[u8]) -> f64 {
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        match self {
            Self::Little => f64::from_le_bytes(arr),
            Self::Big => f64::from_be_bytes(arr),
        }
    }
}

#[derive(Clone, Copy)]
enum ScalarKind {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    F64,
}

impl ScalarKind {
    fn from_code(datatype: i16, bitpix: i16) -> Result<Self> {
        let (k, expected) = match datatype {
            2 => (Self::U8, 8),
            256 => (Self::I8, 8),
            512 => (Self::U16, 16),
            4 => (Self::I16, 16),
            768 => (Self::U32, 32),
            8 => (Self::I32, 32),
            16 => (Self::F32, 32),
            64 => (Self::F64, 64),
            other => {
                return Err(MaskctlError::invalid_format(format!(
                    "unsupported NIfTI datatype code {other}"
                )));
            }
        };
        if bitpix != expected {
            return Err(MaskctlError::invalid_format(format!(
                "NIfTI datatype {datatype} expects bitpix {expected}, got {bitpix}"
            )));
        }
        Ok(k)
    }

    const fn byte_len(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

fn is_gzip_file(path: &Path) -> Result<bool> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    Ok(n == 2 && magic == [0x1f, 0x8b])
}

pub fn read_nifti(path: &Path, format: VolumeFormat) -> Result<DecodedVolume> {
    let compressed = is_gzip_file(path)?;
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    if compressed {
        let mut gz = GzDecoder::new(reader);
        decode_nifti_stream(&mut gz, format)
    } else {
        let mut r = reader;
        decode_nifti_stream(&mut r, format)
    }
}

fn decode_nifti_stream<R: Read>(r: &mut R, format: VolumeFormat) -> Result<DecodedVolume> {
    let mut first4 = [0u8; 4];
    r.read_exact(&mut first4)
        .map_err(|e| MaskctlError::invalid_format(format!("failed reading NIfTI header: {e}")))?;

    let (is_nifti2, endian, hdr_len) =
        match (i32::from_le_bytes(first4), i32::from_be_bytes(first4)) {
            (348, _) => (false, Endian::Little, NIFTI1_HEADER_SIZE),
            (_, 348) => (false, Endian::Big, NIFTI1_HEADER_SIZE),
            (540, _) => (true, Endian::Little, NIFTI2_HEADER_SIZE),
            (_, 540) => (true, Endian::Big, NIFTI2_HEADER_SIZE),
            _ => {
                return Err(MaskctlError::invalid_format(
                    "not a valid NIfTI-1 or NIfTI-2 header (invalid sizeof_hdr)",
                ));
            }
        };

    let mut hdr = vec![0u8; hdr_len];
    hdr[..4].copy_from_slice(&first4);
    r.read_exact(&mut hdr[4..])
        .map_err(|e| MaskctlError::invalid_format(format!("truncated NIfTI header: {e}")))?;

    let (dims, scalar, vox_offset, slope, inter, affine, units) = if !is_nifti2 {
        parse_nifti1_header(&hdr, endian)?
    } else {
        parse_nifti2_header(&hdr, endian)?
    };

    if vox_offset < hdr_len {
        return Err(MaskctlError::invalid_format(format!(
            "invalid NIfTI vox_offset {vox_offset} < header size {hdr_len}"
        )));
    }

    // Read extender + extensions up to vox_offset.
    let mut label_names = BTreeMap::new();
    let extra_bytes = vox_offset - hdr_len;
    if extra_bytes >= EXTENDER_SIZE {
        let mut ext_buf = vec![0u8; extra_bytes];
        r.read_exact(&mut ext_buf).map_err(|e| {
            MaskctlError::invalid_format(format!("truncated NIfTI extensions: {e}"))
        })?;
        if ext_buf[0] != 0 {
            parse_extensions(&ext_buf[EXTENDER_SIZE..], endian, &mut label_names);
        }
    } else if extra_bytes > 0 {
        let mut skip = vec![0u8; extra_bytes];
        r.read_exact(&mut skip)?;
    }

    let n_vox = usize::try_from(
        u64::from(dims[0])
            .checked_mul(u64::from(dims[1]))
            .and_then(|v| v.checked_mul(u64::from(dims[2])))
            .ok_or_else(|| MaskctlError::invalid_format("NIfTI dimensions overflow"))?,
    )
    .map_err(|_| MaskctlError::invalid_format("NIfTI volume too large for address space"))?;

    let raw_len = n_vox
        .checked_mul(scalar.byte_len())
        .ok_or_else(|| MaskctlError::invalid_format("NIfTI byte size overflow"))?;
    let mut raw = vec![0u8; raw_len];
    r.read_exact(&mut raw)
        .map_err(|e| MaskctlError::invalid_format(format!("truncated NIfTI voxel payload: {e}")))?;

    let (voxels, source_dtype) = decode_voxels(&raw, n_vox, scalar, endian, slope, inter)?;
    let geometry = VolumeGeometry::new(dims, affine, units)?;

    Ok(DecodedVolume {
        format,
        geometry,
        voxels,
        label_names,
        source_dtype,
    })
}

#[allow(clippy::type_complexity)]
fn parse_nifti1_header(
    h: &[u8],
    e: Endian,
) -> Result<([u32; 3], ScalarKind, usize, f64, f64, Matrix4, String)> {
    if &h[344..348] != b"n+1\0" {
        return Err(MaskctlError::invalid_format(
            "only single-file NIfTI-1 (.nii/.nii.gz with magic 'n+1') is supported",
        ));
    }
    let ndim = e.i16(&h[40..42]);
    if ndim < 3 {
        return Err(MaskctlError::invalid_format(format!(
            "expected a 3D NIfTI volume, got {ndim}D"
        )));
    }
    let mut raw_dims = [0i16; 7];
    for i in 0..7 {
        raw_dims[i] = e.i16(&h[42 + i * 2..44 + i * 2]);
    }
    for &extra in &raw_dims[3..(ndim as usize).min(7)] {
        if extra > 1 {
            return Err(MaskctlError::invalid_format(format!(
                "multivolume/4D+ NIfTI inputs are not supported (dim={raw_dims:?})"
            )));
        }
    }
    if raw_dims[0] <= 0 || raw_dims[1] <= 0 || raw_dims[2] <= 0 {
        return Err(MaskctlError::invalid_format(format!(
            "invalid NIfTI dimensions {:?}",
            &raw_dims[..3]
        )));
    }
    let dims = [raw_dims[0] as u32, raw_dims[1] as u32, raw_dims[2] as u32];
    let datatype = e.i16(&h[70..72]);
    let bitpix = e.i16(&h[72..74]);
    let scalar = ScalarKind::from_code(datatype, bitpix)?;

    let pixdim: [f64; 4] = [
        f64::from(e.f32(&h[76..80])),
        f64::from(e.f32(&h[80..84])),
        f64::from(e.f32(&h[84..88])),
        f64::from(e.f32(&h[88..92])),
    ];
    let vox_offset = e.f32(&h[108..112]).round() as usize;
    let slope = f64::from(e.f32(&h[112..116]));
    let inter = f64::from(e.f32(&h[116..120]));
    let xyzt_units = h[123] & 0x07;
    let units = match xyzt_units {
        1 => "m",
        3 => "um",
        _ => "mm",
    }
    .to_string();

    let qform_code = e.i16(&h[252..254]);
    let sform_code = e.i16(&h[254..256]);
    let affine = if sform_code > 0 {
        [
            [
                f64::from(e.f32(&h[280..284])),
                f64::from(e.f32(&h[284..288])),
                f64::from(e.f32(&h[288..292])),
                f64::from(e.f32(&h[292..296])),
            ],
            [
                f64::from(e.f32(&h[296..300])),
                f64::from(e.f32(&h[300..304])),
                f64::from(e.f32(&h[304..308])),
                f64::from(e.f32(&h[308..312])),
            ],
            [
                f64::from(e.f32(&h[312..316])),
                f64::from(e.f32(&h[316..320])),
                f64::from(e.f32(&h[320..324])),
                f64::from(e.f32(&h[324..328])),
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]
    } else if qform_code > 0 {
        let qb = f64::from(e.f32(&h[256..260]));
        let qc = f64::from(e.f32(&h[260..264]));
        let qd = f64::from(e.f32(&h[264..268]));
        let qx = f64::from(e.f32(&h[268..272]));
        let qy = f64::from(e.f32(&h[272..276]));
        let qz = f64::from(e.f32(&h[276..280]));
        qform_to_matrix(qb, qc, qd, [qx, qy, qz], pixdim)
    } else {
        diagonal_affine([
            pixdim[1].abs().max(1.0),
            pixdim[2].abs().max(1.0),
            pixdim[3].abs().max(1.0),
        ])
    };

    Ok((dims, scalar, vox_offset, slope, inter, affine, units))
}

#[allow(clippy::type_complexity)]
fn parse_nifti2_header(
    h: &[u8],
    e: Endian,
) -> Result<([u32; 3], ScalarKind, usize, f64, f64, Matrix4, String)> {
    if &h[4..8] != b"n+2\0" {
        return Err(MaskctlError::invalid_format(
            "only single-file NIfTI-2 ('n+2') is supported",
        ));
    }
    let datatype = e.i16(&h[12..14]);
    let bitpix = e.i16(&h[14..16]);
    let scalar = ScalarKind::from_code(datatype, bitpix)?;
    let ndim = e.i64(&h[16..24]);
    if ndim < 3 {
        return Err(MaskctlError::invalid_format(format!(
            "expected a 3D NIfTI-2 volume, got {ndim}D"
        )));
    }
    let mut raw_dims = [0i64; 7];
    for i in 0..7 {
        raw_dims[i] = e.i64(&h[24 + i * 8..32 + i * 8]);
    }
    for &extra in &raw_dims[3..(ndim as usize).min(7)] {
        if extra > 1 {
            return Err(MaskctlError::invalid_format(
                "multivolume/4D+ NIfTI-2 inputs are not supported",
            ));
        }
    }
    let dims = [
        u32::try_from(raw_dims[0]).map_err(|_| MaskctlError::invalid_format("bad dim[1]"))?,
        u32::try_from(raw_dims[1]).map_err(|_| MaskctlError::invalid_format("bad dim[2]"))?,
        u32::try_from(raw_dims[2]).map_err(|_| MaskctlError::invalid_format("bad dim[3]"))?,
    ];
    let pixdim = [
        e.f64(&h[104..112]),
        e.f64(&h[112..120]),
        e.f64(&h[120..128]),
        e.f64(&h[128..136]),
    ];
    let vox_offset = usize::try_from(e.i64(&h[168..176]))
        .map_err(|_| MaskctlError::invalid_format("invalid NIfTI-2 vox_offset"))?;
    let slope = e.f64(&h[176..184]);
    let inter = e.f64(&h[184..192]);
    let qform_code = e.i32(&h[344..348]);
    let sform_code = e.i32(&h[348..352]);
    let affine = if sform_code > 0 {
        let mut m = [[0.0f64; 4]; 4];
        for (r, row) in m.iter_mut().enumerate().take(3) {
            for (c, cell) in row.iter_mut().enumerate() {
                let off = 400 + (r * 4 + c) * 8;
                *cell = e.f64(&h[off..off + 8]);
            }
        }
        m[3] = [0.0, 0.0, 0.0, 1.0];
        m
    } else if qform_code > 0 {
        let qb = e.f64(&h[352..360]);
        let qc = e.f64(&h[360..368]);
        let qd = e.f64(&h[368..376]);
        let qx = e.f64(&h[376..384]);
        let qy = e.f64(&h[384..392]);
        let qz = e.f64(&h[392..400]);
        qform_to_matrix(qb, qc, qd, [qx, qy, qz], pixdim)
    } else {
        diagonal_affine([
            pixdim[1].abs().max(1.0),
            pixdim[2].abs().max(1.0),
            pixdim[3].abs().max(1.0),
        ])
    };
    let xyzt_units = e.i32(&h[500..504]) & 0x07;
    let units = match xyzt_units {
        1 => "m",
        3 => "um",
        _ => "mm",
    }
    .to_string();
    Ok((dims, scalar, vox_offset, slope, inter, affine, units))
}

fn diagonal_affine(sp: [f64; 3]) -> Matrix4 {
    [
        [sp[0], 0.0, 0.0, 0.0],
        [0.0, sp[1], 0.0, 0.0],
        [0.0, 0.0, sp[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn qform_to_matrix(b: f64, c: f64, d: f64, qoff: [f64; 3], pixdim: [f64; 4]) -> Matrix4 {
    let a = (1.0 - (b * b + c * c + d * d)).max(0.0).sqrt();
    let qfac = if pixdim[0] < 0.0 { -1.0 } else { 1.0 };
    let sx = pixdim[1].abs();
    let sy = pixdim[2].abs();
    let sz = pixdim[3].abs() * qfac;
    let r = [
        [
            a * a + b * b - c * c - d * d,
            2.0 * (b * c - a * d),
            2.0 * (b * d + a * c),
        ],
        [
            2.0 * (b * c + a * d),
            a * a + c * c - b * b - d * d,
            2.0 * (c * d - a * b),
        ],
        [
            2.0 * (b * d - a * c),
            2.0 * (c * d + a * b),
            a * a + d * d - b * b - c * c,
        ],
    ];
    [
        [r[0][0] * sx, r[0][1] * sy, r[0][2] * sz, qoff[0]],
        [r[1][0] * sx, r[1][1] * sy, r[1][2] * sz, qoff[1]],
        [r[2][0] * sx, r[2][1] * sy, r[2][2] * sz, qoff[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Convert an orthogonal upper-left 3x3 affine into NIfTI qform quaternion parameters.
fn matrix_to_qform(m: &Matrix4) -> (f32, f32, f32, [f32; 3], f32) {
    let sp = [
        (m[0][0] * m[0][0] + m[1][0] * m[1][0] + m[2][0] * m[2][0]).sqrt(),
        (m[0][1] * m[0][1] + m[1][1] * m[1][1] + m[2][1] * m[2][1]).sqrt(),
        (m[0][2] * m[0][2] + m[1][2] * m[1][2] + m[2][2] * m[2][2]).sqrt(),
    ];
    let mut r = [
        [m[0][0] / sp[0], m[0][1] / sp[1], m[0][2] / sp[2]],
        [m[1][0] / sp[0], m[1][1] / sp[1], m[1][2] / sp[2]],
        [m[2][0] / sp[0], m[2][1] / sp[1], m[2][2] / sp[2]],
    ];
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    let qfac = if det < 0.0 {
        r[0][2] = -r[0][2];
        r[1][2] = -r[1][2];
        r[2][2] = -r[2][2];
        -1.0f32
    } else {
        1.0f32
    };

    let trace = r[0][0] + r[1][1] + r[2][2] + 1.0;
    let (a, b, c, d) = if trace > 0.5 {
        let a = 0.5 * trace.sqrt();
        let f = 0.25 / a;
        (
            a,
            (r[2][1] - r[1][2]) * f,
            (r[0][2] - r[2][0]) * f,
            (r[1][0] - r[0][1]) * f,
        )
    } else if r[0][0] >= r[1][1] && r[0][0] >= r[2][2] {
        let b = 0.5 * (1.0 + r[0][0] - r[1][1] - r[2][2]).max(0.0).sqrt();
        let f = 0.25 / b.max(1e-12);
        (
            (r[2][1] - r[1][2]) * f,
            b,
            (r[0][1] + r[1][0]) * f,
            (r[0][2] + r[2][0]) * f,
        )
    } else if r[1][1] >= r[2][2] {
        let c = 0.5 * (1.0 + r[1][1] - r[0][0] - r[2][2]).max(0.0).sqrt();
        let f = 0.25 / c.max(1e-12);
        (
            (r[0][2] - r[2][0]) * f,
            (r[0][1] + r[1][0]) * f,
            c,
            (r[1][2] + r[2][1]) * f,
        )
    } else {
        let d = 0.5 * (1.0 + r[2][2] - r[0][0] - r[1][1]).max(0.0).sqrt();
        let f = 0.25 / d.max(1e-12);
        (
            (r[1][0] - r[0][1]) * f,
            (r[0][2] + r[2][0]) * f,
            (r[1][2] + r[2][1]) * f,
            d,
        )
    };
    let (b, c, d) = if a < 0.0 { (-b, -c, -d) } else { (b, c, d) };
    (
        b as f32,
        c as f32,
        d as f32,
        [m[0][3] as f32, m[1][3] as f32, m[2][3] as f32],
        qfac,
    )
}

fn decode_voxels(
    raw: &[u8],
    n_vox: usize,
    scalar: ScalarKind,
    endian: Endian,
    slope: f64,
    inter: f64,
) -> Result<(VoxelBuffer, StorageDtype)> {
    let use_scale =
        slope.is_finite() && slope != 0.0 && ((slope - 1.0).abs() > 1e-12 || inter.abs() > 1e-12);

    // Fast path for unscaled uint8 (the overwhelmingly common case for labelmaps!).
    if matches!(scalar, ScalarKind::U8) && !use_scale {
        return Ok((VoxelBuffer::U8(raw.to_vec()), StorageDtype::U8));
    }
    // Fast path for unscaled uint16.
    if matches!(scalar, ScalarKind::U16) && !use_scale {
        let mut out = Vec::with_capacity(n_vox);
        let mut max_v = 0u16;
        for chunk in raw.as_chunks::<2>().0 {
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

    let step = scalar.byte_len();
    let mut vals = Vec::with_capacity(n_vox);
    let mut max_v = 0u16;
    for chunk in raw.chunks_exact(step) {
        let raw_val = match scalar {
            ScalarKind::U8 => f64::from(chunk[0]),
            ScalarKind::I8 => f64::from(chunk[0] as i8),
            ScalarKind::U16 => f64::from(endian.u16(chunk)),
            ScalarKind::I16 => f64::from(endian.i16(chunk)),
            ScalarKind::U32 => f64::from(endian.u32(chunk)),
            ScalarKind::I32 => f64::from(endian.i32(chunk)),
            ScalarKind::F32 => f64::from(endian.f32(chunk)),
            ScalarKind::F64 => endian.f64(chunk),
        };
        let v = if use_scale {
            raw_val * slope + inter
        } else {
            raw_val
        };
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

fn parse_extensions(ext: &[u8], endian: Endian, names: &mut BTreeMap<u16, String>) {
    let mut pos = 0usize;
    while pos + 8 <= ext.len() {
        let esize = endian.i32(&ext[pos..pos + 4]);
        if esize < 8 || esize % 16 != 0 {
            break;
        }
        let esize = esize as usize;
        if pos + esize > ext.len() {
            break;
        }
        let payload = &ext[pos + 8..pos + esize];
        parse_caret_label_table(payload, names);
        pos += esize;
    }
}

/// Extract `<Label Key="N"...><![CDATA[name]]></Label>` entries from Caret XML extension.
pub fn parse_caret_label_table(payload: &[u8], names: &mut BTreeMap<u16, String>) {
    let end = payload
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(payload.len());
    let Ok(text) = std::str::from_utf8(&payload[..end]) else {
        return;
    };
    let mut rest = text;
    while let Some(start) = find_label_open(rest) {
        let after = &rest[start..];
        let Some(tag_end) = after.find('>') else {
            break;
        };
        let open_tag = &after[..tag_end];
        let body_start = &after[tag_end + 1..];
        let Some(close_rel) = find_label_close(body_start) else {
            break;
        };
        let body = &body_start[..close_rel];
        if let Some(key) = extract_key_attr(open_tag)
            && key > 0
        {
            let cleaned = strip_cdata(body).trim();
            if !cleaned.is_empty() {
                names.insert(key, cleaned.to_string());
            }
        }
        rest = &body_start[close_rel + 8..];
    }
}

fn find_label_open(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 6 < bytes.len() {
        if bytes[i] == b'<'
            && bytes[i + 1..i + 6].eq_ignore_ascii_case(b"label")
            && (bytes[i + 6].is_ascii_whitespace() || bytes[i + 6] == b'>')
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_label_close(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 8 <= bytes.len() {
        if bytes[i..i + 8].eq_ignore_ascii_case(b"</label>") {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn extract_key_attr(open_tag: &str) -> Option<u16> {
    for attr in ["Key=", "key=", "Index=", "index=", "Value=", "value="] {
        if let Some(idx) = open_tag.find(attr) {
            let after = &open_tag[idx + attr.len()..];
            let quote = after.chars().next()?;
            if quote == '"' || quote == '\'' {
                let inner = &after[1..];
                let end = inner.find(quote)?;
                return inner[..end].trim().parse::<u16>().ok();
            }
        }
    }
    None
}

fn strip_cdata(s: &str) -> &str {
    let t = s.trim();
    if let Some(inner) = t
        .strip_prefix("<![CDATA[")
        .and_then(|x| x.strip_suffix("]]>"))
    {
        inner
    } else {
        t
    }
}

pub fn build_caret_label_table_xml(names: &BTreeMap<u16, String>) -> Vec<u8> {
    let mut s = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<CaretExtension><VolumeInformation Index=\"0\"><LabelTable>",
    );
    for (&id, name) in names {
        if id == 0 {
            continue;
        }
        let escaped = name.replace("]]>", "]]]]><![CDATA[>");
        s.push_str(&format!(
            "<Label Key=\"{id}\" Red=\"1\" Green=\"1\" Blue=\"1\" Alpha=\"1\"><![CDATA[{escaped}]]></Label>"
        ));
    }
    s.push_str("</LabelTable></VolumeInformation></CaretExtension>");
    s.into_bytes()
}

pub fn write_nifti(
    path: &Path,
    geometry: &VolumeGeometry,
    voxels: &VoxelBuffer,
    label_names: &BTreeMap<u16, String>,
    dtype: StorageDtype,
    compressed: bool,
    strip_metadata: bool,
) -> Result<()> {
    let mut hdr = [0u8; NIFTI1_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&(NIFTI1_HEADER_SIZE as i32).to_le_bytes());

    let dims = geometry.dimensions;
    if dims.iter().any(|&d| d > i16::MAX as u32) {
        return Err(MaskctlError::invalid_format(
            "dimension exceeds NIfTI-1 i16 limit (32767)",
        ));
    }
    hdr[40..42].copy_from_slice(&3i16.to_le_bytes());
    hdr[42..44].copy_from_slice(&(dims[0] as i16).to_le_bytes());
    hdr[44..46].copy_from_slice(&(dims[1] as i16).to_le_bytes());
    hdr[46..48].copy_from_slice(&(dims[2] as i16).to_le_bytes());
    hdr[48..50].copy_from_slice(&1i16.to_le_bytes());
    hdr[50..52].copy_from_slice(&1i16.to_le_bytes());
    hdr[52..54].copy_from_slice(&1i16.to_le_bytes());
    hdr[54..56].copy_from_slice(&1i16.to_le_bytes());

    let (dt_code, bitpix): (i16, i16) = match dtype {
        StorageDtype::U8 => (2, 8),
        StorageDtype::U16 => (512, 16),
    };
    hdr[70..72].copy_from_slice(&dt_code.to_le_bytes());
    hdr[72..74].copy_from_slice(&bitpix.to_le_bytes());

    let (qb, qc, qd, qoff, qfac) = matrix_to_qform(&geometry.index_to_world);
    hdr[76..80].copy_from_slice(&qfac.to_le_bytes());
    hdr[80..84].copy_from_slice(&(geometry.spacing[0] as f32).to_le_bytes());
    hdr[84..88].copy_from_slice(&(geometry.spacing[1] as f32).to_le_bytes());
    hdr[88..92].copy_from_slice(&(geometry.spacing[2] as f32).to_le_bytes());

    let ext_bytes: Vec<u8> = if !strip_metadata && label_names.keys().any(|&k| k > 0) {
        let payload = build_caret_label_table_xml(label_names);
        let mut esize = 8 + payload.len();
        let rem = esize % 16;
        if rem != 0 {
            esize += 16 - rem;
        }
        let mut buf = Vec::with_capacity(esize);
        buf.extend_from_slice(&(esize as i32).to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes()); // ecode = 0 (matches medsurface)
        buf.extend_from_slice(&payload);
        buf.resize(esize, 0);
        buf
    } else {
        Vec::new()
    };

    let vox_offset = NIFTI1_HEADER_SIZE + EXTENDER_SIZE + ext_bytes.len();
    hdr[108..112].copy_from_slice(&(vox_offset as f32).to_le_bytes());
    hdr[112..116].copy_from_slice(&1.0f32.to_le_bytes()); // scl_slope
    hdr[116..120].copy_from_slice(&0.0f32.to_le_bytes()); // scl_inter
    hdr[123] = match geometry.units.as_str() {
        "m" => 1,
        "um" => 3,
        _ => 2, // mm
    };

    // qform_code = 1, sform_code = 1
    hdr[252..254].copy_from_slice(&1i16.to_le_bytes());
    hdr[254..256].copy_from_slice(&1i16.to_le_bytes());
    hdr[256..260].copy_from_slice(&qb.to_le_bytes());
    hdr[260..264].copy_from_slice(&qc.to_le_bytes());
    hdr[264..268].copy_from_slice(&qd.to_le_bytes());
    hdr[268..272].copy_from_slice(&qoff[0].to_le_bytes());
    hdr[272..276].copy_from_slice(&qoff[1].to_le_bytes());
    hdr[276..280].copy_from_slice(&qoff[2].to_le_bytes());

    let m = &geometry.index_to_world;
    for (r, row) in m.iter().enumerate().take(3) {
        for (c, &val) in row.iter().enumerate() {
            let off = 280 + (r * 4 + c) * 4;
            hdr[off..off + 4].copy_from_slice(&(val as f32).to_le_bytes());
        }
    }
    hdr[344..348].copy_from_slice(b"n+1\0");

    let extender = if ext_bytes.is_empty() {
        [0u8, 0, 0, 0]
    } else {
        [1u8, 0, 0, 0]
    };

    let file = File::create(path)?;
    let writer = BufWriter::with_capacity(256 * 1024, file);
    if compressed {
        let mut gz = GzEncoder::new(writer, Compression::fast());
        write_nifti_body(&mut gz, &hdr, &extender, &ext_bytes, voxels, dtype)?;
        let mut inner = gz.finish()?;
        inner.flush()?;
        inner.get_ref().sync_all()?;
    } else {
        let mut w = writer;
        write_nifti_body(&mut w, &hdr, &extender, &ext_bytes, voxels, dtype)?;
        w.flush()?;
        w.get_ref().sync_all()?;
    }
    Ok(())
}

fn write_nifti_body<W: Write>(
    w: &mut W,
    hdr: &[u8; NIFTI1_HEADER_SIZE],
    extender: &[u8; EXTENDER_SIZE],
    ext_bytes: &[u8],
    voxels: &VoxelBuffer,
    dtype: StorageDtype,
) -> Result<()> {
    w.write_all(hdr)?;
    w.write_all(extender)?;
    if !ext_bytes.is_empty() {
        w.write_all(ext_bytes)?;
    }
    match (voxels, dtype) {
        (VoxelBuffer::U8(v), StorageDtype::U8) => w.write_all(v)?,
        (VoxelBuffer::U16(v), StorageDtype::U8) => {
            let buf: Vec<u8> = v.iter().map(|&x| x as u8).collect();
            w.write_all(&buf)?;
        }
        (VoxelBuffer::U8(v), StorageDtype::U16) => {
            let mut buf = Vec::with_capacity(v.len() * 2);
            for &x in v {
                buf.extend_from_slice(&u16::from(x).to_le_bytes());
            }
            w.write_all(&buf)?;
        }
        (VoxelBuffer::U16(v), StorageDtype::U16) => {
            let mut buf = Vec::with_capacity(v.len() * 2);
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            w.write_all(&buf)?;
        }
    }
    Ok(())
}
