//! Pure-Rust NumPy `.npy` (v1.0/v2.0) codec for 3D C-order `u8`, `u16`, and `f32` arrays.
//!
//! Used by `maskctl exec` so external Python/NumPy/SciPy scripts operate naturally on
//! `arr[x, y, z]` C-order arrays.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::codecs::scalar::{Endian, ScalarKind};
use crate::error::{MaskctlError, Result};

const MAGIC: &[u8; 6] = b"\x93NUMPY";

#[derive(Clone, Debug)]
pub enum NpyArray3 {
    U8 { shape: [usize; 3], data: Vec<u8> },
    U16 { shape: [usize; 3], data: Vec<u16> },
    F32 { shape: [usize; 3], data: Vec<f32> },
}

impl NpyArray3 {
    pub fn shape(&self) -> [usize; 3] {
        match self {
            Self::U8 { shape, .. } | Self::U16 { shape, .. } | Self::F32 { shape, .. } => *shape,
        }
    }
}

pub fn write_npy_u16(path: &Path, shape: [usize; 3], data: &[u16]) -> Result<()> {
    write_npy_header(path, "<u2", shape, |w| {
        let mut buf = Vec::with_capacity(data.len() * 2);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
        Ok(())
    })
}

pub fn write_npy_u8(path: &Path, shape: [usize; 3], data: &[u8]) -> Result<()> {
    write_npy_header(path, "|u1", shape, |w| {
        w.write_all(data)?;
        Ok(())
    })
}

pub fn write_npy_f32(path: &Path, shape: [usize; 3], data: &[f32]) -> Result<()> {
    write_npy_header(path, "<f4", shape, |w| {
        let mut buf = Vec::with_capacity(data.len() * 4);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
        Ok(())
    })
}

fn write_npy_header<F>(path: &Path, descr: &str, shape: [usize; 3], write_body: F) -> Result<()>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<()>,
{
    let dict = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}, {}, {}), }}",
        shape[0], shape[1], shape[2]
    );
    let mut header = dict.into_bytes();
    let preamble = 10usize;
    let total = preamble + header.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    header.resize(header.len() + pad, b' ');
    header.push(b'\n');

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(MAGIC)?;
    w.write_all(&[1u8, 0u8])?;
    w.write_all(&(header.len() as u16).to_le_bytes())?;
    w.write_all(&header)?;
    write_body(&mut w)?;
    w.flush()?;
    Ok(())
}

struct RawNpy {
    descr: String,
    fortran: bool,
    shape: Vec<usize>,
    raw: Vec<u8>,
}

impl RawNpy {
    /// Decode every element as `f64` in file order (integers are exact up to 2^53).
    fn values(&self) -> Result<Vec<f64>> {
        let endian = if self.descr.starts_with('>') {
            Endian::Big
        } else {
            Endian::Little
        };
        let kind = match &self.descr[1..] {
            "u1" | "b1" => ScalarKind::U8,
            "i1" => ScalarKind::I8,
            "u2" => ScalarKind::U16,
            "i2" => ScalarKind::I16,
            "u4" => ScalarKind::U32,
            "i4" => ScalarKind::I32,
            "i8" => ScalarKind::I64,
            "f4" => ScalarKind::F32,
            "f8" => ScalarKind::F64,
            _ => {
                return Err(MaskctlError::invalid_format(format!(
                    "unsupported .npy dtype {:?}",
                    self.descr
                )));
            }
        };
        let size = kind.byte_len();
        if self.raw.len() != self.shape.iter().product::<usize>() * size {
            return Err(MaskctlError::invalid_format("truncated .npy payload"));
        }
        Ok(self
            .raw
            .chunks_exact(size)
            .map(|b| kind.decode(endian, b))
            .collect())
    }
}

/// Read a 3D grey-value array as `(shape, values)` with x fastest.
pub fn read_npy_intensities(path: &Path) -> Result<([usize; 3], Vec<f32>)> {
    let npy = read_npy_raw(path)?;
    let shape = shape3(&npy.shape)?;
    let vals: Vec<f32> = npy.values()?.into_iter().map(|v| v as f32).collect();
    if npy.fortran {
        return Ok((shape, vals));
    }
    let [nx, ny, nz] = shape;
    let mut out = vec![0.0f32; vals.len()];
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                out[x + nx * (y + ny * z)] = vals[(x * ny + y) * nz + z];
            }
        }
    }
    Ok((shape, out))
}

/// Read an N×3 integer array of voxel coordinates.
pub fn read_npy_coords(path: &Path) -> Result<Vec<[i64; 3]>> {
    let npy = read_npy_raw(path)?;
    let [n, 3] = npy.shape[..] else {
        return Err(MaskctlError::invalid_format(format!(
            "expected an N×3 .npy array of voxel coordinates, got shape {:?}",
            npy.shape
        )));
    };
    if npy.descr[1..].starts_with('f') {
        return Err(MaskctlError::invalid_format(
            "voxel coordinates must be an integer .npy array",
        ));
    }
    let v = npy.values()?;
    let at = |i: usize, a: usize| {
        if npy.fortran {
            v[i + n * a]
        } else {
            v[3 * i + a]
        }
    };
    Ok((0..n)
        .map(|i| std::array::from_fn(|a| at(i, a) as i64))
        .collect())
}

fn shape3(shape: &[usize]) -> Result<[usize; 3]> {
    <[usize; 3]>::try_from(shape).map_err(|_| {
        MaskctlError::invalid_format(format!(
            "expected 3D .npy array, got {}D ({shape:?})",
            shape.len()
        ))
    })
}

fn read_npy_raw(path: &Path) -> Result<RawNpy> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 6];
    r.read_exact(&mut magic)
        .map_err(|e| MaskctlError::invalid_format(format!("invalid .npy file: {e}")))?;
    if &magic != MAGIC {
        return Err(MaskctlError::invalid_format("bad .npy magic header"));
    }
    let mut ver = [0u8; 2];
    r.read_exact(&mut ver)?;
    let hdr_len: usize = match ver[0] {
        1 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            usize::from(u16::from_le_bytes(b))
        }
        2 | 3 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        }
        v => {
            return Err(MaskctlError::invalid_format(format!(
                "unsupported .npy version {v}"
            )));
        }
    };
    let mut hdr_bytes = vec![0u8; hdr_len];
    r.read_exact(&mut hdr_bytes)?;
    let hdr = std::str::from_utf8(&hdr_bytes)
        .map_err(|_| MaskctlError::invalid_format("non-UTF8 .npy header"))?;

    let descr = parse_npy_str_field(hdr, "descr")?;
    let fortran = hdr.contains("'fortran_order': True") || hdr.contains("\"fortran_order\": True");
    let shape = parse_npy_shape(hdr)?;

    let mut raw = Vec::new();
    r.read_to_end(&mut raw)?;

    Ok(RawNpy {
        descr,
        fortran,
        shape,
        raw,
    })
}

pub fn read_npy(path: &Path) -> Result<NpyArray3> {
    let RawNpy {
        descr,
        fortran,
        shape,
        raw,
    } = read_npy_raw(path)?;
    let shape = shape3(&shape)?;
    let n = shape[0] * shape[1] * shape[2];
    let out = match descr.as_str() {
        "|u1" | "<u1" | ">u1" | "|b1" => {
            if raw.len() != n {
                return Err(MaskctlError::invalid_format("truncated .npy u8 payload"));
            }
            let data = if fortran {
                fortran_to_c(&raw, shape)
            } else {
                raw
            };
            NpyArray3::U8 { shape, data }
        }
        "<u2" | ">u2" | "<i2" | ">i2" => {
            if raw.len() != n * 2 {
                return Err(MaskctlError::invalid_format(
                    "truncated .npy 16-bit payload",
                ));
            }
            let big = descr.starts_with('>');
            let signed = descr.ends_with("i2");
            let mut vals = Vec::with_capacity(n);
            for &c in raw.as_chunks::<2>().0 {
                let v = if signed {
                    let s = if big {
                        i16::from_be_bytes(c)
                    } else {
                        i16::from_le_bytes(c)
                    };
                    if s < 0 {
                        return Err(MaskctlError::invalid_format(
                            ".npy mask contains negative values",
                        ));
                    }
                    s as u16
                } else if big {
                    u16::from_be_bytes(c)
                } else {
                    u16::from_le_bytes(c)
                };
                vals.push(v);
            }
            let data = if fortran {
                fortran_to_c(&vals, shape)
            } else {
                vals
            };
            NpyArray3::U16 { shape, data }
        }
        "<i4" | ">i4" | "<u4" | ">u4" | "<i8" | ">i8" => {
            let elem = if descr.ends_with('8') { 8 } else { 4 };
            if raw.len() != n * elem {
                return Err(MaskctlError::invalid_format(
                    "truncated .npy integer payload",
                ));
            }
            let big = descr.starts_with('>');
            let mut vals = Vec::with_capacity(n);
            for c in raw.chunks_exact(elem) {
                let v: i64 = if elem == 4 {
                    let arr = [c[0], c[1], c[2], c[3]];
                    if descr.contains('u') {
                        i64::from(if big {
                            u32::from_be_bytes(arr)
                        } else {
                            u32::from_le_bytes(arr)
                        })
                    } else {
                        i64::from(if big {
                            i32::from_be_bytes(arr)
                        } else {
                            i32::from_le_bytes(arr)
                        })
                    }
                } else {
                    let arr = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                    if big {
                        i64::from_be_bytes(arr)
                    } else {
                        i64::from_le_bytes(arr)
                    }
                };
                if !(0..=65535).contains(&v) {
                    return Err(MaskctlError::invalid_format(format!(
                        ".npy integer value {v} out of 0..=65535 range"
                    )));
                }
                vals.push(v as u16);
            }
            let data = if fortran {
                fortran_to_c(&vals, shape)
            } else {
                vals
            };
            NpyArray3::U16 { shape, data }
        }
        "<f4" | ">f4" => {
            if raw.len() != n * 4 {
                return Err(MaskctlError::invalid_format("truncated .npy f32 payload"));
            }
            let big = descr.starts_with('>');
            let mut vals = Vec::with_capacity(n);
            for &arr in raw.as_chunks::<4>().0 {
                vals.push(if big {
                    f32::from_be_bytes(arr)
                } else {
                    f32::from_le_bytes(arr)
                });
            }
            let data = if fortran {
                fortran_to_c(&vals, shape)
            } else {
                vals
            };
            NpyArray3::F32 { shape, data }
        }
        "<f8" | ">f8" => {
            if raw.len() != n * 8 {
                return Err(MaskctlError::invalid_format("truncated .npy f64 payload"));
            }
            let big = descr.starts_with('>');
            let mut vals = Vec::with_capacity(n);
            for &arr in raw.as_chunks::<8>().0 {
                vals.push(
                    (if big {
                        f64::from_be_bytes(arr)
                    } else {
                        f64::from_le_bytes(arr)
                    }) as f32,
                );
            }
            let data = if fortran {
                fortran_to_c(&vals, shape)
            } else {
                vals
            };
            NpyArray3::F32 { shape, data }
        }
        other => {
            return Err(MaskctlError::invalid_format(format!(
                "unsupported .npy dtype {other:?}"
            )));
        }
    };
    Ok(out)
}

fn fortran_to_c<T: Copy + Default>(src: &[T], shape: [usize; 3]) -> Vec<T> {
    let [nx, ny, nz] = shape;
    let mut dst = vec![T::default(); nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                dst[(x * ny + y) * nz + z] = src[x + nx * (y + ny * z)];
            }
        }
    }
    dst
}

fn parse_npy_str_field(hdr: &str, key: &str) -> Result<String> {
    let needle = format!("'{key}'");
    let idx = hdr
        .find(&needle)
        .or_else(|| hdr.find(&format!("\"{key}\"")))
        .ok_or_else(|| MaskctlError::invalid_format(format!(".npy header missing {key}")))?;
    let after = &hdr[idx + needle.len()..];
    let colon = after
        .find(':')
        .ok_or_else(|| MaskctlError::invalid_format(".npy header missing ':'"))?;
    let val = after[colon + 1..].trim_start();
    let q = val
        .chars()
        .next()
        .ok_or_else(|| MaskctlError::invalid_format(".npy bad value"))?;
    let inner = &val[1..];
    let end = inner
        .find(q)
        .ok_or_else(|| MaskctlError::invalid_format(".npy unterminated string"))?;
    Ok(inner[..end].to_string())
}

fn parse_npy_shape(hdr: &str) -> Result<Vec<usize>> {
    let idx = hdr
        .find("'shape'")
        .or_else(|| hdr.find("\"shape\""))
        .ok_or_else(|| MaskctlError::invalid_format(".npy header missing shape"))?;
    let after = &hdr[idx..];
    let open = after
        .find('(')
        .ok_or_else(|| MaskctlError::invalid_format(".npy shape missing '('"))?;
    let close = after[open..]
        .find(')')
        .ok_or_else(|| MaskctlError::invalid_format(".npy shape missing ')'"))?;
    after[open + 1..open + close]
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| MaskctlError::invalid_format(".npy invalid shape entry"))
        })
        .collect()
}
