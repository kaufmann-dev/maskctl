//! Pure-Rust single-file MetaImage (`.mha`) codec (`raw` and zlib compressed).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

use crate::codecs::{DecodedVolume, StorageDtype, VolumeFormat, VoxelBuffer};
use crate::error::{MaskctlError, Result};
use crate::geometry::{Matrix4, VolumeGeometry};

pub fn read_mha(path: &Path) -> Result<DecodedVolume> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut fields: BTreeMap<String, String> = BTreeMap::new();

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Err(MaskctlError::invalid_format(
                "MetaImage header ended before ElementDataFile = LOCAL",
            ));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            let done = key == "elementdatafile";
            fields.insert(key, val);
            if done {
                break;
            }
        }
    }

    if !fields
        .get("elementdatafile")
        .map(|v| v.eq_ignore_ascii_case("LOCAL"))
        .unwrap_or(false)
    {
        return Err(MaskctlError::invalid_format(
            "detached MetaImage (.mhd) is not supported; use single-file .mha with ElementDataFile = LOCAL",
        ));
    }

    let ndims: usize = fields
        .get("ndims")
        .ok_or_else(|| MaskctlError::invalid_format("MetaImage missing NDims"))?
        .parse()
        .map_err(|_| MaskctlError::invalid_format("invalid MetaImage NDims"))?;
    if ndims != 3 {
        return Err(MaskctlError::invalid_format(format!(
            "expected 3D MetaImage, got {ndims}D"
        )));
    }

    let dims = parse_u32_3(
        fields
            .get("dimsize")
            .ok_or_else(|| MaskctlError::invalid_format("MetaImage missing DimSize"))?,
    )?;
    let spacing = fields
        .get("elementspacing")
        .map(|s| parse_f64_3(s))
        .transpose()?
        .unwrap_or([1.0, 1.0, 1.0]);
    let offset = fields
        .get("offset")
        .or_else(|| fields.get("position"))
        .map(|s| parse_f64_3(s))
        .transpose()?
        .unwrap_or([0.0, 0.0, 0.0]);
    let rot = fields
        .get("transformmatrix")
        .or_else(|| fields.get("orientation"))
        .map(|s| parse_f64_9(s))
        .transpose()?
        .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    // ITK/MetaImage physical coordinates are LPS; convert to RAS+ by negating X and Y rows.
    let affine: Matrix4 = [
        [
            -rot[0] * spacing[0],
            -rot[1] * spacing[1],
            -rot[2] * spacing[2],
            -offset[0],
        ],
        [
            -rot[3] * spacing[0],
            -rot[4] * spacing[1],
            -rot[5] * spacing[2],
            -offset[1],
        ],
        [
            rot[6] * spacing[0],
            rot[7] * spacing[1],
            rot[8] * spacing[2],
            offset[2],
        ],
        [0.0, 0.0, 0.0, 1.0],
    ];

    let etype = fields
        .get("elementtype")
        .ok_or_else(|| MaskctlError::invalid_format("MetaImage missing ElementType"))?
        .to_ascii_uppercase();
    let big_endian = fields
        .get("binarydatabyteordermsb")
        .or_else(|| fields.get("elementbyteordermsb"))
        .map(|v| v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let compressed = fields
        .get("compresseddata")
        .map(|v| v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let elem_bytes = match etype.as_str() {
        "MET_UCHAR" | "MET_CHAR" => 1usize,
        "MET_USHORT" | "MET_SHORT" => 2usize,
        "MET_UINT" | "MET_INT" => 4usize,
        other => {
            return Err(MaskctlError::invalid_format(format!(
                "unsupported MetaImage ElementType {other:?}"
            )));
        }
    };
    let n_vox = usize::try_from(u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]))
        .map_err(|_| MaskctlError::invalid_format("MetaImage dimensions too large"))?;

    let mut raw = vec![0u8; n_vox * elem_bytes];
    if compressed {
        let mut z = ZlibDecoder::new(reader);
        z.read_exact(&mut raw)?;
    } else {
        reader.read_exact(&mut raw)?;
    }

    let (voxels, source_dtype) = decode_mha_voxels(&raw, &etype, big_endian)?;
    let geometry = VolumeGeometry::new(dims, affine, "mm")?;

    let mut label_names = BTreeMap::new();
    for (k, v) in &fields {
        if let Some(rest) = k.strip_prefix("maskctl_label_")
            && let Ok(id) = rest.parse::<u16>()
            && id > 0
            && !v.trim().is_empty()
        {
            label_names.insert(id, v.trim().to_string());
        }
    }

    Ok(DecodedVolume {
        format: VolumeFormat::Mha,
        geometry,
        voxels,
        label_names,
        source_dtype,
    })
}

fn decode_mha_voxels(raw: &[u8], etype: &str, big: bool) -> Result<(VoxelBuffer, StorageDtype)> {
    match etype {
        "MET_UCHAR" => Ok((VoxelBuffer::U8(raw.to_vec()), StorageDtype::U8)),
        "MET_CHAR" => {
            let mut out = Vec::with_capacity(raw.len());
            for &b in raw {
                let v = b as i8;
                if v < 0 {
                    return Err(MaskctlError::invalid_format(
                        "MetaImage contains negative label",
                    ));
                }
                out.push(v as u8);
            }
            Ok((VoxelBuffer::U8(out), StorageDtype::U8))
        }
        "MET_USHORT" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            let mut max_v = 0u16;
            for &c in raw.as_chunks::<2>().0 {
                let v = if big {
                    u16::from_be_bytes(c)
                } else {
                    u16::from_le_bytes(c)
                };
                max_v = max_v.max(v);
                out.push(v);
            }
            if max_v <= 255 {
                Ok((
                    VoxelBuffer::U8(out.into_iter().map(|v| v as u8).collect()),
                    StorageDtype::U16,
                ))
            } else {
                Ok((VoxelBuffer::U16(out), StorageDtype::U16))
            }
        }
        "MET_SHORT" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            let mut max_v = 0u16;
            for &c in raw.as_chunks::<2>().0 {
                let v = if big {
                    i16::from_be_bytes(c)
                } else {
                    i16::from_le_bytes(c)
                };
                if v < 0 {
                    return Err(MaskctlError::invalid_format(
                        "MetaImage contains negative label",
                    ));
                }
                let uv = v as u16;
                max_v = max_v.max(uv);
                out.push(uv);
            }
            if max_v <= 255 {
                Ok((
                    VoxelBuffer::U8(out.into_iter().map(|v| v as u8).collect()),
                    StorageDtype::U16,
                ))
            } else {
                Ok((VoxelBuffer::U16(out), StorageDtype::U16))
            }
        }
        _ => {
            let signed = etype == "MET_INT";
            let mut out = Vec::with_capacity(raw.len() / 4);
            let mut max_v = 0u16;
            for &arr in raw.as_chunks::<4>().0 {
                let val: i64 = if signed {
                    i64::from(if big {
                        i32::from_be_bytes(arr)
                    } else {
                        i32::from_le_bytes(arr)
                    })
                } else {
                    i64::from(if big {
                        u32::from_be_bytes(arr)
                    } else {
                        u32::from_le_bytes(arr)
                    })
                };
                if !(0..=65535).contains(&val) {
                    return Err(MaskctlError::invalid_format(format!(
                        "MetaImage label {val} out of range 0..=65535"
                    )));
                }
                let uv = val as u16;
                max_v = max_v.max(uv);
                out.push(uv);
            }
            if max_v <= 255 {
                Ok((
                    VoxelBuffer::U8(out.into_iter().map(|v| v as u8).collect()),
                    StorageDtype::U16,
                ))
            } else {
                Ok((VoxelBuffer::U16(out), StorageDtype::U16))
            }
        }
    }
}

fn parse_u32_3(s: &str) -> Result<[u32; 3]> {
    let v: Vec<u32> = s
        .split_whitespace()
        .map(|p| {
            p.parse::<u32>().map_err(|_| {
                MaskctlError::invalid_format(format!("invalid MetaImage triple {s:?}"))
            })
        })
        .collect::<Result<_>>()?;
    if v.len() != 3 {
        return Err(MaskctlError::invalid_format(
            "expected 3 integers in MetaImage",
        ));
    }
    Ok([v[0], v[1], v[2]])
}

fn parse_f64_3(s: &str) -> Result<[f64; 3]> {
    let v: Vec<f64> = s
        .split_whitespace()
        .map(|p| {
            p.parse::<f64>().map_err(|_| {
                MaskctlError::invalid_format(format!("invalid MetaImage triple {s:?}"))
            })
        })
        .collect::<Result<_>>()?;
    if v.len() != 3 {
        return Err(MaskctlError::invalid_format(
            "expected 3 floats in MetaImage",
        ));
    }
    Ok([v[0], v[1], v[2]])
}

fn parse_f64_9(s: &str) -> Result<[f64; 9]> {
    let v: Vec<f64> = s
        .split_whitespace()
        .map(|p| {
            p.parse::<f64>().map_err(|_| {
                MaskctlError::invalid_format(format!("invalid MetaImage matrix {s:?}"))
            })
        })
        .collect::<Result<_>>()?;
    if v.len() != 9 {
        return Err(MaskctlError::invalid_format(
            "expected 9 floats for MetaImage TransformMatrix",
        ));
    }
    Ok([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]])
}

pub fn write_mha(
    path: &Path,
    geometry: &VolumeGeometry,
    voxels: &VoxelBuffer,
    label_names: &BTreeMap<u16, String>,
    dtype: StorageDtype,
    strip_metadata: bool,
) -> Result<()> {
    // Compress payload in memory first so CompressedDataSize header is exact.
    let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
    match (voxels, dtype) {
        (VoxelBuffer::U8(v), StorageDtype::U8) => z.write_all(v)?,
        (VoxelBuffer::U16(v), StorageDtype::U8) => {
            let buf: Vec<u8> = v.iter().map(|&x| x as u8).collect();
            z.write_all(&buf)?;
        }
        (VoxelBuffer::U8(v), StorageDtype::U16) => {
            let mut buf = Vec::with_capacity(v.len() * 2);
            for &x in v {
                buf.extend_from_slice(&u16::from(x).to_le_bytes());
            }
            z.write_all(&buf)?;
        }
        (VoxelBuffer::U16(v), StorageDtype::U16) => {
            let mut buf = Vec::with_capacity(v.len() * 2);
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            z.write_all(&buf)?;
        }
    }
    let compressed = z.finish()?;

    // Convert RAS+ affine back to LPS TransformMatrix + Offset + ElementSpacing.
    let sp = geometry.spacing;
    let m = &geometry.index_to_world;
    let rot = [
        -m[0][0] / sp[0],
        -m[0][1] / sp[1],
        -m[0][2] / sp[2],
        -m[1][0] / sp[0],
        -m[1][1] / sp[1],
        -m[1][2] / sp[2],
        m[2][0] / sp[0],
        m[2][1] / sp[1],
        m[2][2] / sp[2],
    ];
    let offset = [-m[0][3], -m[1][3], m[2][3]];
    let d = geometry.dimensions;
    let etype = match dtype {
        StorageDtype::U8 => "MET_UCHAR",
        StorageDtype::U16 => "MET_USHORT",
    };

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    writeln!(w, "ObjectType = Image")?;
    writeln!(w, "NDims = 3")?;
    writeln!(w, "BinaryData = True")?;
    writeln!(w, "BinaryDataByteOrderMSB = False")?;
    writeln!(w, "CompressedData = True")?;
    writeln!(w, "CompressedDataSize = {}", compressed.len())?;
    writeln!(
        w,
        "TransformMatrix = {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9} {:.9}",
        rot[0], rot[1], rot[2], rot[3], rot[4], rot[5], rot[6], rot[7], rot[8]
    )?;
    writeln!(
        w,
        "Offset = {:.9} {:.9} {:.9}",
        offset[0], offset[1], offset[2]
    )?;
    writeln!(w, "CenterOfRotation = 0 0 0")?;
    writeln!(w, "AnatomicalOrientation = LPS")?;
    writeln!(w, "ElementSpacing = {:.9} {:.9} {:.9}", sp[0], sp[1], sp[2])?;
    writeln!(w, "DimSize = {} {} {}", d[0], d[1], d[2])?;
    writeln!(w, "ElementType = {etype}")?;
    if !strip_metadata {
        for (&id, name) in label_names {
            if id > 0 {
                writeln!(w, "maskctl_label_{id} = {name}")?;
            }
        }
    }
    writeln!(w, "ElementDataFile = LOCAL")?;
    w.write_all(&compressed)?;
    w.flush()?;
    w.get_ref().sync_all()?;
    Ok(())
}
