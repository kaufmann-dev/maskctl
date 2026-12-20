//! Pure-Rust single-file NRRD codec (`raw` and `gzip` encodings).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;

use crate::codecs::{DecodedVolume, StorageDtype, VolumeFormat, VoxelBuffer};
use crate::error::{MaskctlError, Result};
use crate::geometry::{Matrix4, VolumeGeometry};

pub fn read_nrrd(path: &Path) -> Result<DecodedVolume> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);

    let mut magic = String::new();
    reader.read_line(&mut magic)?;
    if !magic.starts_with("NRRD000") {
        return Err(MaskctlError::invalid_format(
            "file does not start with a valid NRRD000x header",
        ));
    }

    let mut fields: BTreeMap<String, String> = BTreeMap::new();
    let mut kv: BTreeMap<String, String> = BTreeMap::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(":=") {
            kv.insert(k.trim().to_string(), v.trim().to_string());
        } else if let Some((k, v)) = trimmed.split_once(':') {
            fields.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if fields.contains_key("data file") || fields.contains_key("datafile") {
        return Err(MaskctlError::invalid_format(
            "detached NRRD (.nhdr) files are not supported; use single-file .nrrd",
        ));
    }

    let dim: usize = fields
        .get("dimension")
        .ok_or_else(|| MaskctlError::invalid_format("NRRD missing dimension"))?
        .parse()
        .map_err(|_| MaskctlError::invalid_format("invalid NRRD dimension"))?;
    if dim != 3 {
        return Err(MaskctlError::invalid_format(format!(
            "expected 3D NRRD volume, got {dim}D"
        )));
    }

    let sizes: Vec<u32> = fields
        .get("sizes")
        .ok_or_else(|| MaskctlError::invalid_format("NRRD missing sizes"))?
        .split_whitespace()
        .map(|s| {
            s.parse::<u32>()
                .map_err(|_| MaskctlError::invalid_format("invalid NRRD sizes"))
        })
        .collect::<Result<_>>()?;
    if sizes.len() != 3 {
        return Err(MaskctlError::invalid_format(
            "NRRD sizes must have 3 values",
        ));
    }
    let dims = [sizes[0], sizes[1], sizes[2]];

    let typ = fields
        .get("type")
        .ok_or_else(|| MaskctlError::invalid_format("NRRD missing type"))?
        .to_ascii_lowercase();
    let big_endian = fields
        .get("endian")
        .map(|s| s.eq_ignore_ascii_case("big"))
        .unwrap_or(false);
    let encoding = fields
        .get("encoding")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "raw".into());

    let n_vox = usize::try_from(u64::from(dims[0]) * u64::from(dims[1]) * u64::from(dims[2]))
        .map_err(|_| MaskctlError::invalid_format("NRRD dimensions too large"))?;

    let elem_bytes = match typ.as_str() {
        "uint8" | "uint8_t" | "uchar" | "unsigned char" | "int8" | "signed char" => 1usize,
        "uint16" | "uint16_t" | "ushort" | "unsigned short" | "int16" | "short" => 2usize,
        "uint32" | "uint32_t" | "uint" | "unsigned int" | "int32" | "int" => 4usize,
        other => {
            return Err(MaskctlError::invalid_format(format!(
                "unsupported NRRD labelmap type {other:?}"
            )));
        }
    };

    let mut raw = vec![0u8; n_vox * elem_bytes];
    match encoding.as_str() {
        "raw" => reader.read_exact(&mut raw)?,
        "gzip" | "gz" => {
            let mut gz = GzDecoder::new(reader);
            gz.read_exact(&mut raw)?;
        }
        other => {
            return Err(MaskctlError::invalid_format(format!(
                "unsupported NRRD encoding {other:?} (supported: raw, gzip)"
            )));
        }
    }

    let (voxels, source_dtype) = decode_nrrd_voxels(&raw, &typ, big_endian)?;
    let affine = parse_nrrd_affine(&fields)?;
    let geometry = VolumeGeometry::new(dims, affine, "mm")?;
    let label_names = parse_nrrd_label_names(&kv);

    Ok(DecodedVolume {
        format: VolumeFormat::Nrrd,
        geometry,
        voxels,
        label_names,
        source_dtype,
    })
}

fn decode_nrrd_voxels(raw: &[u8], typ: &str, big: bool) -> Result<(VoxelBuffer, StorageDtype)> {
    match typ {
        "uint8" | "uint8_t" | "uchar" | "unsigned char" => {
            Ok((VoxelBuffer::U8(raw.to_vec()), StorageDtype::U8))
        }
        "int8" | "signed char" => {
            let mut out = Vec::with_capacity(raw.len());
            for &b in raw {
                let v = b as i8;
                if v < 0 {
                    return Err(MaskctlError::invalid_format("NRRD contains negative label"));
                }
                out.push(v as u8);
            }
            Ok((VoxelBuffer::U8(out), StorageDtype::U8))
        }
        "uint16" | "uint16_t" | "ushort" | "unsigned short" => {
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
        "int16" | "short" => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            let mut max_v = 0u16;
            for &c in raw.as_chunks::<2>().0 {
                let v = if big {
                    i16::from_be_bytes(c)
                } else {
                    i16::from_le_bytes(c)
                };
                if v < 0 {
                    return Err(MaskctlError::invalid_format("NRRD contains negative label"));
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
            let signed = typ.starts_with("int");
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
                        "NRRD label value {val} out of range 0..=65535"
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

fn parse_vec3_parens(s: &str) -> Result<[f64; 3]> {
    let inner = s.trim().trim_start_matches('(').trim_end_matches(')');
    let nums: Vec<f64> = inner
        .split(',')
        .map(|p| {
            p.trim()
                .parse::<f64>()
                .map_err(|_| MaskctlError::invalid_format(format!("invalid NRRD vector {s:?}")))
        })
        .collect::<Result<_>>()?;
    if nums.len() != 3 {
        return Err(MaskctlError::invalid_format(format!(
            "expected 3-vector in NRRD, got {s:?}"
        )));
    }
    Ok([nums[0], nums[1], nums[2]])
}

fn parse_nrrd_affine(fields: &BTreeMap<String, String>) -> Result<Matrix4> {
    let space = fields
        .get("space")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "left-posterior-superior".into());
    // Convert LPS -> RAS+ by flipping X and Y signs.
    let sign = match space.as_str() {
        "right-anterior-superior" | "ras" => [1.0, 1.0, 1.0],
        "left-anterior-superior" | "las" => [-1.0, 1.0, 1.0],
        _ => [-1.0, -1.0, 1.0], // LPS default
    };

    let origin = if let Some(o) = fields.get("space origin") {
        parse_vec3_parens(o)?
    } else {
        [0.0, 0.0, 0.0]
    };

    let dirs = if let Some(sd) = fields.get("space directions") {
        let mut vecs = Vec::new();
        let mut cur = sd.as_str();
        while let Some(open) = cur.find('(') {
            let after = &cur[open..];
            let close = after
                .find(')')
                .ok_or_else(|| MaskctlError::invalid_format("malformed NRRD space directions"))?;
            vecs.push(parse_vec3_parens(&after[..=close])?);
            cur = &after[close + 1..];
        }
        if vecs.len() != 3 {
            return Err(MaskctlError::invalid_format(
                "NRRD space directions must contain 3 vectors",
            ));
        }
        [vecs[0], vecs[1], vecs[2]]
    } else if let Some(sp) = fields.get("spacings") {
        let nums: Vec<f64> = sp
            .split_whitespace()
            .filter_map(|p| p.parse::<f64>().ok())
            .collect();
        let sx = nums.first().copied().unwrap_or(1.0);
        let sy = nums.get(1).copied().unwrap_or(1.0);
        let sz = nums.get(2).copied().unwrap_or(1.0);
        [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, sz]]
    } else {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    };

    Ok([
        [
            dirs[0][0] * sign[0],
            dirs[1][0] * sign[0],
            dirs[2][0] * sign[0],
            origin[0] * sign[0],
        ],
        [
            dirs[0][1] * sign[1],
            dirs[1][1] * sign[1],
            dirs[2][1] * sign[1],
            origin[1] * sign[1],
        ],
        [
            dirs[0][2] * sign[2],
            dirs[1][2] * sign[2],
            dirs[2][2] * sign[2],
            origin[2] * sign[2],
        ],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn parse_nrrd_label_names(kv: &BTreeMap<String, String>) -> BTreeMap<u16, String> {
    let mut out = BTreeMap::new();
    // Parse both `maskctl_label_<id>:=<name>` and 3D Slicer `Segment<N>_LabelValue` / `Segment<N>_Name`.
    for (k, v) in kv {
        if let Some(rest) = k.strip_prefix("maskctl_label_")
            && let Ok(id) = rest.parse::<u16>()
            && id > 0
            && !v.is_empty()
        {
            out.insert(id, v.clone());
        }
    }
    let mut seg_vals: BTreeMap<String, u16> = BTreeMap::new();
    let mut seg_names: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in kv {
        if let Some(prefix) = k.strip_suffix("_LabelValue")
            && let Ok(id) = v.parse::<u16>()
            && id > 0
        {
            seg_vals.insert(prefix.to_string(), id);
        } else if let Some(prefix) = k.strip_suffix("_Name")
            && !v.trim().is_empty()
        {
            seg_names.insert(prefix.to_string(), v.trim().to_string());
        }
    }
    for (prefix, id) in seg_vals {
        if let Some(name) = seg_names.get(&prefix) {
            out.entry(id).or_insert_with(|| name.clone());
        }
    }
    out
}

pub fn write_nrrd(
    path: &Path,
    geometry: &VolumeGeometry,
    voxels: &VoxelBuffer,
    label_names: &BTreeMap<u16, String>,
    dtype: StorageDtype,
    strip_metadata: bool,
) -> Result<()> {
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    let typ = match dtype {
        StorageDtype::U8 => "uint8",
        StorageDtype::U16 => "uint16",
    };
    let d = geometry.dimensions;
    let m = &geometry.index_to_world;
    writeln!(w, "NRRD0004")?;
    writeln!(w, "type: {typ}")?;
    writeln!(w, "dimension: 3")?;
    writeln!(w, "space: right-anterior-superior")?;
    writeln!(w, "sizes: {} {} {}", d[0], d[1], d[2])?;
    writeln!(
        w,
        "space directions: ({:.9},{:.9},{:.9}) ({:.9},{:.9},{:.9}) ({:.9},{:.9},{:.9})",
        m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1], m[0][2], m[1][2], m[2][2]
    )?;
    writeln!(w, "kinds: domain domain domain")?;
    writeln!(w, "endian: little")?;
    writeln!(w, "encoding: gzip")?;
    writeln!(
        w,
        "space origin: ({:.9},{:.9},{:.9})",
        m[0][3], m[1][3], m[2][3]
    )?;
    if !strip_metadata {
        for (&id, name) in label_names {
            if id > 0 {
                writeln!(w, "maskctl_label_{id}:={name}")?;
            }
        }
    }
    writeln!(w)?;

    let mut gz = GzEncoder::new(w, Compression::fast());
    match (voxels, dtype) {
        (VoxelBuffer::U8(v), StorageDtype::U8) => gz.write_all(v)?,
        (VoxelBuffer::U16(v), StorageDtype::U8) => {
            let buf: Vec<u8> = v.iter().map(|&x| x as u8).collect();
            gz.write_all(&buf)?;
        }
        (VoxelBuffer::U8(v), StorageDtype::U16) => {
            let mut buf = Vec::with_capacity(v.len() * 2);
            for &x in v {
                buf.extend_from_slice(&u16::from(x).to_le_bytes());
            }
            gz.write_all(&buf)?;
        }
        (VoxelBuffer::U16(v), StorageDtype::U16) => {
            let mut buf = Vec::with_capacity(v.len() * 2);
            for &x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            gz.write_all(&buf)?;
        }
    }
    let mut inner = gz.finish()?;
    inner.flush()?;
    inner.get_ref().sync_all()?;
    Ok(())
}
