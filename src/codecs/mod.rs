//! Pure-Rust volume codecs: NIfTI-1/2 (with Caret XML label table), NRRD, MetaImage, and NumPy `.npy`.

pub mod mha;
pub mod nifti;
pub mod npy;
pub mod nrrd;
pub mod scalar;

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::codecs::scalar::RawVolume;
use crate::error::{MaskctlError, Result};
use crate::geometry::VolumeGeometry;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VolumeFormat {
    Nifti,
    NiftiGz,
    Nrrd,
    Mha,
}

impl VolumeFormat {
    pub fn from_path(path: &Path) -> Result<Self> {
        let lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if lower.ends_with(".nii.gz") {
            Ok(Self::NiftiGz)
        } else if lower.ends_with(".nii") {
            Ok(Self::Nifti)
        } else if lower.ends_with(".nrrd") {
            Ok(Self::Nrrd)
        } else if lower.ends_with(".mha") {
            Ok(Self::Mha)
        } else {
            Err(MaskctlError::invalid_format(format!(
                "unsupported volume extension for {}: expected .nii, .nii.gz, .nrrd, or .mha",
                path.display()
            )))
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nifti => "nii",
            Self::NiftiGz => "nii.gz",
            Self::Nrrd => "nrrd",
            Self::Mha => "mha",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StorageDtype {
    U8,
    U16,
}

/// Dense 3D label array in Fortran index order: `idx(x, y, z) = x + nx * (y + ny * z)`.
#[derive(Clone, Debug)]
pub enum VoxelBuffer {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl VoxelBuffer {
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dtype(&self) -> StorageDtype {
        match self {
            Self::U8(_) => StorageDtype::U8,
            Self::U16(_) => StorageDtype::U16,
        }
    }

    #[inline]
    pub fn get_linear(&self, idx: usize) -> u16 {
        match self {
            Self::U8(v) => u16::from(v[idx]),
            Self::U16(v) => v[idx],
        }
    }

    pub fn max_label(&self) -> u16 {
        match self {
            Self::U8(v) => u16::from(v.iter().copied().max().unwrap_or(0)),
            Self::U16(v) => v.iter().copied().max().unwrap_or(0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct DecodedVolume {
    pub format: VolumeFormat,
    pub geometry: VolumeGeometry,
    pub voxels: VoxelBuffer,
    pub label_names: BTreeMap<u16, String>,
    pub source_dtype: StorageDtype,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportDtype {
    Auto,
    U8,
    U16,
}

impl ExportDtype {
    /// Concrete type for labels up to `max_label`; `u8` is refused when it would not fit.
    pub fn resolve(self, max_label: u16) -> Result<StorageDtype> {
        match self {
            Self::U8 if max_label > 255 => Err(MaskctlError::usage(format!(
                "cannot export as u8: volume contains label ID {max_label} > 255"
            ))),
            Self::Auto if max_label > 255 => Ok(StorageDtype::U16),
            Self::U16 => Ok(StorageDtype::U16),
            Self::U8 | Self::Auto => Ok(StorageDtype::U8),
        }
    }
}

fn read_raw(path: &Path) -> Result<(VolumeFormat, RawVolume)> {
    if !path.is_file() {
        return Err(MaskctlError::not_found(format!(
            "input volume not found: {}",
            path.display()
        )));
    }
    let fmt = VolumeFormat::from_path(path)?;
    let raw = match fmt {
        VolumeFormat::Nifti | VolumeFormat::NiftiGz => nifti::read_nifti(path)?,
        VolumeFormat::Nrrd => nrrd::read_nrrd(path)?,
        VolumeFormat::Mha => mha::read_mha(path)?,
    };
    Ok((fmt, raw))
}

pub fn load_volume(path: &Path) -> Result<DecodedVolume> {
    let (format, mut raw) = read_raw(path)?;
    let (voxels, source_dtype) = raw.decode_labels()?;
    Ok(DecodedVolume {
        format,
        geometry: raw.geometry,
        voxels,
        label_names: raw.label_names,
        source_dtype,
    })
}

/// Load a grey-value image: signed and fractional voxels in the file's own grid (x fastest).
pub fn load_intensities(path: &Path) -> Result<(VolumeGeometry, Vec<f32>)> {
    Ok(read_raw(path)?.1.into_intensities())
}

pub fn save_volume(
    path: &Path,
    geometry: &VolumeGeometry,
    voxels: &VoxelBuffer,
    label_names: &BTreeMap<u16, String>,
    dtype: ExportDtype,
    strip_metadata: bool,
) -> Result<(VolumeFormat, StorageDtype, u64)> {
    let fmt = VolumeFormat::from_path(path)?;
    let max_lbl = voxels.max_label();
    let out_dtype = dtype.resolve(max_lbl)?;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let suffix = format!(".{}", fmt.as_str());
    let tmp = tempfile::Builder::new()
        .prefix(".maskctl-export-")
        .suffix(&suffix)
        .tempfile_in(parent)?;
    let tmp_path = tmp.path().to_path_buf();

    match fmt {
        VolumeFormat::Nifti => nifti::write_nifti(
            &tmp_path,
            geometry,
            voxels,
            label_names,
            out_dtype,
            false,
            strip_metadata,
        )?,
        VolumeFormat::NiftiGz => nifti::write_nifti(
            &tmp_path,
            geometry,
            voxels,
            label_names,
            out_dtype,
            true,
            strip_metadata,
        )?,
        VolumeFormat::Nrrd => nrrd::write_nrrd(
            &tmp_path,
            geometry,
            voxels,
            label_names,
            out_dtype,
            strip_metadata,
        )?,
        VolumeFormat::Mha => mha::write_mha(
            &tmp_path,
            geometry,
            voxels,
            label_names,
            out_dtype,
            strip_metadata,
        )?,
    }

    // Read-back verification of geometry and voxel count before atomic publish.
    let verify = load_volume(&tmp_path)?;
    if verify.geometry.dimensions != geometry.dimensions || verify.voxels.len() != voxels.len() {
        return Err(MaskctlError::Internal(
            "exported volume failed read-back geometry verification".into(),
        ));
    }

    let bytes = std::fs::metadata(&tmp_path)?.len();
    tmp.persist(path).map_err(|e| MaskctlError::Io(e.error))?;
    Ok((fmt, out_dtype, bytes))
}

/// Load a JSON label-names file (`{"1": "shell", "2": "core"}`).
pub fn load_label_names_json(path: &Path) -> Result<BTreeMap<u16, String>> {
    let text = std::fs::read_to_string(path)?;
    let raw: BTreeMap<String, String> = serde_json::from_str(&text)
        .map_err(|e| MaskctlError::usage(format!("invalid label-names JSON: {e}")))?;
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        let id: u16 = k.parse().map_err(|_| {
            MaskctlError::usage(format!(
                "label-names key {k:?} is not a positive integer ID"
            ))
        })?;
        if id == 0 {
            return Err(MaskctlError::usage(
                "label-names keys must be positive (> 0); label 0 is background",
            ));
        }
        let name = v.trim();
        if name.is_empty() {
            return Err(MaskctlError::usage(format!(
                "label {id} must have a non-empty name"
            )));
        }
        out.insert(id, name.to_string());
    }
    Ok(out)
}
