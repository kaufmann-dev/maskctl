//! Volume coordinate geometry, RAS+ affine transforms, oriented axes, and voxel boxes.

use std::time::{SystemTime, UNIX_EPOCH};

use glam::{DMat3, DMat4, DVec3};
use serde::{Deserialize, Serialize};

use crate::error::{MaskctlError, Result};

pub type Matrix4 = [[f64; 4]; 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AxisCode {
    R,
    L,
    A,
    P,
    S,
    I,
}

impl AxisCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::R => "R",
            Self::L => "L",
            Self::A => "A",
            Self::P => "P",
            Self::S => "S",
            Self::I => "I",
        }
    }

    pub const fn opposite(self) -> Self {
        match self {
            Self::R => Self::L,
            Self::L => Self::R,
            Self::A => Self::P,
            Self::P => Self::A,
            Self::S => Self::I,
            Self::I => Self::S,
        }
    }

    /// Which canonical RAS+ world axis (0=R/L, 1=A/P, 2=S/I) and sign (+1 for R/A/S, -1 for L/P/I).
    pub const fn world_axis_sign(self) -> (usize, f64) {
        match self {
            Self::R => (0, 1.0),
            Self::L => (0, -1.0),
            Self::A => (1, 1.0),
            Self::P => (1, -1.0),
            Self::S => (2, 1.0),
            Self::I => (2, -1.0),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VolumeGeometry {
    pub dimensions: [u32; 3],
    /// Row-major 4x4 affine mapping voxel index `[i, j, k, 1]` to RAS+ physical world coordinates.
    pub index_to_world: Matrix4,
    /// Row-major inverse mapping RAS+ physical world coordinates to continuous voxel index.
    pub world_to_index: Matrix4,
    /// Voxel spacing in physical units along voxel axes `[i, j, k]`.
    pub spacing: [f64; 3],
    /// Predominant RAS+ direction of each increasing voxel axis `[i, j, k]`.
    pub axis_codes: [AxisCode; 3],
    pub units: String,
}

impl VolumeGeometry {
    pub fn new(
        dimensions: [u32; 3],
        index_to_world: Matrix4,
        units: impl Into<String>,
    ) -> Result<Self> {
        if dimensions.contains(&0) {
            return Err(MaskctlError::invalid_format(format!(
                "volume dimensions must all be positive, got {dimensions:?}"
            )));
        }
        let mat = row_major_to_dmat4(index_to_world);
        let det = mat.determinant();
        if !det.is_finite() || det.abs() < 1e-12 {
            return Err(MaskctlError::invalid_format(
                "volume index-to-world affine matrix is singular or non-finite",
            ));
        }
        let inv = mat.inverse();
        let world_to_index = dmat4_to_row_major(inv);
        let spacing = [
            DVec3::new(
                index_to_world[0][0],
                index_to_world[1][0],
                index_to_world[2][0],
            )
            .length(),
            DVec3::new(
                index_to_world[0][1],
                index_to_world[1][1],
                index_to_world[2][1],
            )
            .length(),
            DVec3::new(
                index_to_world[0][2],
                index_to_world[1][2],
                index_to_world[2][2],
            )
            .length(),
        ];
        if spacing.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(MaskctlError::invalid_format(format!(
                "non-positive voxel spacing: {spacing:?}"
            )));
        }
        let axis_codes = infer_axis_codes(&index_to_world);
        Ok(Self {
            dimensions,
            index_to_world,
            world_to_index,
            spacing,
            axis_codes,
            units: units.into(),
        })
    }

    pub fn from_origin_spacing(
        dimensions: [u32; 3],
        origin: [f64; 3],
        spacing: [f64; 3],
    ) -> Result<Self> {
        let m = [
            [spacing[0], 0.0, 0.0, origin[0]],
            [0.0, spacing[1], 0.0, origin[1]],
            [0.0, 0.0, spacing[2], origin[2]],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Self::new(dimensions, m, "mm")
    }

    pub fn voxel_count(&self) -> u64 {
        u64::from(self.dimensions[0])
            * u64::from(self.dimensions[1])
            * u64::from(self.dimensions[2])
    }

    pub fn voxel_volume_mm3(&self) -> f64 {
        let a = DMat3::from_cols(
            DVec3::new(
                self.index_to_world[0][0],
                self.index_to_world[1][0],
                self.index_to_world[2][0],
            ),
            DVec3::new(
                self.index_to_world[0][1],
                self.index_to_world[1][1],
                self.index_to_world[2][1],
            ),
            DVec3::new(
                self.index_to_world[0][2],
                self.index_to_world[1][2],
                self.index_to_world[2][2],
            ),
        );
        a.determinant().abs()
    }

    pub fn voxel_to_world(&self, ijk: [f64; 3]) -> [f64; 3] {
        let m = &self.index_to_world;
        [
            m[0][0] * ijk[0] + m[0][1] * ijk[1] + m[0][2] * ijk[2] + m[0][3],
            m[1][0] * ijk[0] + m[1][1] * ijk[1] + m[1][2] * ijk[2] + m[1][3],
            m[2][0] * ijk[0] + m[2][1] * ijk[1] + m[2][2] * ijk[2] + m[2][3],
        ]
    }

    pub fn voxel_to_world_vec(&self, ijk: DVec3) -> DVec3 {
        let p = self.voxel_to_world([ijk.x, ijk.y, ijk.z]);
        DVec3::new(p[0], p[1], p[2])
    }

    pub fn world_to_voxel(&self, xyz: [f64; 3]) -> [f64; 3] {
        let m = &self.world_to_index;
        [
            m[0][0] * xyz[0] + m[0][1] * xyz[1] + m[0][2] * xyz[2] + m[0][3],
            m[1][0] * xyz[0] + m[1][1] * xyz[1] + m[1][2] * xyz[2] + m[1][3],
            m[2][0] * xyz[0] + m[2][1] * xyz[1] + m[2][2] * xyz[2] + m[2][3],
        ]
    }

    pub fn world_to_voxel_vec(&self, xyz: DVec3) -> DVec3 {
        let p = self.world_to_voxel([xyz.x, xyz.y, xyz.z]);
        DVec3::new(p[0], p[1], p[2])
    }

    pub fn voxel_dir_to_world(&self, dir: DVec3) -> DVec3 {
        let m = &self.index_to_world;
        DVec3::new(
            m[0][0] * dir.x + m[0][1] * dir.y + m[0][2] * dir.z,
            m[1][0] * dir.x + m[1][1] * dir.y + m[1][2] * dir.z,
            m[2][0] * dir.x + m[2][1] * dir.y + m[2][2] * dir.z,
        )
    }

    pub fn world_dir_to_voxel(&self, dir: DVec3) -> DVec3 {
        let m = &self.world_to_index;
        DVec3::new(
            m[0][0] * dir.x + m[0][1] * dir.y + m[0][2] * dir.z,
            m[1][0] * dir.x + m[1][1] * dir.y + m[1][2] * dir.z,
            m[2][0] * dir.x + m[2][1] * dir.y + m[2][2] * dir.z,
        )
    }

    /// Orientation code string, e.g. `"LPS"` or `"RAS"`.
    pub fn orientation_string(&self) -> String {
        format!(
            "{}{}{}",
            self.axis_codes[0].as_str(),
            self.axis_codes[1].as_str(),
            self.axis_codes[2].as_str()
        )
    }

    /// Find which voxel axis (`0=i, 1=j, 2=k`) aligns with a canonical RAS+ world axis
    /// (`0=R/L, 1=A/P, 2=S/I`), returning `(voxel_axis, sign)` where `sign = +1` if increasing
    /// voxel index moves along `+R/+A/+S` and `-1` otherwise.
    pub fn voxel_axis_for_world(&self, world_axis: usize) -> (usize, f64) {
        for (vox_axis, code) in self.axis_codes.iter().enumerate() {
            let (wa, sign) = code.world_axis_sign();
            if wa == world_axis {
                return (vox_axis, sign);
            }
        }
        (world_axis.min(2), 1.0)
    }

    /// Resolve axis names `x|y|z|i|j|k|sagittal|coronal|axial` to voxel axis index `0|1|2`.
    pub fn resolve_axis(&self, name: &str) -> Result<usize> {
        match name.to_ascii_lowercase().as_str() {
            "x" | "i" => Ok(0),
            "y" | "j" => Ok(1),
            "z" | "k" => Ok(2),
            "sagittal" | "lr" | "rl" => Ok(self.voxel_axis_for_world(0).0),
            "coronal" | "ap" | "pa" => Ok(self.voxel_axis_for_world(1).0),
            "axial" | "transverse" | "si" | "is" => Ok(self.voxel_axis_for_world(2).0),
            other => Err(MaskctlError::usage(format!(
                "invalid axis {other:?}: use x, y, z, sagittal, coronal, or axial"
            ))),
        }
    }

    /// World-space AABB enclosing voxel corners `[-0.5, dim - 0.5]`.
    pub fn world_bounds(&self) -> ([f64; 3], [f64; 3]) {
        self.voxel_box_to_world_bounds(VoxelBox::full(self.dimensions))
    }

    pub fn voxel_box_to_world_bounds(&self, b: VoxelBox) -> ([f64; 3], [f64; 3]) {
        let lo_f = [
            f64::from(b.min[0]) - 0.5,
            f64::from(b.min[1]) - 0.5,
            f64::from(b.min[2]) - 0.5,
        ];
        let hi_f = [
            f64::from(b.max[0]) + 0.5,
            f64::from(b.max[1]) + 0.5,
            f64::from(b.max[2]) + 0.5,
        ];
        let mut wmin = [f64::INFINITY; 3];
        let mut wmax = [f64::NEG_INFINITY; 3];
        for xi in 0..2 {
            for yi in 0..2 {
                for zi in 0..2 {
                    let p = self.voxel_to_world([
                        if xi == 0 { lo_f[0] } else { hi_f[0] },
                        if yi == 0 { lo_f[1] } else { hi_f[1] },
                        if zi == 0 { lo_f[2] } else { hi_f[2] },
                    ]);
                    for a in 0..3 {
                        wmin[a] = wmin[a].min(p[a]);
                        wmax[a] = wmax[a].max(p[a]);
                    }
                }
            }
        }
        (wmin, wmax)
    }

    /// Convert a physical world AABB into the tightest clamped inclusive voxel box.
    pub fn world_bounds_to_voxel_box(&self, wmin: [f64; 3], wmax: [f64; 3]) -> Option<VoxelBox> {
        let mut vmin = [f64::INFINITY; 3];
        let mut vmax = [f64::NEG_INFINITY; 3];
        for xi in 0..2 {
            for yi in 0..2 {
                for zi in 0..2 {
                    let p = self.world_to_voxel([
                        if xi == 0 { wmin[0] } else { wmax[0] },
                        if yi == 0 { wmin[1] } else { wmax[1] },
                        if zi == 0 { wmin[2] } else { wmax[2] },
                    ]);
                    for a in 0..3 {
                        vmin[a] = vmin[a].min(p[a]);
                        vmax[a] = vmax[a].max(p[a]);
                    }
                }
            }
        }
        let mut lo = [0u32; 3];
        let mut hi = [0u32; 3];
        for a in 0..3 {
            let max_i = self.dimensions[a] as i64 - 1;
            let l = vmin[a].floor() as i64;
            let h = vmax[a].ceil() as i64;
            if h < 0 || l > max_i {
                return None;
            }
            lo[a] = l.clamp(0, max_i) as u32;
            hi[a] = h.clamp(0, max_i) as u32;
        }
        Some(VoxelBox { min: lo, max: hi })
    }
}

/// Inclusive integer voxel bounding box `[min[0]..=max[0]] x [min[1]..=max[1]] x [min[2]..=max[2]]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VoxelBox {
    pub min: [u32; 3],
    pub max: [u32; 3],
}

impl VoxelBox {
    pub fn new(min: [u32; 3], max: [u32; 3]) -> Result<Self> {
        if min[0] > max[0] || min[1] > max[1] || min[2] > max[2] {
            return Err(MaskctlError::usage(format!(
                "invalid voxel box: min {min:?} must be <= max {max:?}"
            )));
        }
        Ok(Self { min, max })
    }

    pub fn full(dims: [u32; 3]) -> Self {
        Self {
            min: [0, 0, 0],
            max: [
                dims[0].saturating_sub(1),
                dims[1].saturating_sub(1),
                dims[2].saturating_sub(1),
            ],
        }
    }

    pub fn clamped(self, dims: [u32; 3]) -> Option<Self> {
        if dims.contains(&0) {
            return None;
        }
        let mut min = [0u32; 3];
        let mut max = [0u32; 3];
        for a in 0..3 {
            if self.min[a] >= dims[a] {
                return None;
            }
            min[a] = self.min[a];
            max[a] = self.max[a].min(dims[a] - 1);
            if min[a] > max[a] {
                return None;
            }
        }
        Some(Self { min, max })
    }

    pub fn padded(self, pad: u32, dims: [u32; 3]) -> Self {
        Self {
            min: [
                self.min[0].saturating_sub(pad),
                self.min[1].saturating_sub(pad),
                self.min[2].saturating_sub(pad),
            ],
            max: [
                self.max[0].saturating_add(pad).min(dims[0] - 1),
                self.max[1].saturating_add(pad).min(dims[1] - 1),
                self.max[2].saturating_add(pad).min(dims[2] - 1),
            ],
        }
    }

    pub fn size(self) -> [u32; 3] {
        [
            self.max[0] - self.min[0] + 1,
            self.max[1] - self.min[1] + 1,
            self.max[2] - self.min[2] + 1,
        ]
    }

    pub fn voxel_count(self) -> u64 {
        let s = self.size();
        u64::from(s[0]) * u64::from(s[1]) * u64::from(s[2])
    }

    pub fn contains(self, p: [u32; 3]) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[1] >= self.min[1]
            && p[1] <= self.max[1]
            && p[2] >= self.min[2]
            && p[2] <= self.max[2]
    }

    pub fn intersect(self, other: Self) -> Option<Self> {
        let min = [
            self.min[0].max(other.min[0]),
            self.min[1].max(other.min[1]),
            self.min[2].max(other.min[2]),
        ];
        let max = [
            self.max[0].min(other.max[0]),
            self.max[1].min(other.max[1]),
            self.max[2].min(other.max[2]),
        ];
        if min[0] <= max[0] && min[1] <= max[1] && min[2] <= max[2] {
            Some(Self { min, max })
        } else {
            None
        }
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    pub fn center(self) -> [f64; 3] {
        [
            0.5 * (f64::from(self.min[0]) + f64::from(self.max[0])),
            0.5 * (f64::from(self.min[1]) + f64::from(self.max[1])),
            0.5 * (f64::from(self.min[2]) + f64::from(self.max[2])),
        ]
    }
}

pub fn row_major_to_dmat4(m: Matrix4) -> DMat4 {
    DMat4::from_cols_array_2d(&[
        [m[0][0], m[1][0], m[2][0], m[3][0]],
        [m[0][1], m[1][1], m[2][1], m[3][1]],
        [m[0][2], m[1][2], m[2][2], m[3][2]],
        [m[0][3], m[1][3], m[2][3], m[3][3]],
    ])
}

pub fn dmat4_to_row_major(m: DMat4) -> Matrix4 {
    let c = m.to_cols_array_2d();
    [
        [c[0][0], c[1][0], c[2][0], c[3][0]],
        [c[0][1], c[1][1], c[2][1], c[3][1]],
        [c[0][2], c[1][2], c[2][2], c[3][2]],
        [c[0][3], c[1][3], c[2][3], c[3][3]],
    ]
}

/// Infer closest orthogonal RAS+ axis codes for columns of `index_to_world`.
fn infer_axis_codes(m: &Matrix4) -> [AxisCode; 3] {
    let mut cols = [DVec3::ZERO; 3];
    for c in 0..3 {
        let v = DVec3::new(m[0][c], m[1][c], m[2][c]);
        let len = v.length();
        cols[c] = if len > 0.0 { v / len } else { DVec3::ZERO };
    }
    // Find best permutation of world axes (0, 1, 2) maximizing sum of |dot|.
    let perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut best_perm = [0usize, 1, 2];
    let mut best_score = -1.0f64;
    for perm in perms {
        let score = cols[0][perm[0]].abs() + cols[1][perm[1]].abs() + cols[2][perm[2]].abs();
        if score > best_score {
            best_score = score;
            best_perm = perm;
        }
    }
    let code_for = |world_axis: usize, sign: f64| match (world_axis, sign >= 0.0) {
        (0, true) => AxisCode::R,
        (0, false) => AxisCode::L,
        (1, true) => AxisCode::A,
        (1, false) => AxisCode::P,
        (2, true) => AxisCode::S,
        _ => AxisCode::I,
    };
    [
        code_for(best_perm[0], cols[0][best_perm[0]]),
        code_for(best_perm[1], cols[1][best_perm[1]]),
        code_for(best_perm[2], cols[2][best_perm[2]]),
    ]
}

/// Current UTC timestamp in ISO-8601 seconds precision (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_lps_from_negative_xy_affine() {
        let m = [
            [-0.4, 0.0, 0.0, 134.0],
            [0.0, -0.4, 0.0, 294.4],
            [0.0, 0.0, 0.4, -680.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let g = VolumeGeometry::new([615, 672, 622], m, "mm").unwrap();
        assert_eq!(g.orientation_string(), "LPS");
        assert_eq!(g.voxel_axis_for_world(0), (0, -1.0));
        assert_eq!(g.voxel_axis_for_world(1), (1, -1.0));
        assert_eq!(g.voxel_axis_for_world(2), (2, 1.0));
        assert_eq!(g.resolve_axis("sagittal").unwrap(), 0);
        assert_eq!(g.resolve_axis("coronal").unwrap(), 1);
        assert_eq!(g.resolve_axis("axial").unwrap(), 2);
        let w = g.voxel_to_world([10.0, 20.0, 30.0]);
        let back = g.world_to_voxel(w);
        assert!((back[0] - 10.0).abs() < 1e-9);
        assert!((back[1] - 20.0).abs() < 1e-9);
        assert!((back[2] - 30.0).abs() < 1e-9);
    }
}
