//! RAS+ camera model for 3D raycasting and exact pixel picking.

use glam::DVec3;
use serde::{Deserialize, Serialize};

/// Canonical 6 axis views in RAS+ world space (`+X=Right, +Y=Anterior, +Z=Superior`).
/// `(name, label, azimuth_deg, elevation_deg)` where `(0, 0)` looks from `+Y` (anterior).
pub const OVERVIEW_VIEWS: &[(&str, &str, f64, f64)] = &[
    ("anterior", "anterior (+Y)", 0.0, 0.0),
    ("posterior", "posterior (-Y)", 180.0, 0.0),
    ("right", "right (+X)", 90.0, 0.0),
    ("left", "left (-X)", -90.0, 0.0),
    ("superior", "superior (+Z)", 0.0, 90.0),
    ("inferior", "inferior (-Z)", 0.0, -90.0),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Camera {
    pub position: [f64; 3],
    pub focal_point: [f64; 3],
    pub view_up: [f64; 3],
    pub parallel: bool,
    /// Half-height of the image plane at the focal plane (in physical mm).
    pub parallel_scale: f64,
    pub view_angle_deg: f64,
    pub width: u32,
    pub height: u32,
}

impl Camera {
    /// Orthonormal `(right, up, forward)` camera basis in RAS+ world space.
    pub fn basis(&self) -> (DVec3, DVec3, DVec3) {
        let pos = DVec3::from_array(self.position);
        let foc = DVec3::from_array(self.focal_point);
        let fwd = (foc - pos).normalize();
        let up_hint = DVec3::from_array(self.view_up);
        let mut right = fwd.cross(up_hint);
        if right.length_squared() < 1e-12 {
            right = fwd.cross(DVec3::Y);
            if right.length_squared() < 1e-12 {
                right = fwd.cross(DVec3::X);
            }
        }
        right = right.normalize();
        let up = right.cross(fwd).normalize();
        (right, up, fwd)
    }

    /// Physical mm per pixel at the focal plane.
    pub fn pixel_size_mm(&self) -> f64 {
        let half_h = if self.parallel {
            self.parallel_scale
        } else {
            let d =
                (DVec3::from_array(self.focal_point) - DVec3::from_array(self.position)).length();
            d * (self.view_angle_deg.to_radians() * 0.5).tan()
        };
        (2.0 * half_h) / f64::from(self.height.max(1))
    }

    /// Generate exact world ray `(origin, unit_dir)` for tile-local pixel `(u, v)` (top-left origin).
    pub fn pixel_to_ray(&self, u: f64, v: f64) -> (DVec3, DVec3) {
        let (right, up, fwd) = self.basis();
        let w = f64::from(self.width.max(1));
        let h = f64::from(self.height.max(1));
        let aspect = w / h;
        // Center of pixel (u, v) in normalized coordinates [-1, 1].
        let nx = ((u + 0.5) / w) * 2.0 - 1.0;
        let ny = 1.0 - ((v + 0.5) / h) * 2.0;

        let pos = DVec3::from_array(self.position);
        if self.parallel {
            let ox = nx * self.parallel_scale * aspect;
            let oy = ny * self.parallel_scale;
            (pos + right * ox + up * oy, fwd)
        } else {
            let tan_half = (self.view_angle_deg.to_radians() * 0.5).tan();
            let dir = (fwd + right * (nx * tan_half * aspect) + up * (ny * tan_half)).normalize();
            (pos, dir)
        }
    }
}

/// A camera placed at an exact spot, e.g. inside a cavity.
#[derive(Clone, Copy, Debug)]
pub struct FreeCamera {
    pub voxel: [f64; 3],
    /// `0` looks toward anterior (`+Y`), `90` toward right (`+X`), in RAS+ world space.
    pub yaw_deg: f64,
    /// `90` looks straight toward superior (`+Z`).
    pub pitch_deg: f64,
    /// Vertical field of view.
    pub fov_deg: f64,
}

impl FreeCamera {
    /// Unit `(forward, up)`; well defined even when looking straight up or down.
    pub fn directions(&self) -> (DVec3, DVec3) {
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();
        let (sp, cp) = self.pitch_deg.to_radians().sin_cos();
        (
            DVec3::new(sy * cp, cy * cp, sp),
            DVec3::new(-sy * sp, -cy * sp, cp),
        )
    }
}

/// Convert `(azimuth_deg, elevation_deg)` to `(to_camera_unit, safe_up_unit)` in RAS+.
/// `(0, 0)` looks from `+Y` (anterior) with `+Z` (superior) up; `(90, 0)` looks from `+X` (right).
pub fn direction_from_angles(azimuth_deg: f64, elevation_deg: f64) -> (DVec3, DVec3) {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    let to_cam = DVec3::new(az.sin() * el.cos(), az.cos() * el.cos(), el.sin()).normalize();
    let up = if el.abs() > 89.0f64.to_radians() {
        // Looking straight from +Z or -Z: put Anterior (+Y) upward!
        DVec3::Y
    } else {
        let r = (-to_cam).cross(DVec3::Z).normalize();
        r.cross(-to_cam).normalize()
    };
    (to_cam, up)
}

pub fn angles_from_direction(to_cam: DVec3) -> (f64, f64) {
    let d = to_cam.normalize();
    let el = d.z.clamp(-1.0, 1.0).asin().to_degrees();
    let az = d.x.atan2(d.y).to_degrees();
    (az, el)
}

#[allow(clippy::too_many_arguments)]
pub fn look_at(
    target: DVec3,
    to_cam: DVec3,
    up: DVec3,
    half_height: f64,
    width: u32,
    height: u32,
    clearance: f64,
    parallel: bool,
) -> Camera {
    let d = to_cam.normalize();
    let pos = target + d * clearance.max(1.0);
    Camera {
        position: pos.to_array(),
        focal_point: target.to_array(),
        view_up: up.normalize().to_array(),
        parallel,
        parallel_scale: half_height.max(1e-3),
        view_angle_deg: 35.0,
        width,
        height,
    }
}

/// Fit half-height for an AABB `(wmin, wmax)` seen from direction `to_cam`.
pub fn fit_half_height(wmin: DVec3, wmax: DVec3, to_cam: DVec3, up: DVec3, pad: f64) -> f64 {
    let fwd = -to_cam.normalize();
    let right = fwd.cross(up).normalize();
    let u = right.cross(fwd).normalize();
    let half = 0.5 * (wmax - wmin);
    let ext_r = half.x * right.x.abs() + half.y * right.y.abs() + half.z * right.z.abs();
    let ext_u = half.x * u.x.abs() + half.y * u.y.abs() + half.z * u.z.abs();
    ext_r.max(ext_u) * pad
}

pub fn overview_cameras(wmin: DVec3, wmax: DVec3, size: u32) -> Vec<(String, String, Camera)> {
    let center = 0.5 * (wmin + wmax);
    let clearance = (wmax - wmin).length() * 1.6 + 10.0;
    let mut shared_half = 0.0f64;
    for &(_, _, az, el) in OVERVIEW_VIEWS {
        let (to_cam, up) = direction_from_angles(az, el);
        shared_half = shared_half.max(fit_half_height(wmin, wmax, to_cam, up, 1.12));
    }
    OVERVIEW_VIEWS
        .iter()
        .map(|&(name, label, az, el)| {
            let (to_cam, up) = direction_from_angles(az, el);
            let cam = look_at(center, to_cam, up, shared_half, size, size, clearance, true);
            (name.to_string(), label.to_string(), cam)
        })
        .collect()
}

fn rotate_around(v: DVec3, axis: DVec3, deg: f64) -> DVec3 {
    let t = deg.to_radians();
    let k = axis.normalize();
    v * t.cos() + k.cross(v) * t.sin() + k * (k.dot(v)) * (1.0 - t.cos())
}

pub fn orbit_cameras(
    target: DVec3,
    base_az: f64,
    base_el: f64,
    half_height: f64,
    clearance: f64,
    size: u32,
    parallel: bool,
) -> Vec<(String, String, Camera)> {
    let (d0, u0) = direction_from_angles(base_az, base_el);
    let r0 = (-d0).cross(u0).normalize();
    let mut out = Vec::with_capacity(9);
    for pitch in [35.0, 0.0, -35.0] {
        for yaw in [-40.0, 0.0, 40.0] {
            let d = rotate_around(d0, u0, yaw);
            let r = rotate_around(r0, u0, yaw);
            let d = rotate_around(d, r, -pitch);
            let up = rotate_around(u0, r, -pitch);
            let (az, el) = angles_from_direction(d);
            let cam = look_at(target, d, up, half_height, size, size, clearance, parallel);
            out.push((
                format!("yaw{yaw:+.0}_pitch{pitch:+.0}"),
                format!("az {az:.0} el {el:.0}"),
                cam,
            ));
        }
    }
    out
}
