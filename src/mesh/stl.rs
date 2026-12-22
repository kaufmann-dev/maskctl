//! Binary STL and the final check of what was written.

use std::collections::HashMap;

use glam::DVec3;

use super::Triangles;
use super::bvh::{Bvh, corners};
use crate::error::{MaskctlError, Result};

pub fn encode(points: &[[f32; 3]], faces: &[[u32; 3]]) -> Vec<u8> {
    let mut out = vec![0u8; 80];
    out[..12].copy_from_slice(b"maskctl mesh");
    out.reserve(4 + 50 * faces.len());
    out.extend((faces.len() as u32).to_le_bytes());
    for &f in faces {
        let [a, b, c] = corners(points, f);
        let n = (b - a).cross(c - a).normalize_or_zero();
        out.extend(n.to_array().iter().flat_map(|&v| (v as f32).to_le_bytes()));
        for v in f {
            out.extend(points[v as usize].iter().flat_map(|v| v.to_le_bytes()));
        }
        out.extend([0, 0]);
    }
    out
}

/// Read a binary STL back, joining corners at exactly the same place.
pub fn decode(bytes: &[u8]) -> Result<Triangles> {
    let bad = || MaskctlError::Internal("the written STL cannot be read back".into());
    let count = bytes.get(80..84).ok_or_else(bad)?;
    let count = u32::from_le_bytes(count.try_into().map_err(|_| bad())?) as usize;
    let body = bytes.get(84..84 + 50 * count).ok_or_else(bad)?;
    let mut number: HashMap<[u32; 3], u32> = HashMap::with_capacity(count / 2);
    let mut points = Vec::with_capacity(count / 2);
    let faces = body
        .as_chunks::<50>()
        .0
        .iter()
        .map(|rec| {
            std::array::from_fn(|c| {
                let p: [f32; 3] = std::array::from_fn(|a| {
                    let at = 12 + 12 * c + 4 * a;
                    // Adding zero turns -0.0 into 0.0, which is the same place.
                    f32::from_le_bytes([rec[at], rec[at + 1], rec[at + 2], rec[at + 3]]) + 0.0
                });
                *number.entry(p.map(f32::to_bits)).or_insert_with(|| {
                    points.push(p);
                    points.len() as u32 - 1
                })
            })
        })
        .collect();
    Ok((points, faces))
}

#[derive(Clone, Debug, Default)]
pub struct Shells {
    pub pieces: usize,
    /// Closed air pockets inside the pieces.
    pub cavities: usize,
    pub through_holes: i64,
    pub volume: f64,
}

/// Shells of a closed surface whose faces all point outward and do not cross, or what is wrong.
pub fn inspect(
    points: &[[f32; 3]],
    faces: &[[u32; 3]],
) -> std::result::Result<Shells, &'static str> {
    if faces.is_empty() {
        return Err("it has no faces");
    }
    let mut next: HashMap<(u32, u32), u32> = HashMap::with_capacity(3 * faces.len());
    for (i, f) in faces.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            if a == b || next.insert((a, b), i as u32).is_some() {
                return Err("some edges do not join exactly two faces");
            }
        }
    }
    if next.keys().any(|&(a, b)| !next.contains_key(&(b, a))) {
        return Err("the surface is not closed");
    }
    // Faces around each point must form a single fan.
    let mut degree = vec![0u32; points.len()];
    let mut some_face = vec![0u32; points.len()];
    for (i, f) in faces.iter().enumerate() {
        for &v in f {
            degree[v as usize] += 1;
            some_face[v as usize] = i as u32;
        }
    }
    for v in 0..points.len() as u32 {
        let first = some_face[v as usize];
        let mut face = first;
        let mut steps = 0;
        loop {
            let f = faces[face as usize];
            let k = (0..3).find(|&k| f[k] == v).unwrap_or(0);
            face = next[&(v, f[(k + 2) % 3])];
            steps += 1;
            if face == first || steps > degree[v as usize] {
                break;
            }
        }
        if steps != degree[v as usize] {
            return Err("the surface touches itself at a point");
        }
    }
    if !Bvh::new(points, faces).crossing().is_empty() {
        return Err("some faces cross");
    }

    let mut out = Shells::default();
    let mut seen = vec![false; faces.len()];
    let origin = DVec3::from_array(points[0].map(f64::from));
    for start in 0..faces.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut todo = vec![start];
        let mut volume = 0.0;
        while let Some(i) = todo.pop() {
            let f = faces[i];
            let [a, b, c] = corners(points, f).map(|p| p - origin);
            volume += a.dot(b.cross(c)) / 6.0;
            for k in 0..3 {
                let n = next[&(f[(k + 1) % 3], f[k])] as usize;
                if !seen[n] {
                    seen[n] = true;
                    todo.push(n);
                }
            }
        }
        out.volume += volume;
        if volume > 0.0 {
            out.pieces += 1;
        } else {
            out.cavities += 1;
        }
    }
    if out.pieces == 0 {
        return Err("it is inside out");
    }
    let euler = points.len() as i64 - faces.len() as i64 / 2;
    out.through_holes = (out.pieces + out.cavities) as i64 - euler / 2;
    Ok(out)
}
