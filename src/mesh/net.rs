//! Surface net: one point per mixed 2x2x2 cell and one outward quad per boundary face.

use super::voxels::Grid;

const NONE: u32 = u32::MAX;

pub struct Net {
    /// In voxel units of the grid; voxel centers are at whole numbers.
    pub points: Vec<[f32; 3]>,
    pub quads: Vec<[u32; 4]>,
    pub links: Links,
}

/// Which points are joined to which.
pub struct Links {
    /// Up to six neighbours per point, one per axis direction. Unused places hold the number of
    /// points, i.e. one past the last point.
    pub near: Vec<[u32; 6]>,
    /// One divided by the number of neighbours.
    pub weight: Vec<f32>,
}

pub fn surface_net(grid: &Grid) -> Net {
    let [nx, ny, nz] = grid.dims;
    let [_, sy, sz] = grid.stride();
    let mut net = Net {
        points: Vec::new(),
        quads: Vec::new(),
        links: Links {
            near: Vec::new(),
            weight: Vec::new(),
        },
    };
    // Point numbers of the cell layers below and at the current voxel layer.
    let mut below = vec![NONE; nx * ny];
    let mut here = vec![NONE; nx * ny];
    for z in 0..nz - 1 {
        std::mem::swap(&mut below, &mut here);
        here.fill(NONE);
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                if !matches!(grid.cell(x + sy * y + sz * z), 0 | 255) {
                    here[x + sy * y] = net.points.len() as u32;
                    net.points
                        .push([x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5]);
                    net.links.near.push([NONE; 6]);
                }
            }
        }
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let c = x + sy * y;
                let solid = grid.solid[c + sz * z];
                // Corners run counter-clockwise seen from the higher side of each axis.
                if solid != grid.solid[c + 1 + sz * z] {
                    let q = [below[c - sy], below[c], here[c], here[c - sy]];
                    net.add(q, [1, 2], solid);
                }
                if solid != grid.solid[c + sy + sz * z] {
                    let q = [below[c - 1], here[c - 1], here[c], below[c]];
                    net.add(q, [2, 0], solid);
                }
                if solid != grid.solid[c + sz * (z + 1)] {
                    let q = [here[c - 1 - sy], here[c - sy], here[c], here[c - 1]];
                    net.add(q, [0, 1], solid);
                }
            }
        }
    }
    let count = net.points.len() as u32;
    let Links { near, weight } = &mut net.links;
    for near in near {
        let joined = near.iter().filter(|&&n| n != NONE).count();
        weight.push(1.0 / joined as f32);
        *near = near.map(|n| n.min(count));
    }
    net
}

impl Net {
    /// `axes` are the directions from corner 0 to 1 and from corner 1 to 2.
    fn add(&mut self, q: [u32; 4], axes: [usize; 2], solid_below: bool) {
        for (a, b, axis) in [
            (q[0], q[1], axes[0]),
            (q[3], q[2], axes[0]),
            (q[1], q[2], axes[1]),
            (q[0], q[3], axes[1]),
        ] {
            self.links.near[a as usize][2 * axis + 1] = b;
            self.links.near[b as usize][2 * axis] = a;
        }
        self.quads.push(if solid_below {
            q
        } else {
            [q[3], q[2], q[1], q[0]]
        });
    }
}
