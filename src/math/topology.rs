//! 3D volumetric topology: connected components, enclosed cavities, spurs/pinches, geodesic separation.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::math::edt::edt_3d_sq;

/// 3D connected component labeling using iterative BFS (zero recursion overflow, supports 6- or 26-connectivity).
/// Returns `(labels_1based, component_sizes_indexed_by_label_minus_1)`.
pub fn connected_components_3d(
    mask: &[bool],
    dims: [usize; 3],
    conn26: bool,
) -> (Vec<u32>, Vec<u64>) {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    let mut labels = vec![0u32; total];
    let mut sizes = Vec::new();
    let mut queue = VecDeque::new();
    let mut next_id = 1u32;

    for start in 0..total {
        if !mask[start] || labels[start] != 0 {
            continue;
        }
        let cid = next_id;
        next_id += 1;
        labels[start] = cid;
        queue.push_back(start);
        let mut count = 0u64;

        while let Some(cur) = queue.pop_front() {
            count += 1;
            let x = cur % nx;
            let y = (cur / nx) % ny;
            let z = cur / (nx * ny);

            if !conn26 {
                let mut push_if = |idx: usize| {
                    if mask[idx] && labels[idx] == 0 {
                        labels[idx] = cid;
                        queue.push_back(idx);
                    }
                };
                if x > 0 {
                    push_if(cur - 1);
                }
                if x + 1 < nx {
                    push_if(cur + 1);
                }
                if y > 0 {
                    push_if(cur - nx);
                }
                if y + 1 < ny {
                    push_if(cur + nx);
                }
                if z > 0 {
                    push_if(cur - nx * ny);
                }
                if z + 1 < nz {
                    push_if(cur + nx * ny);
                }
            } else {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(nx - 1);
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(ny - 1);
                let z0 = z.saturating_sub(1);
                let z1 = (z + 1).min(nz - 1);
                for zz in z0..=z1 {
                    for yy in y0..=y1 {
                        for xx in x0..=x1 {
                            let ni = xx + nx * (yy + ny * zz);
                            if mask[ni] && labels[ni] == 0 {
                                labels[ni] = cid;
                                queue.push_back(ni);
                            }
                        }
                    }
                }
            }
        }
        sizes.push(count);
    }

    (labels, sizes)
}

/// Find every enclosed background voxel (cannot reach any of the 6 ROI boundary faces via 6-connected air).
pub fn enclosed_cavities_3d(mask: &[bool], dims: [usize; 3]) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();

    let mut seed = |x: usize, y: usize, z: usize| {
        let idx = x + nx * (y + ny * z);
        if !mask[idx] && !visited[idx] {
            visited[idx] = true;
            queue.push_back(idx);
        }
    };

    for z in 0..nz {
        for y in 0..ny {
            seed(0, y, z);
            if nx > 1 {
                seed(nx - 1, y, z);
            }
        }
    }
    for z in 0..nz {
        for x in 0..nx {
            seed(x, 0, z);
            if ny > 1 {
                seed(x, ny - 1, z);
            }
        }
    }
    for y in 0..ny {
        for x in 0..nx {
            seed(x, y, 0);
            if nz > 1 {
                seed(x, y, nz - 1);
            }
        }
    }

    let plane = nx * ny;
    while let Some(cur) = queue.pop_front() {
        let x = cur % nx;
        let y = (cur / nx) % ny;
        let z = cur / plane;
        let mut try_push = |idx: usize| {
            if !mask[idx] && !visited[idx] {
                visited[idx] = true;
                queue.push_back(idx);
            }
        };
        if x > 0 {
            try_push(cur - 1);
        }
        if x + 1 < nx {
            try_push(cur + 1);
        }
        if y > 0 {
            try_push(cur - nx);
        }
        if y + 1 < ny {
            try_push(cur + nx);
        }
        if z > 0 {
            try_push(cur - plane);
        }
        if z + 1 < nz {
            try_push(cur + plane);
        }
    }

    (0..total).map(|i| !mask[i] && !visited[i]).collect()
}

/// Detect isolated 1-voxel spurs/pimples (`<= 1` 6-connected foreground neighbors) and non-manifold
/// diagonal 2x2 edge pinches (`[1,0; 0,1]` / `[0,1; 1,0]`).
pub fn detect_spurs_and_pinches(mask: &[bool], dims: [usize; 3]) -> (Vec<usize>, Vec<usize>) {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let mut spurs = Vec::new();
    let mut pinch_flag = vec![false; plane * nz];

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let i = x + nx * (y + ny * z);
                if !mask[i] {
                    continue;
                }
                let mut n6 = 0u8;
                if x > 0 && mask[i - 1] {
                    n6 += 1;
                }
                if x + 1 < nx && mask[i + 1] {
                    n6 += 1;
                }
                if y > 0 && mask[i - nx] {
                    n6 += 1;
                }
                if y + 1 < ny && mask[i + nx] {
                    n6 += 1;
                }
                if z > 0 && mask[i - plane] {
                    n6 += 1;
                }
                if z + 1 < nz && mask[i + plane] {
                    n6 += 1;
                }
                if n6 <= 1 {
                    spurs.push(i);
                }
            }
        }
    }

    let mut check_quad = |a: usize, b: usize, c: usize, d: usize| {
        let ma = mask[a];
        let mb = mask[b];
        let mc = mask[c];
        let md = mask[d];
        if (ma && md && !mb && !mc) || (!ma && !md && mb && mc) {
            if ma {
                pinch_flag[a] = true;
                pinch_flag[d] = true;
            } else {
                pinch_flag[b] = true;
                pinch_flag[c] = true;
            }
        }
    };

    for z in 0..nz {
        for y in 0..ny.saturating_sub(1) {
            for x in 0..nx.saturating_sub(1) {
                let a = x + nx * (y + ny * z);
                check_quad(a, a + 1, a + nx, a + nx + 1);
            }
        }
    }
    for z in 0..nz.saturating_sub(1) {
        for y in 0..ny {
            for x in 0..nx.saturating_sub(1) {
                let a = x + nx * (y + ny * z);
                check_quad(a, a + 1, a + plane, a + plane + 1);
            }
        }
    }
    for z in 0..nz.saturating_sub(1) {
        for y in 0..ny.saturating_sub(1) {
            for x in 0..nx {
                let a = x + nx * (y + ny * z);
                check_quad(a, a + nx, a + plane, a + plane + nx);
            }
        }
    }

    let pinches: Vec<usize> = pinch_flag
        .into_iter()
        .enumerate()
        .filter_map(|(i, f)| f.then_some(i))
        .collect();
    (spurs, pinches)
}

/// Seeded multi-label geodesic watershed inside `mask`.
/// Returns `0` outside `mask` (or carved gap), `1` for seed-A partition, `2` for seed-B partition.
/// Uses inverse-distance-from-boundary weighting so cuts naturally localize at narrow necks/contacts.
pub fn seeded_geodesic_separate(
    mask: &[bool],
    seed_a: &[bool],
    seed_b: &[bool],
    dims: [usize; 3],
    spacing: [f32; 3],
    gap_vox: u32,
) -> Vec<u8> {
    let [nx, ny, nz] = dims;
    let plane = nx * ny;
    let total = plane * nz;

    // Step cost is higher through narrow necks (small distance to background), causing the
    // meeting front of the two geodesic waves to settle cleanly inside narrow bridges/contacts.
    let inv_mask: Vec<bool> = mask.iter().map(|&b| !b).collect();
    let d_in_sq = edt_3d_sq(&inv_mask, dims, spacing);

    let mut owner = vec![0u8; total];
    let mut dist = vec![u32::MAX; total];
    let mut heap: BinaryHeap<(Reverse<u32>, usize, u8)> = BinaryHeap::new();

    for i in 0..total {
        if !mask[i] {
            continue;
        }
        if seed_a[i] && !seed_b[i] {
            owner[i] = 1;
            dist[i] = 0;
            heap.push((Reverse(0), i, 1));
        } else if seed_b[i] && !seed_a[i] {
            owner[i] = 2;
            dist[i] = 0;
            heap.push((Reverse(0), i, 2));
        }
    }

    while let Some((Reverse(d), cur, tag)) = heap.pop() {
        if d > dist[cur] {
            continue;
        }
        let x = cur % nx;
        let y = (cur / nx) % ny;
        let z = cur / plane;

        let mut relax = |ni: usize, step_mm: f32| {
            if !mask[ni] {
                return;
            }
            let r = d_in_sq[ni].sqrt().max(0.2);
            // Weight prefers travelling through thick material and resists crossing thin bridges.
            let w = ((step_mm / (0.25 + r)) * 1000.0).max(1.0) as u32;
            let nd = d.saturating_add(w);
            if nd < dist[ni] {
                dist[ni] = nd;
                owner[ni] = tag;
                heap.push((Reverse(nd), ni, tag));
            }
        };

        if x > 0 {
            relax(cur - 1, spacing[0]);
        }
        if x + 1 < nx {
            relax(cur + 1, spacing[0]);
        }
        if y > 0 {
            relax(cur - nx, spacing[1]);
        }
        if y + 1 < ny {
            relax(cur + nx, spacing[1]);
        }
        if z > 0 {
            relax(cur - plane, spacing[2]);
        }
        if z + 1 < nz {
            relax(cur + plane, spacing[2]);
        }
    }

    if gap_vox > 0 {
        let mut interface = vec![false; total];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = x + nx * (y + ny * z);
                    let o = owner[i];
                    if o == 0 {
                        continue;
                    }
                    let opp = 3 - o;
                    let touches = (x > 0 && owner[i - 1] == opp)
                        || (x + 1 < nx && owner[i + 1] == opp)
                        || (y > 0 && owner[i - nx] == opp)
                        || (y + 1 < ny && owner[i + nx] == opp)
                        || (z > 0 && owner[i - plane] == opp)
                        || (z + 1 < nz && owner[i + plane] == opp);
                    if touches {
                        interface[i] = true;
                    }
                }
            }
        }
        let d_if_sq = edt_3d_sq(&interface, dims, [1.0, 1.0, 1.0]);
        let r2 = (gap_vox as f32 * 0.5).powi(2) + 0.01;
        for i in 0..total {
            if owner[i] != 0 && d_if_sq[i] <= r2 {
                owner[i] = 0;
            }
        }
    }

    owner
}
