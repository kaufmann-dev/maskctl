//! Smoothing on the surface net in voxel units, so that any voxel size and shape works alike.

use rayon::prelude::*;

use super::net::{Links, Net};

const BLOCK: usize = 8192;

/// One averaging step. No value leaves the range of `+-limit` around its start. `src` has one zero
/// entry more than there are points, which unused neighbour places refer to.
fn relax<const N: usize>(
    src: &[[f32; N]],
    dst: &mut [[f32; N]],
    links: &Links,
    start: &[[f32; N]],
    factor: f32,
    limit: f32,
) {
    dst[..start.len()]
        .par_chunks_mut(BLOCK)
        .enumerate()
        .for_each(|(b, dst)| {
            let from = b * BLOCK;
            let rows = (dst.iter_mut().zip(&start[from..]))
                .zip(&src[from..])
                .zip(&links.near[from..])
                .zip(&links.weight[from..]);
            for ((((out, start), now), near), weight) in rows {
                let mut sum = [0f32; N];
                for n in near {
                    let v = &src[*n as usize];
                    for a in 0..N {
                        sum[a] += v[a];
                    }
                }
                for a in 0..N {
                    let moved = now[a] + factor * (sum[a] * weight - now[a]) - start[a];
                    // Unlike `clamp`, this compiles to vector instructions.
                    out[a] = start[a] + moved.max(-limit).min(limit);
                }
            }
        });
}

/// Alternate a shrinking and a growing step: small ripples vanish, the shape keeps its size.
fn fair<const N: usize>(
    start: &[[f32; N]],
    links: &Links,
    limit: f32,
    rounds: usize,
    factors: [f32; 2],
) -> Vec<[f32; N]> {
    let mut a = start.to_vec();
    a.push([0.0; N]);
    let mut b = a.clone();
    for _ in 0..rounds {
        relax(&a, &mut b, links, start, factors[0], limit);
        relax(&b, &mut a, links, start, factors[1], limit);
    }
    a.pop();
    a
}

/// Average a value along the surface.
pub fn spread(values: &[f32], links: &Links, rounds: usize) -> Vec<f32> {
    let start: Vec<[f32; 1]> = values.iter().map(|&v| [v]).collect();
    fair(&start, links, f32::INFINITY, rounds, [0.5, 0.5])
        .into_iter()
        .map(|[v]| v)
        .collect()
}

/// Padded to four values, which is about twice as fast as three.
fn fair_points(net: &Net, limit: f32, rounds: usize, factors: [f32; 2]) -> Vec<[f32; 3]> {
    let start: Vec<[f32; 4]> = net.points.iter().map(|&[x, y, z]| [x, y, z, 0.0]).collect();
    fair(&start, &net.links, limit, rounds, factors)
        .into_iter()
        .map(|[x, y, z, _]| [x, y, z])
        .collect()
}

/// Removes voxel steps. Every point stays inside its own cell, so details one voxel wide survive.
pub fn light(net: &Net) -> Vec<[f32; 3]> {
    fair_points(net, 0.5, 600, [0.5, -0.51])
}

/// Also removes roughness up to one voxel high, and wears down detail of that size.
pub fn strong(net: &Net) -> Vec<[f32; 3]> {
    fair_points(net, 1.0, 1500, [0.5, -0.503])
}

/// Fits each surface to its surroundings. Broad, even areas become as smooth as possible, including
/// marks a few voxels wide; areas that turn in many directions (tips, edges, grooves) keep every
/// detail of the light result. Also returns the average share of the strong result.
pub fn auto(net: &Net, light: &[[f32; 3]]) -> (Vec<[f32; 3]>, f32) {
    let strong = strong(net);
    let normal = normals(light, &net.quads);
    let shift: Vec<f32> = (0..light.len())
        .map(|i| along(&light[i], &strong[i], &normal[i]).abs())
        .collect();
    let shift = spread(&shift, &net.links, 8);
    // Length of the average direction nearby: 1 on a plane, less the more the surface turns.
    let even: Vec<f32> = fair(
        &normals(light, &net.quads),
        &net.links,
        f32::INFINITY,
        50,
        [0.5, 0.5],
    )
    .iter()
    .map(|n| step(0.93, 0.98, n.iter().map(|v| v * v).sum::<f32>().sqrt()))
    .collect();
    let share: Vec<f32> = (shift.iter().zip(&even))
        .map(|(&s, &e)| e.max(1.0 - step(0.05, 0.15, s)))
        .collect();
    let share = spread(&share, &net.links, 8);
    let mixed = mix(light, &strong, &share);
    drop(strong);

    let plate = thin_plate(net, 4000.0);
    let normal = normals(&mixed, &net.quads);
    let offset: Vec<f32> = (0..mixed.len())
        .map(|i| along(&mixed[i], &plate[i], &normal[i]))
        .collect();
    // Relief higher than about half a voxel is real and stays.
    let open: Vec<f32> = (offset.iter().zip(&even))
        .map(|(o, e)| e * (1.0 - step(0.375, 1.0, o.abs())))
        .collect();
    let open = spread(&open, &net.links, 60);
    let flat = (0..mixed.len())
        .map(|i| {
            let by = open[i] * offset[i].clamp(-1.0, 1.0);
            std::array::from_fn(|a| mixed[i][a] + by * normal[i][a])
        })
        .collect();
    (flat, share.iter().sum::<f32>() / share.len() as f32)
}

/// The surface that bends least while staying close to the net: solves `(1 + stiffness L^2) x = p`
/// by conjugate gradients. Ripples up to about `6 stiffness^(1/4)` voxels wide vanish.
fn thin_plate(net: &Net, stiffness: f32) -> Vec<[f32; 3]> {
    type P = [f32; 4];
    let count = net.points.len();
    let mean: [f64; 3] = std::array::from_fn(|a| {
        net.points.iter().map(|p| f64::from(p[a])).sum::<f64>() / count as f64
    });
    let bend = |src: &[P]| -> Vec<P> {
        (src.par_iter().zip(&net.links.near).zip(&net.links.weight))
            .map(|((p, near), weight)| {
                let mut sum = [0f32; 4];
                for v in near.iter().filter_map(|&n| src.get(n as usize)) {
                    for a in 0..4 {
                        sum[a] += v[a];
                    }
                }
                std::array::from_fn(|a| (p[a] / weight - sum[a]) / 4.0)
            })
            .collect()
    };
    // Summed in fixed blocks, so that the result does not depend on the number of threads.
    let dot = |x: &[P], y: &[P]| -> [f64; 4] {
        let blocks: Vec<[f64; 4]> = (x.par_chunks(BLOCK).zip(y.par_chunks(BLOCK)))
            .map(|(x, y)| {
                x.iter().zip(y).fold([0.0; 4], |s, (p, q)| {
                    std::array::from_fn(|a| s[a] + f64::from(p[a]) * f64::from(q[a]))
                })
            })
            .collect();
        blocks
            .iter()
            .fold([0.0; 4], |s, b| std::array::from_fn(|a| s[a] + b[a]))
    };
    let add = |x: &mut [P], y: &[P], by: [f32; 4]| {
        x.par_iter_mut().zip(y).for_each(|(p, q)| {
            for a in 0..4 {
                p[a] += by[a] * q[a];
            }
        });
    };
    let ratio = |x: [f64; 4], y: [f64; 4]| -> [f32; 4] {
        std::array::from_fn(|a| {
            if y[a] > 0.0 {
                (x[a] / y[a]) as f32
            } else {
                0.0
            }
        })
    };

    let mut x: Vec<P> = (net.points.iter())
        .map(|p| {
            let [x, y, z] = std::array::from_fn(|a| (f64::from(p[a]) - mean[a]) as f32);
            [x, y, z, 0.0]
        })
        .collect();
    let mut r = bend(&bend(&x));
    r.par_iter_mut()
        .for_each(|p| *p = p.map(|v| -stiffness * v));
    let mut d = r.clone();
    let mut rr = dot(&r, &r);
    for _ in 0..300 {
        let mut ad = bend(&bend(&d));
        ad.par_iter_mut().zip(&d).for_each(|(p, q)| {
            for a in 0..4 {
                p[a] = q[a] + stiffness * p[a];
            }
        });
        let by = ratio(rr, dot(&d, &ad));
        add(&mut x, &d, by);
        add(&mut r, &ad, by.map(|v| -v));
        let old = std::mem::replace(&mut rr, dot(&r, &r));
        let keep = ratio(rr, old);
        d.par_iter_mut().zip(&r).for_each(|(p, q)| {
            for a in 0..4 {
                p[a] = q[a] + keep[a] * p[a];
            }
        });
    }
    x.iter()
        .map(|p| std::array::from_fn(|a| (f64::from(p[a]) + mean[a]) as f32))
        .collect()
}

fn along(from: &[f32; 3], to: &[f32; 3], normal: &[f32; 3]) -> f32 {
    (0..3).map(|a| (to[a] - from[a]) * normal[a]).sum()
}

/// Rises smoothly from 0 at `a` to 1 at `b`.
fn step(a: f32, b: f32, v: f32) -> f32 {
    let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn mix(from: &[[f32; 3]], to: &[[f32; 3]], share: &[f32]) -> Vec<[f32; 3]> {
    (from.par_iter().zip(to).zip(share))
        .map(|((p, q), &s)| std::array::from_fn(|a| p[a] + s * (q[a] - p[a])))
        .collect()
}

fn normals(points: &[[f32; 3]], quads: &[[u32; 4]]) -> Vec<[f32; 3]> {
    let mut sum = vec![[0f32; 3]; points.len()];
    for q in quads {
        let [a, b, c, d] = q.map(|i| points[i as usize]);
        let u: [f32; 3] = std::array::from_fn(|k| c[k] - a[k]);
        let v: [f32; 3] = std::array::from_fn(|k| d[k] - b[k]);
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        for &i in q {
            for a in 0..3 {
                sum[i as usize][a] += n[a];
            }
        }
    }
    for n in &mut sum {
        let len = n.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        *n = n.map(|v| v / len);
    }
    sum
}
