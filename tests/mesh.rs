//! End-to-end tests of `maskctl mesh` on shapes whose true surface is known.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::run_json;
use glam::DVec3;
use maskctl::codecs::{ExportDtype, VoxelBuffer, save_volume};
use maskctl::geometry::{Matrix4, VolumeGeometry};
use maskctl::mesh::stl::{decode, inspect};
use serde_json::Value;

type Mesh = (Vec<[f32; 3]>, Vec<[u32; 3]>);

fn workspace(
    dir: &Path,
    dims: [u32; 3],
    affine: Matrix4,
    label: impl Fn([u32; 3]) -> u8,
) -> PathBuf {
    let geom = VolumeGeometry::new(dims, affine, "mm").unwrap();
    let mut data = Vec::new();
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            data.extend((0..dims[0]).map(|x| label([x, y, z])));
        }
    }
    let input = dir.join("in.nii.gz");
    let names = BTreeMap::from([(1, "one".to_string()), (2, "two".to_string())]);
    let buf = VoxelBuffer::U8(data);
    save_volume(&input, &geom, &buf, &names, ExportDtype::Auto, false).unwrap();
    let ws = dir.join(".maskwork");
    let (code, v) = run_json(&ws, &["init", input.to_str().unwrap()]);
    assert_eq!(code, 0, "{v}");
    ws
}

fn grid(spacing: [f64; 3], origin: [f64; 3]) -> Matrix4 {
    let [x, y, z] = spacing;
    [
        [x, 0.0, 0.0, origin[0]],
        [0.0, y, 0.0, origin[1]],
        [0.0, 0.0, z, origin[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Run `mesh`, read the file, and check it independently of what the command reports.
fn mesh(ws: &Path, name: &str, args: &[&str]) -> (Value, Mesh) {
    let out = ws.with_file_name(name);
    let (code, v) = run_json(ws, &[&["mesh", out.to_str().unwrap()], args].concat());
    assert_eq!(code, 0, "{args:?}: {v}");
    let (points, faces) = decode(&std::fs::read(&out).unwrap()).unwrap();
    let shells = inspect(&points, &faces).unwrap();
    assert_eq!(v["pieces"], shells.pieces);
    assert_eq!(v["through_holes"], shells.through_holes);
    assert_eq!(v["faces"], faces.len());
    (v, (points, faces))
}

fn rounded_box(p: DVec3, half: DVec3) -> f64 {
    let q = p.abs() - half;
    q.max(DVec3::ZERO).length() + q.max_element().min(0.0)
}

/// Signed distance (approximate for the bumpy ball) in mm, on a tilted grid.
fn shape(name: &str, p: DVec3) -> f64 {
    let tilted = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.3, 0.5, 0.2) * p;
    match name {
        "sphere" => p.length() - 9.0,
        "cube" => rounded_box(tilted, DVec3::splat(6.0)),
        "plate" => rounded_box(tilted, DVec3::new(9.0, 7.0, 0.8)),
        _ => {
            let w = tilted * 1.1;
            0.8 * (p.length() - 8.0 - 0.8 * w.x.sin() * w.y.sin() * w.z.sin())
        }
    }
}

/// Area-weighted angle to the true surface in degrees, and the 99th percentile of the distance.
fn errors(name: &str, (points, faces): &Mesh) -> (f64, f64) {
    let at = |v: u32| DVec3::from_array(points[v as usize].map(f64::from));
    let (mut sum, mut area) = (0.0, 0.0);
    for f in faces {
        let [a, b, c] = f.map(at);
        let n = (b - a).cross(c - a);
        let mid = (a + b + c) / 3.0;
        let e = 1e-3;
        let slope = |d: DVec3| shape(name, mid + d * e) - shape(name, mid - d * e);
        let truth = DVec3::new(slope(DVec3::X), slope(DVec3::Y), slope(DVec3::Z));
        sum += n.length() * n.angle_between(truth).to_degrees();
        area += n.length();
    }
    let mut off: Vec<f64> = points
        .iter()
        .map(|p| shape(name, DVec3::from_array(p.map(f64::from))).abs())
        .collect();
    off.sort_by(f64::total_cmp);
    (sum / area, off[off.len() * 99 / 100])
}

/// Allowed angle for `auto`, relative to `light` as well: detail must not be worn down.
fn check_shape(name: &str, max_angle: [f64; 3]) {
    let grids = [[0.4; 3], [0.8; 3], [0.4, 0.4, 1.2]];
    for (spacing, max_angle) in grids.into_iter().zip(max_angle) {
        let dir = tempfile::tempdir().unwrap();
        let half = spacing.map(|s| (11.0 / s) as u32);
        let origin: [f64; 3] = std::array::from_fn(|a| -f64::from(half[a]) * spacing[a]);
        let ws = workspace(
            dir.path(),
            half.map(|h| 2 * h + 1),
            grid(spacing, origin),
            |v| {
                let p = std::array::from_fn(|a| origin[a] + f64::from(v[a]) * spacing[a]);
                u8::from(shape(name, DVec3::from_array(p)) < 0.0)
            },
        );
        let (v, auto) = mesh(&ws, "auto.stl", &[]);
        let (_, light) = mesh(&ws, "light.stl", &["--smooth", "light"]);
        assert_eq!((&v["pieces"], &v["through_holes"]), (&1.into(), &0.into()));
        let (angle, off) = errors(name, &auto);
        let (light_angle, _) = errors(name, &light);
        let voxel = spacing[2];
        println!(
            "{name} {spacing:?}: auto {angle:.2} deg, {off:.2} mm; light {light_angle:.2} deg"
        );
        assert!(angle < max_angle, "{name} {spacing:?}: {angle} degrees");
        // Known limit: on flat voxels, relief lower than the longest side is worn down a little.
        let slack = if name == "bumps" && spacing[2] > spacing[0] {
            1.2
        } else {
            1.15
        };
        assert!(
            angle < slack * light_angle,
            "{name} {spacing:?}: {angle} / {light_angle}"
        );
        assert!(off < 0.6 * voxel, "{name} {spacing:?}: {off} mm");
        let (volume, voxels) = (v["volume_mm3"].as_f64(), v["label_volume_mm3"].as_f64());
        let ratio = volume.unwrap() / voxels.unwrap();
        assert!(
            (0.94..1.06).contains(&ratio),
            "{name} {spacing:?}: volume {ratio}"
        );
    }
}

#[test]
fn sphere_is_smooth_at_any_voxel_size() {
    check_shape("sphere", [2.0, 3.0, 4.0]);
}

#[test]
fn cube_keeps_its_edges() {
    check_shape("cube", [7.0, 12.0, 11.0]);
}

#[test]
fn thin_plate_keeps_its_rim() {
    check_shape("plate", [7.0, 11.0, 12.0]);
}

#[test]
fn small_bumps_survive() {
    check_shape("bumps", [9.0, 20.0, 17.0]);
}

#[test]
fn neighbours_one_voxel_apart_do_not_touch_and_labels_stay_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    // Two blocks with uneven faces towards each other and exactly one open voxel between them.
    let wall = |y: u32, z: u32| 15 + (y / 4 + z / 5) % 2;
    let ws = workspace(
        dir.path(),
        [32; 3],
        grid([0.5; 3], [0.0; 3]),
        |[x, y, z]| {
            let inside = [x, y, z].iter().all(|v| (3..29).contains(v));
            match x.cmp(&wall(y, z)) {
                _ if !inside => 0,
                std::cmp::Ordering::Less => 1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 2,
            }
        },
    );
    let (v, one) = mesh(&ws, "one.stl", &["--labels", "one", "--close-slits"]);
    assert_eq!(v["labels"], serde_json::json!([1]));
    let (_, two) = mesh(&ws, "two.stl", &["--labels", "2", "--close-slits"]);
    let shift = one.0.len() as u32;
    let points = [one.0, two.0].concat();
    let moved = two.1.iter().map(|f| f.map(|v| v + shift));
    let faces: Vec<[u32; 3]> = one.1.iter().copied().chain(moved).collect();
    assert_eq!(inspect(&points, &faces).unwrap().pieces, 2, "no crossing");
    let (_, log) = run_json(&ws, &["log"]);
    assert_eq!(log["revisions"].as_array().unwrap().len(), 1);
}

#[test]
fn voxels_that_touch_only_at_edges_and_corners_give_a_valid_surface() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [24; 3], grid([1.0; 3], [0.0; 3]), |p| {
        let block = |lo: [u32; 3]| (0..3).all(|a| (lo[a]..lo[a] + 6).contains(&p[a]));
        // The second meets the first at a corner, the third along an edge.
        u8::from(block([3, 3, 3]) || block([9, 9, 9]) || block([9, 9, 3]))
    });
    let (v, _) = mesh(&ws, "m.stl", &[]);
    let changed = &v["voxels"];
    let count = |k: &str| changed[k].as_u64().unwrap();
    assert!((1..40).contains(&(count("pinches_added") + count("pinches_removed"))));
}

#[test]
fn only_tiny_slits_that_run_through_are_closed() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(
        dir.path(),
        [40, 24, 24],
        grid([0.5; 3], [0.0; 3]),
        |[x, y, z]| {
            let block = (3..37).contains(&x) && (3..21).contains(&y) && (3..21).contains(&z);
            let slit = x == 10 && (9..11).contains(&y);
            let long = x == 21 && (8..15).contains(&y);
            let groove = x == 32 && (9..11).contains(&y) && z > 16;
            u8::from(block && !slit && !long && !groove)
        },
    );
    let (v, _) = mesh(&ws, "open.stl", &[]);
    assert_eq!(v["through_holes"], 2);
    let (v, _) = mesh(&ws, "closed.stl", &["--close-slits"]);
    assert_eq!(
        (&v["through_holes"], &v["cavities"]),
        (&1.into(), &0.into())
    );
    assert_eq!(
        v["voxels"]["slits_filled"],
        2 * 16,
        "all but its two mouths; the rest stays"
    );
}

#[test]
fn mirrored_grids_and_transforms_keep_faces_outward_and_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let mut affine = grid([0.5; 3], [30.0, 5.0, -7.0]);
    affine[0][0] = -0.5;
    // Hollow, so there is an inner shell as well.
    let ws = workspace(dir.path(), [30; 3], affine, |p| {
        let far = p.iter().map(|&v| (i64::from(v) - 15).abs()).max().unwrap();
        u8::from((5..=10).contains(&far))
    });
    let (v, _) = mesh(&ws, "m.stl", &["--max-error-mm", "0"]);
    assert_eq!((&v["pieces"], &v["cavities"]), (&1.into(), &1.into()));
    assert_eq!(v["faces"], v["reduction"]["faces_before"]);
    let center = |v: &Value| -> [f64; 3] {
        std::array::from_fn(|a| {
            let at = |i: usize| v["bounds_mm"][i][a].as_f64().unwrap();
            ((at(0) + at(1)) / 2.0 * 100.0).round() / 100.0
        })
    };
    assert_eq!(center(&v), [22.5, 12.5, 0.5]);

    // Turn a quarter about z, double the size, and move up by 10.
    let file = dir.path().join("t.json");
    std::fs::write(&file, "[[0,-2,0,0],[2,0,0,0],[0,0,2,10],[0,0,0,1]]").unwrap();
    let (t, _) = mesh(&ws, "t.stl", &["--transform", file.to_str().unwrap()]);
    assert_eq!(center(&t), [-25.0, 45.0, 11.0]);
    let ratio = t["volume_mm3"].as_f64().unwrap() / v["volume_mm3"].as_f64().unwrap();
    assert!((ratio - 8.0).abs() < 0.05, "{ratio}");
    assert!(t["reduction"]["error_mm"].as_f64().unwrap() <= 0.05);
}

#[test]
fn result_does_not_depend_on_the_number_of_threads() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [40; 3], grid([0.5; 3], [0.0; 3]), |p| {
        let p = DVec3::from_array(p.map(|v| (f64::from(v) - 20.0) * 0.5));
        u8::from(shape("bumps", p) < 0.0)
    });
    let run = |threads: &str| {
        let out = dir.path().join(format!("{threads}.stl"));
        let done = Command::new(env!("CARGO_BIN_EXE_maskctl"))
            .env("RAYON_NUM_THREADS", threads)
            .arg("-w")
            .arg(&ws)
            .arg("mesh")
            .arg(&out)
            .status();
        assert!(done.unwrap().success());
        std::fs::read(out).unwrap()
    };
    assert!(run("1") == run("4"));
}

#[test]
fn unclear_or_impossible_requests_write_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(
        dir.path(),
        [12; 3],
        grid([1.0; 3], [0.0; 3]),
        |[x, _, _]| u8::from(x < 4) + 2 * u8::from(x > 8),
    );
    let out = dir.path().join("m.stl");
    let out = out.to_str().unwrap();
    let singular = dir.path().join("s.json");
    std::fs::write(&singular, "[[1,0,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]]").unwrap();
    let singular = singular.to_str().unwrap();
    for (args, exit, code) in [
        (vec![out], 2, "usage"),
        (vec![out, "--labels", "9"], 1, "not_found"),
        (vec!["m.obj", "--labels", "1"], 2, "usage"),
        (vec![out, "--labels", "1", "--max-error-mm=-1"], 2, "usage"),
        (
            vec![out, "--labels", "1", "--transform", singular],
            2,
            "usage",
        ),
    ] {
        let (c, v) = run_json(&ws, &[&["mesh"], &args[..]].concat());
        assert_eq!(
            (c, v["error"]["code"].as_str()),
            (exit, Some(code)),
            "{args:?}: {v}"
        );
    }
    assert!(!Path::new(out).exists());
    // A label that reaches the edge of the volume still gives a closed surface.
    let (v, _) = mesh(&ws, "edge.stl", &["--labels", "1"]);
    assert_eq!(v["pieces"], 1);
}
