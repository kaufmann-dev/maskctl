//! End-to-end tests for reference images, path tests, checks, voxel lists, necks, and cameras.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::run_json;
use maskctl::codecs::npy::write_npy_u8;
use maskctl::codecs::{ExportDtype, VoxelBuffer, save_volume};
use maskctl::geometry::VolumeGeometry;
use serde_json::{Value, json};

/// Create a workspace of `dims` at 0.5 mm; labels are 1 `shell` and 2 `core`.
fn workspace(dir: &Path, dims: [u32; 3], label: impl Fn(u32, u32, u32) -> u8) -> PathBuf {
    workspace_at(dir, dims, [0.5; 3], label)
}

fn workspace_at(
    dir: &Path,
    dims: [u32; 3],
    spacing: [f64; 3],
    label: impl Fn(u32, u32, u32) -> u8,
) -> PathBuf {
    let geom = VolumeGeometry::from_origin_spacing(dims, [0.0; 3], spacing).unwrap();
    let mut data = Vec::new();
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                data.push(label(x, y, z));
            }
        }
    }
    let names = BTreeMap::from([(1, "shell".to_string()), (2, "core".to_string())]);
    let input = dir.join("in.nii.gz");
    let buf = VoxelBuffer::U8(data);
    save_volume(&input, &geom, &buf, &names, ExportDtype::Auto, false).unwrap();
    let ws = dir.join(".maskwork");
    ok(&ws, &["init", input.to_str().unwrap()]);
    ws
}

fn ok(ws: &Path, args: &[&str]) -> Value {
    let (code, v) = run_json(ws, args);
    assert_eq!(code, 0, "{args:?}: {v}");
    v
}

fn fails(ws: &Path, args: &[&str], exit: i32, code: &str) -> Value {
    let (c, v) = run_json(ws, args);
    assert_eq!((c, v["error"]["code"].as_str()), (exit, Some(code)), "{v}");
    v
}

#[test]
fn off_grid_image_is_resampled_and_uncovered_voxels_stay_no_data() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [20, 20, 20], |x, _, _| u8::from(x < 6));

    // 1 mm float image over world x = -0.5..4.5 mm, i.e. voxels x = 0..=9 of the 0.5 mm grid.
    // Values rise linearly from -20 by 10 per mm, so interpolation must be exact.
    let img = dir.path().join("scan.nrrd");
    let mut bytes = b"NRRD0004\ntype: float\ndimension: 3\nsizes: 5 10 10\nendian: little\n\
        encoding: raw\nspace: right-anterior-superior\n\
        space directions: (1,0,0) (0,1,0) (0,0,1)\nspace origin: (0,0,0)\n\n"
        .to_vec();
    for _ in 0..100 {
        for x in 0..5 {
            bytes.extend((x as f32 * 10.0 - 20.0).to_le_bytes());
        }
    }
    std::fs::write(&img, bytes).unwrap();

    let v = ok(&ws, &["image", "add", "scan", img.to_str().unwrap()]);
    assert_eq!(
        (v["min"].as_f64(), v["max"].as_f64()),
        (Some(-20.0), Some(20.0))
    );
    assert_eq!(v["covered_box"]["max"], json!([9, 19, 19]));

    let sel = |extra: &[&str]| {
        let base = ["select", "s", "--image", "scan", "--intensity"];
        ok(&ws, &[&base[..], extra].concat())["count"].as_u64()
    };
    assert_eq!(sel(&["-20", "-5"]), Some(4 * 400), "x = 0..=3");
    assert_eq!(sel(&["-1000", "1000"]), Some(10 * 400), "covered only");
    assert_eq!(
        sel(&["0", "1000", "--label", "shell"]),
        Some(2 * 400),
        "x = 4, 5"
    );

    // Slice: covered voxels are grey, uncovered ones use the no-data color.
    let png = dir.path().join("s.png");
    let s = ok(
        &ws,
        &[
            "slice",
            "--axis",
            "z",
            "--at",
            "5",
            "--box",
            "0",
            "0",
            "0",
            "19",
            "19",
            "19",
            "--image",
            "scan",
            "--window",
            "-20",
            "20",
            "--compare",
            "0",
            "-o",
            png.to_str().unwrap(),
        ],
    );
    let side: Value =
        serde_json::from_str(&std::fs::read_to_string(s["meta"].as_str().unwrap()).unwrap())
            .unwrap();
    assert_eq!(
        side["tiles"].as_array().unwrap().len(),
        2,
        "one panel per revision"
    );
    let vp: Vec<usize> = serde_json::from_value(side["tiles"][0]["data_viewport"].clone()).unwrap();
    let mut rd = png::Decoder::new(std::fs::File::open(&png).unwrap())
        .read_info()
        .unwrap();
    let mut buf = vec![0; rd.output_buffer_size()];
    let info = rd.next_frame(&mut buf).unwrap();
    let px = |fx: f64| {
        let x = vp[0] + (vp[2] as f64 * fx) as usize;
        let y = vp[1] + vp[3] / 2 + 3;
        let i = (y * info.width as usize + x) * info.color_type.samples();
        [buf[i], buf[i + 1], buf[i + 2]]
    };
    let grey = px(8.5 / 20.0);
    assert!(
        grey[0] == grey[1] && grey[1] == grey[2] && grey[0] > 240,
        "{grey:?}"
    );
    assert_eq!(px(15.5 / 20.0), maskctl::render::slice::NO_DATA_COLOR);

    // exec sees the same samples and coverage.
    let py = "import os,struct\n\
        def rd(k):\n b=open(os.environ[k],'rb').read(); return b[10+struct.unpack('<H',b[8:10])[0]:]\n\
        i=struct.unpack('<20f',rd('MASKCTL_IMAGE_IN')); c=rd('MASKCTL_IMAGE_COVERED')\n\
        assert list(c)==[1]*10+[0]*10 and i[3]==-5 and i[12]!=i[12]\n\
        b=bytearray(open(os.environ['MASKCTL_ROI_IN'],'rb').read()); b[-2]=1\n\
        open(os.environ['MASKCTL_ROI_OUT'],'wb').write(b)";
    let e = ok(
        &ws,
        &[
            "exec", "--box", "0", "0", "0", "19", "0", "0", "--pad", "0", "-l", "shell", "--image",
            "scan", "--", "python3", "-c", py,
        ],
    );
    assert_eq!(e["changed_voxels"], 1);

    fails(
        &ws,
        &["select", "s", "--image", "nope", "--intensity", "0", "1"],
        1,
        "not_found",
    );
    ok(&ws, &["image", "rm", "scan"]);
    assert_eq!(ok(&ws, &["image", "list"])["images"], json!([]));
}

#[test]
fn image_padding_is_only_dropped_where_it_reaches_the_border() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [9, 9, 9], |x, _, _| u8::from(x == 0));
    // -1000 fills a one-voxel rim (padding) and one voxel in the middle (measured).
    let mut bytes = b"NRRD0004\ntype: short\ndimension: 3\nsizes: 9 9 9\nendian: little\n\
        encoding: raw\nspace: right-anterior-superior\n\
        space directions: (0.5,0,0) (0,0.5,0) (0,0,0.5)\nspace origin: (0,0,0)\n\n"
        .to_vec();
    for i in 0..729 {
        let p = [i % 9, i / 9 % 9, i / 81];
        let rim = p.iter().any(|&v| v == 0 || v == 8);
        bytes.extend((if rim || p == [4; 3] { -1000i16 } else { 50 }).to_le_bytes());
    }
    let img = dir.path().join("scan.nrrd");
    std::fs::write(&img, bytes).unwrap();
    let add = [
        "image",
        "add",
        "scan",
        img.to_str().unwrap(),
        "--no-data",
        "-1000",
    ];
    let v = ok(&ws, &add);
    assert_eq!(
        (&v["no_data_voxels"], &v["min"]),
        (&json!(729 - 343), &json!(-1000.0))
    );
    let count = |lo: &str, hi: &str| {
        ok(
            &ws,
            &["select", "s", "--image", "scan", "--intensity", lo, hi],
        )["count"]
            .as_u64()
    };
    assert_eq!(count("-2000", "2000"), Some(343));
    assert_eq!(count("-1000", "-1000"), Some(1));
    // The stored copy stays out of version control.
    let ignore = std::fs::read_to_string(ws.join("images/.gitignore")).unwrap();
    assert_eq!(ignore, "*\n");
}

/// 24×12×12 volume: a wall of `shell` at x = 10..=12 with an optional opening.
fn walled(dir: &Path, hole: impl Fn(u32, u32, u32) -> bool) -> PathBuf {
    workspace(dir, [24, 12, 12], |x, y, z| {
        u8::from((10..=12).contains(&x) && !hole(x, y, z))
    })
}

const LEFT_TO_RIGHT: [&str; 9] = ["path", "--from", "2", "6", "6", "--to", "20", "6", "6"];

#[test]
fn path_finds_leaks_and_measures_the_widest_way() {
    // Sealed.
    let dir = tempfile::tempdir().unwrap();
    let ws = walled(dir.path(), |_, _, _| false);
    let v = ok(&ws, &LEFT_TO_RIGHT);
    assert_eq!(
        (&v["connected"], &v["selection"]),
        (&json!(false), &json!(null))
    );
    assert_eq!(v["reachable_voxels"], 10 * 144);
    assert_eq!(v["leaves_box"], false, "volume edges are not box edges");
    // Through the wall's own label it is connected.
    let v = ok(
        &ws,
        &[&LEFT_TO_RIGHT[..], &["--through", "bg,shell"]].concat(),
    );
    assert_eq!(
        (&v["connected"], &v["radius_mm"]),
        (&json!(true), &json!(null))
    );
    // Endpoint inside the wall: refused, with a usable suggestion.
    let e = fails(
        &ws,
        &["path", "--from", "11", "6", "6", "--to", "2", "2", "2"],
        2,
        "usage",
    );
    assert!(
        e["error"]["message"]
            .as_str()
            .unwrap()
            .contains("nearest usable voxel")
    );

    // A 1-voxel leak and a 5×5 opening: the wide one must win, and blocking it leaves the leak.
    let dir = tempfile::tempdir().unwrap();
    let ws = walled(dir.path(), |_, y, z| {
        (y == 1 && z == 1) || ((5..=9).contains(&y) && (5..=9).contains(&z))
    });
    let v = ok(&ws, &LEFT_TO_RIGHT);
    assert_eq!(
        (&v["radius_vox"], &v["radius_mm"]),
        (&json!(3.0), &json!(1.5))
    );
    assert_eq!(v["narrowest_voxel"][1], 7);
    let q = ok(&ws, &["query", "path.route"]);
    assert_eq!(q["count"], v["route_voxels"]);
    ok(
        &ws,
        &["select", "plug", "--box", "11", "4", "4", "11", "10", "10"],
    );
    let v = ok(&ws, &[&LEFT_TO_RIGHT[..], &["--block", "plug"]].concat());
    assert_eq!(v["radius_vox"], 1.0);
    assert_eq!(v["narrowest_voxel"][1], 1);

    // Openings that only meet at a corner leak with 26 neighbors, not with 6.
    let dir = tempfile::tempdir().unwrap();
    let ws = walled(dir.path(), |x, y, z| {
        z == 6 && y == if x == 10 { 5 } else { 6 }
    });
    assert_eq!(ok(&ws, &LEFT_TO_RIGHT)["connected"], false);
    let v = ok(
        &ws,
        &[&LEFT_TO_RIGHT[..], &["--connectivity", "26"]].concat(),
    );
    assert_eq!(v["connected"], true);
    // Sealed only inside the search box: a way around it may exist.
    let boxed = ["--box", "0", "7", "2", "23", "10", "9"];
    let v = ok(
        &ws,
        &[
            &["path", "--from", "2", "8", "6", "--to", "20", "8", "6"],
            &boxed[..],
        ]
        .concat(),
    );
    assert_eq!(
        (&v["connected"], &v["leaves_box"]),
        (&json!(false), &json!(true))
    );
}

#[test]
fn via_checks_the_named_opening_not_the_wide_one_beside_it() {
    // A 5x5 opening and a 3x3 opening through the same wall.
    let dir = tempfile::tempdir().unwrap();
    let ws = walled(dir.path(), |_, y, z| {
        ((1..=5).contains(&y) && (3..=7).contains(&z))
            || ((8..=10).contains(&y) && (4..=6).contains(&z))
    });
    let v = ok(&ws, &LEFT_TO_RIGHT);
    assert_eq!(
        (&v["radius_vox"], &v["only_way"]),
        (&json!(3.0), &json!(false))
    );
    assert!(v.get("leaves_box").is_none());
    let via = [&LEFT_TO_RIGHT[..], &["--via", "11", "9", "5"]].concat();
    let v = ok(&ws, &via);
    assert_eq!(v["radius_vox"], 2.0);
    assert_eq!(v["narrowest_voxel"][1], 9);
    // Both openings in turn; there and back again needs a third crossing to end on the far side.
    let v = ok(&ws, &[&via[..], &["--via", "11", "3", "5"]].concat());
    assert_eq!(v["connected"], true);
    // Not inside an opening, and an incomplete voxel.
    fails(
        &ws,
        &[&LEFT_TO_RIGHT[..], &["--via", "3", "6", "6"]].concat(),
        2,
        "usage",
    );
    fails(
        &ws,
        &[&LEFT_TO_RIGHT[..], &["--via", "3", "6"]].concat(),
        2,
        "usage",
    );
    // `--within` keeps the search to one opening.
    ok(
        &ws,
        &["select", "lane", "--box", "0", "7", "0", "23", "11", "11"],
    );
    let lane = [
        "path", "--from", "2", "9", "5", "--to", "20", "9", "5", "--within", "lane",
    ];
    let v = ok(&ws, &lane);
    assert_eq!(
        (&v["radius_vox"], &v["only_way"]),
        (&json!(2.0), &json!(true))
    );

    let ends = &LEFT_TO_RIGHT[1..];
    let v = ok(
        &ws,
        &[&["check", "add", "loose", "connected"], ends].concat(),
    );
    assert_eq!(v["warnings"].as_array().unwrap().len(), 2, "{v}");
    let v = ok(
        &ws,
        &[
            &["check", "add", "small", "connected"],
            ends,
            &["--via", "11", "9", "5", "--min-radius-mm", "1.0"],
        ]
        .concat(),
    );
    assert_eq!((&v["passed"], &v["warnings"]), (&json!(true), &json!([])));

    // Pinch the small opening, away from the named voxel: only the strict check notices.
    let batch = dir.path().join("batch.json");
    for (z, fail) in [
        ("[12,8,4],\"max\":[12,10,4]", 3),
        ("[12,8,4],\"max\":[12,10,6]", 3),
    ] {
        std::fs::write(
            &batch,
            format!(r#"[{{"op":"box","action":"paint","label":1,"min":{z}}}]"#),
        )
        .unwrap();
        ok(&ws, &["sculpt", "--file", batch.to_str().unwrap()]);
        let e = fails(&ws, &["check", "run"], fail, "checks_failed");
        assert_eq!(e["error"]["failed"], json!(["small"]));
    }
}

#[test]
fn path_measures_the_same_opening_in_labels_and_image() {
    // The label opening is 3x3; in the image it is 5x5. The image ends at x = 22.
    let dir = tempfile::tempdir().unwrap();
    let ws = walled(dir.path(), |_, y, z| {
        (5..=7).contains(&y) && (5..=7).contains(&z)
    });
    let mut bytes = b"NRRD0004\ntype: short\ndimension: 3\nsizes: 23 12 12\nendian: little\n\
        encoding: raw\nspace: right-anterior-superior\n\
        space directions: (0.5,0,0) (0,0.5,0) (0,0,0.5)\nspace origin: (0,0,0)\n\n"
        .to_vec();
    for z in 0..12 {
        for y in 0..12 {
            for x in 0..23 {
                let wall =
                    (10..=12).contains(&x) && !((4..=8).contains(&y) && (4..=8).contains(&z));
                bytes.extend((if wall { 900i16 } else { -100 }).to_le_bytes());
            }
        }
    }
    let img = dir.path().join("scan.nrrd");
    std::fs::write(&img, bytes).unwrap();
    ok(&ws, &["image", "add", "scan", img.to_str().unwrap()]);
    let with = |range: [&str; 2]| {
        let image = ["--image", "scan", "--open-range", range[0], range[1]];
        ok(&ws, &[&LEFT_TO_RIGHT[..], &image].concat())
    };
    let v = with(["-200", "300"]);
    assert_eq!(
        (&v["radius_vox"], &v["image"]["radius_vox"]),
        (&json!(2.0), &json!(3.0))
    );
    assert_eq!(v["image"]["no_data_voxels"], 144);
    // Nothing is open in this range: the labelmap's result must survive.
    let v = with(["2000", "3000"]);
    assert_eq!(v["radius_vox"], 2.0);
    assert!(v["image"]["error"].is_string());
    fails(
        &ws,
        &[
            &LEFT_TO_RIGHT[..],
            &["--image", "none", "--open-range", "0", "1"],
        ]
        .concat(),
        1,
        "not_found",
    );
}

#[test]
fn saved_checks_pass_then_catch_each_kind_of_damage() {
    // `core` cube inside a `shell` cube; a wall splits the space beside it.
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [30, 12, 12], |x, y, z| {
        let within = |lo: u32, hi: u32| [x, y, z].iter().all(|v| (lo..=hi).contains(v));
        if within(4, 6) {
            2
        } else {
            u8::from(within(2, 8) || x == 20)
        }
    });
    let add = |args: &[&str]| ok(&ws, &[&["check", "add"], args].concat());
    let wall = ["--from", "15", "6", "6", "--to", "25", "6", "6"];
    add(&[&["wall", "separated"], &wall[..]].concat());
    add(&[
        "kept",
        "label-unchanged",
        "--labels",
        "core",
        "--since",
        "0",
    ]);
    add(&[
        "pieces",
        "max-components",
        "--labels",
        "shell",
        "--max",
        "2",
    ]);
    add(&["covered", "no-contact", "--a", "core", "--b", "0"]);
    let v = add(&[
        "way",
        "connected",
        "--from",
        "0",
        "0",
        "0",
        "--to",
        "15",
        "6",
        "6",
        "--min-radius-mm",
        "0.5",
    ]);
    assert_eq!(v["passed"], true);
    fails(
        &ws,
        &[
            "check",
            "add",
            "x",
            "separated",
            "--from",
            "20",
            "1",
            "1",
            "--to",
            "0",
            "0",
            "0",
        ],
        2,
        "usage",
    );
    fails(
        &ws,
        &["check", "add", "x", "no-contact", "--a", "1", "--b", "1,2"],
        2,
        "usage",
    );
    assert_eq!(
        ok(&ws, &["check", "run"])["results"]
            .as_array()
            .unwrap()
            .len(),
        5
    );

    // Drill through the wall and into the core, close the way, and drop an island.
    let batch = dir.path().join("batch.json");
    std::fs::write(
        &batch,
        r#"[{"op":"box","action":"erase","label":1,"min":[20,6,6],"max":[20,6,6]},
            {"op":"box","action":"erase","label":1,"min":[7,5,5],"max":[8,5,5]},
            {"op":"box","action":"erase","label":2,"min":[6,5,5],"max":[6,5,5]},
            {"op":"box","action":"paint","label":1,"min":[12,0,0],"max":[12,11,11]}]"#,
    )
    .unwrap();
    ok(&ws, &["sculpt", "--file", batch.to_str().unwrap()]);
    let e = fails(&ws, &["check", "run"], 3, "checks_failed");
    let failed = &e["error"]["failed"];
    assert_eq!(*failed, json!(["covered", "kept", "pieces", "wall", "way"]));
    ok(&ws, &["check", "run", "--rev", "0"]);
    ok(&ws, &["check", "rm", "way"]);
    fails(&ws, &["check", "run", "way"], 1, "not_found");
}

fn write_coords(path: &Path, coords: &[[i32; 3]]) {
    let mut hdr = format!(
        "{{'descr': '<i4', 'fortran_order': False, 'shape': ({}, 3), }}",
        coords.len()
    );
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(' ');
    }
    hdr.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((hdr.len() as u16).to_le_bytes());
    out.extend(hdr.as_bytes());
    out.extend(coords.iter().flatten().flat_map(|v| v.to_le_bytes()));
    std::fs::write(path, out).unwrap();
}

#[test]
fn voxel_lists_write_everything_or_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [16, 16, 16], |x, _, _| match x {
        0..=3 => 1,
        10..=12 => 2,
        _ => 0,
    });
    let (p, e) = (dir.path().join("p.npy"), dir.path().join("e.npy"));
    let args = |label: &'static str| {
        let (p, e) = (
            p.to_str().unwrap().to_string(),
            e.to_str().unwrap().to_string(),
        );
        [
            "sculpt",
            "--paint-voxels",
            &p,
            "--erase-voxels",
            &e,
            "-l",
            label,
        ]
        .map(String::from)
    };
    let run = |args: &[String]| run_json(&ws, &args.iter().map(String::as_str).collect::<Vec<_>>());

    // One voxel per refusal reason, plus valid ones: nothing may be written.
    write_coords(
        &p,
        &[[4, 0, 0], [10, 0, 0], [-1, 0, 0], [16, 0, 0], [5, 5, 5]],
    );
    write_coords(&e, &[[0, 0, 0], [5, 5, 5]]);
    let (code, v) = run(&args("shell"));
    assert_eq!(
        (code, &v["error"]["code"]),
        (3, &json!("voxels_refused")),
        "{v}"
    );
    let r = &v["error"]["refused"];
    assert_eq!(r["outside_volume"]["count"], 2);
    assert_eq!(
        r["holds_other_label"],
        json!({ "count": 1, "example": [10, 0, 0] })
    );
    assert_eq!(r["in_both_lists"]["count"], 1);
    let mut boxed = args("shell").to_vec();
    boxed.extend(["--box", "0", "0", "0", "3", "3", "3"].map(String::from));
    assert_eq!(run(&boxed).1["error"]["refused"]["outside_box"]["count"], 4);
    assert_eq!(ok(&ws, &["status"])["head"], 0);

    // Valid lists: one revision; duplicates and already-correct voxels are not counted twice.
    write_coords(&p, &[[4, 0, 0], [4, 0, 0], [1, 1, 1]]);
    write_coords(&e, &[[0, 0, 0]]);
    let (code, v) = run(&args("shell"));
    assert_eq!(code, 0, "{v}");
    assert_eq!(
        (&v["revision"], &v["added"], &v["removed"]),
        (&json!(1), &json!(1), &json!(1))
    );
    assert_eq!(v["metrics"]["already_as_wanted"], 1);

    // The edit lock still applies.
    let lock = ["lock", "--protect-label", "shell"];
    let (code, _) = run_json(&ws, &lock);
    assert_eq!(
        code, 2,
        "protection without a limit must not be silently ignored"
    );
    ok(&ws, &[&lock[..], &["--max-deviation-mm", "5"]].concat());
    write_coords(&p, &[[5, 0, 0]]);
    let (code, _) = run(&args("shell"));
    assert_eq!(code, 3);
}

#[test]
fn messages_reach_the_log_directly_and_through_previews() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [16, 16, 16], |x, _, _| u8::from(x < 8));
    let dot = |x: &'static str| {
        [
            "sculpt", "-l", "shell", "--action", "paint", "--sphere", x, "8", "8", "1",
        ]
    };
    ok(&ws, &[&dot("12")[..], &["-m", "add a dot"]].concat());
    ok(&ws, &dot("14"));
    let p = ok(
        &ws,
        &[&dot("10")[..], &["--preview", "-m", "from preview"]].concat(),
    );
    let id = p["preview_id"].as_str().unwrap();
    ok(&ws, &["commit-preview", id]);
    let p = ok(
        &ws,
        &["labels", "delete", "shell", "--preview", "-m", "old"],
    );
    ok(
        &ws,
        &[
            "commit-preview",
            p["preview_id"].as_str().unwrap(),
            "-m",
            "new",
        ],
    );
    let log = ok(&ws, &["log"]);
    let msgs: Vec<_> = log["revisions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["message"].clone())
        .collect();
    assert_eq!(
        json!(msgs),
        json!([null, "add a dot", null, "from preview", "new"])
    );
}

#[test]
fn npy_export_is_indexed_xyz_from_the_box_origin() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [6, 5, 4], |x, y, z| {
        u8::from((x, y, z) == (4, 1, 3))
    });
    let out = dir.path().join("a.npy");
    let o = out.to_str().unwrap();
    let v = ok(&ws, &["export", o, "--box", "3", "1", "2", "5", "4", "3"]);
    assert_eq!(v["shape"], json!([3, 4, 2]));
    assert_eq!(v["origin_voxel"], json!([3, 1, 2]));
    let raw = std::fs::read(&out).unwrap();
    // C order: element [1, 0, 1] is at 1*4*2 + 0*2 + 1.
    let data = &raw[raw.len() - 24..];
    assert_eq!(data.iter().position(|&b| b == 1), Some(9));
    assert_eq!(data.iter().filter(|&&b| b == 1).count(), 1);
    assert_eq!(ok(&ws, &["export", o])["shape"], json!([6, 5, 4]));
    let nii = dir.path().join("a.nii.gz");
    fails(
        &ws,
        &[
            "export",
            nii.to_str().unwrap(),
            "--box",
            "0",
            "0",
            "0",
            "1",
            "1",
            "1",
        ],
        2,
        "usage",
    );
}

#[test]
fn necks_finds_pieces_on_thin_attachments_only() {
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [60, 40, 40], |x, y, z| {
        let within = |lo: [u32; 3], hi: [u32; 3]| {
            (lo[0]..=hi[0]).contains(&x)
                && (lo[1]..=hi[1]).contains(&y)
                && (lo[2]..=hi[2]).contains(&z)
        };
        u8::from(
            within([20, 5, 5], [39, 34, 34]) // main body
                || within([10, 8, 8], [15, 13, 13]) // cube on a 1×1 strand
                || within([16, 10, 10], [19, 10, 10])
                || within([44, 8, 8], [49, 13, 13]) // cube on a 3×3 bar
                || within([40, 10, 10], [43, 12, 12])
                || within([44, 20, 20], [57, 33, 20]) // one-voxel plate on a 1×2 strand
                || within([40, 26, 20], [43, 27, 20])
                || within([6, 20, 30], [19, 33, 30]), // plate attached along its whole edge
        )
    });
    // Voxel faces are 0.25 mm². Up to 4 faces: the strand cube and the strand plate.
    let scan = |area: &str, extra: &[&str]| {
        ok(
            &ws,
            &[&["scan", "necks", "--max-area-mm2", area][..], extra].concat(),
        )
    };
    let v = scan("1.0", &[]);
    assert_eq!(v["total_found"], 2, "{v}");
    let (a, b) = (&v["items"][0], &v["items"][1]);
    assert_eq!(a["metrics"]["neck_area_mm2"], 0.25);
    assert!(
        (216..=220).contains(&a["count"].as_u64().unwrap()),
        "cube, maybe some strand: {a}"
    );
    assert_eq!(a["metrics"]["neck_center"][1], 10.0);
    assert_eq!(b["metrics"]["neck_area_mm2"], 0.5);
    assert!((196..=204).contains(&b["count"].as_u64().unwrap()), "{b}");
    // Up to 9 faces the bar counts too; the 14-face plate edge never does.
    assert_eq!(scan("2.25", &[])["total_found"], 3);
    assert_eq!(scan("1.0", &["--min-voxels", "210"])["total_found"], 1);
    // A box that slices the main body must not make the cut-off part look like a loose piece.
    let v = scan("1.0", &["--box", "8", "6", "6", "30", "16", "16"]);
    assert_eq!(v["total_found"], 1, "{v}");
    assert_eq!(v["items"][0]["metrics"]["neck_area_mm2"], 0.25);
}

#[test]
fn openings_lists_passages_but_not_dents_or_wide_holes() {
    // A 3-voxel plate with a 1-voxel hole, a corner-only leak, a 3x3 hole, a dent, and a 9x9 hole.
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [15, 44, 24], |x, y, z| {
        let hole = (y, z) == (4, 4)
            || (z == 12 && y == if x == 6 { 4 } else { 5 })
            || ((12..=14).contains(&y) && (4..=6).contains(&z))
            || (x < 8 && (12..=14).contains(&y) && (14..=16).contains(&z))
            || ((24..=32).contains(&y) && (6..=14).contains(&z));
        u8::from((6..=8).contains(&x) && (1..=42).contains(&y) && (1..=22).contains(&z) && !hole)
    });
    let v = ok(&ws, &["scan", "openings", "--max-radius-mm", "1.0"]);
    let found: Vec<_> = v["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            let at = &i["bbox"]["min"];
            (
                at[1].as_u64().unwrap(),
                at[2].as_u64().unwrap(),
                i["metrics"]["radius_vox"].as_f64().unwrap(),
                i["metrics"]["corner_only"] == true,
            )
        })
        .collect();
    assert_eq!(v["total_found"], 3, "{found:?}");
    assert!(found[..2].contains(&(4, 4, 1.0, false)), "{found:?}");
    assert!(found[..2].iter().any(|f| f.1 == 12 && f.3), "{found:?}");
    assert_eq!(found[2], (12, 4, 2.0, false));

    // Its selection is exactly what closes it, also for corner steps.
    let around = ["path", "--from", "7", "4", "4", "--to", "2", "4", "4"];
    assert_eq!(ok(&ws, &around)["connected"], true);
    let n = found.iter().position(|f| f.1 == 12).unwrap() + 1;
    let block = format!("scan.openings.{n}");
    let leak = [
        "path",
        "--from",
        "2",
        "4",
        "12",
        "--to",
        "12",
        "5",
        "12",
        "--connectivity",
        "26",
        "--box",
        "0",
        "1",
        "9",
        "14",
        "9",
        "15",
    ];
    assert_eq!(ok(&ws, &leak)["connected"], true);
    assert_eq!(
        ok(&ws, &[&leak[..], &["--block", &block]].concat())["connected"],
        false
    );
    fails(
        &ws,
        &["scan", "openings", "--max-radius-mm", "0.1"],
        2,
        "usage",
    );
}

#[test]
fn keep_topology_smooths_a_perforated_plate_without_changing_its_holes() {
    // A rough 2-voxel plate with a 1-voxel hole, a 2x2 hole, and a corner-only leak.
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [20, 40, 40], |x, y, z| {
        let hole = (y, z) == (8, 8)
            || ((20..=21).contains(&y) && (20..=21).contains(&z))
            || (z == 30 && y == if x == 9 { 10 } else { 11 });
        let bump = x == 11 && (y * 7 + z * 3) % 5 == 0;
        u8::from(
            ((9..=10).contains(&x) || bump)
                && (3..=36).contains(&y)
                && (3..=36).contains(&z)
                && !hole,
        )
    });
    let openings = |rev: &str| {
        let v = ok(
            &ws,
            &["scan", "openings", "--max-radius-mm", "1.5", "--rev", rev],
        );
        v["total_found"].as_u64().unwrap()
    };
    assert_eq!(openings("0"), 3);
    let smooth = [
        "smooth",
        "--label",
        "shell",
        "--method",
        "gaussian",
        "--sigma-mm",
        "0.8",
        "--min-thickness-mm",
        "0",
    ];
    // Without the option the same edit does change the holes, so the test means something.
    let free = ok(&ws, &smooth);
    assert_eq!(free["held_back"], json!(null));
    assert_ne!(openings("1"), 3);
    ok(&ws, &["undo"]);

    // An exact list is refused as a whole: the first voxel would plug the small hole.
    let list = dir.path().join("list.npy");
    write_coords(&list, &[[9, 8, 8], [10, 8, 8], [8, 15, 15]]);
    let sculpt = [
        "sculpt",
        "--label",
        "shell",
        "--paint-voxels",
        list.to_str().unwrap(),
        "--keep-topology",
    ];
    fails(&ws, &sculpt, 3, "topology_changed");
    write_coords(&list, &[[8, 15, 15], [7, 15, 15]]);
    let v = ok(&ws, &sculpt);
    assert_eq!(
        (&v["changed_voxels"], &v["held_back"]),
        (&json!(2), &json!(0))
    );
    ok(&ws, &["undo"]);

    let sweep = ok(
        &ws,
        &[
            &smooth[..],
            &["--keep-topology", "--sweep", "sigma_mm=0.8,1.2"],
        ]
        .concat(),
    );
    let tried = sweep["candidates"].as_array().unwrap();
    assert!(
        tried.iter().all(|c| c["held_back"].as_u64().unwrap() > 0),
        "{sweep}"
    );
    let id = tried[0]["preview_id"].as_str().unwrap();
    let rev = ok(&ws, &["commit-preview", id])["revision"].to_string();
    assert_eq!(openings(&rev), 3);
    let pieces = ok(&ws, &["scan", "islands"]);
    assert_eq!(pieces["total_found"], 1);
}

#[test]
fn smooth_close_up_keeps_one_voxel_walls_and_holes() {
    // A flat and a slanted one-voxel wall, both with a one-voxel hole; `core` lies behind them.
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [40, 50, 40], |x, y, z| {
        if y == 45 {
            return 2;
        }
        let flat = y == 20 && x < 20 && (x, z) != (10, 20);
        let slanted =
            x >= 20 && (y == x - 10 || y == x - 9) && (x, z) != (30, 20) && (x, z) != (31, 20);
        u8::from(flat || slanted)
    });
    // Pixels are given as fractions of the view.
    let see = |x: &str, extra: &[&str], at: &[[f64; 2]]| -> Vec<Value> {
        let base = [
            "render", "--camera", x, "4", "20", "--fov", "60", "--size", "200",
        ];
        let v = ok(&ws, &[&base[..], extra].concat());
        let meta = v["meta"].as_str().unwrap();
        let side: Value = serde_json::from_str(&std::fs::read_to_string(meta).unwrap()).unwrap();
        let vp: Vec<f64> = serde_json::from_value(side["tiles"][0]["viewport"].clone()).unwrap();
        let px: Vec<String> = at
            .iter()
            .flat_map(|p| [vp[0] + p[0] * vp[2], vp[1] + p[1] * vp[3]])
            .map(|n| n.to_string())
            .collect();
        let args: Vec<&str> = ["pick", meta]
            .into_iter()
            .chain(px.iter().map(String::as_str))
            .collect();
        serde_json::from_value(ok(&ws, &args)["picks"].clone()).unwrap()
    };
    for x in ["10", "30"] {
        let grid: Vec<[f64; 2]> = (10..=90)
            .flat_map(|v| [0.35, 0.42, 0.58, 0.65].map(|u| [u, f64::from(v) / 100.0]))
            .collect();
        for p in see(x, &[], &grid) {
            assert_eq!(p["label"], 1, "wall at {x}: {p}");
        }
        for mode in ["smooth", "voxel"] {
            let hole = see(x, &["--mode", mode, "--view", "view"], &[[0.5, 0.5]]);
            assert_eq!(hole[0]["label"], 2, "{mode} at {x}: {hole:?}");
        }
    }
    fails(
        &ws,
        &["render", "--camera", "10", "4", "20", "--view", "orbit"],
        2,
        "usage",
    );
}

#[test]
fn free_camera_looks_where_told_and_pick_agrees() {
    // A closed room with a `core` patch in the middle of three walls.
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace(dir.path(), [31, 31, 31], |x, y, z| {
        let edge = [x, y, z].iter().any(|&v| v == 0 || v == 30);
        let mid = |a: u32, b: u32| (13..=17).contains(&a) && (13..=17).contains(&b);
        let patch = (x == 30 && mid(y, z)) || (y == 30 && mid(x, z)) || (z == 30 && mid(x, y));
        u8::from(edge) * (1 + u8::from(patch))
    });
    let shot = |yaw: &str, pitch: &str| -> Value {
        let cam = [
            "render", "--camera", "15", "15", "15", "--yaw", yaw, "--pitch", pitch,
        ];
        let r = ok(&ws, &[&cam[..], &["--fov", "90", "--size", "200"]].concat());
        let meta = r["meta"].as_str().unwrap();
        let side: Value = serde_json::from_str(&std::fs::read_to_string(meta).unwrap()).unwrap();
        let vp: Vec<f64> = serde_json::from_value(side["tiles"][0]["viewport"].clone()).unwrap();
        let px = |fx: f64, fy: f64| {
            [
                (vp[0] + fx * vp[2]).to_string(),
                (vp[1] + fy * vp[3]).to_string(),
            ]
        };
        // Center, then right of center, then above center.
        let pts = [px(0.5, 0.5), px(0.9, 0.5), px(0.5, 0.1)].concat();
        let args: Vec<&str> = ["pick", meta]
            .into_iter()
            .chain(pts.iter().map(String::as_str))
            .collect();
        ok(&ws, &args)["picks"].clone()
    };
    for (yaw, pitch, center) in [
        ("0", "0", [15, 30, 15]),
        ("90", "0", [30, 15, 15]),
        ("0", "90", [15, 15, 30]),
    ] {
        let p = shot(yaw, pitch);
        assert_eq!(p[0]["voxel"], json!(center), "yaw {yaw} pitch {pitch}: {p}");
        assert_eq!(p[0]["label"], 2);
        assert_eq!(p[1]["label"], 1);
    }
    // Facing anterior, image right is +X and image up is +Z.
    let p = shot("0", "0");
    assert!(
        p[1]["voxel"][0].as_u64() > Some(24) && p[1]["voxel"][2] == 15,
        "{p}"
    );
    assert!(
        p[2]["voxel"][2].as_u64() > Some(24) && p[2]["voxel"][0] == 15,
        "{p}"
    );
    assert_eq!(shot("-90", "0")[0]["voxel"], json!([0, 15, 15]));

    fails(&ws, &["render", "--camera", "0", "15", "15"], 2, "usage");
}

/// Save a label array indexed `[x, y, z]` as `.npy`.
fn write_labels(path: &Path, shape: [usize; 3], label: impl Fn(usize, usize, usize) -> u8) {
    let [nx, ny, nz] = shape;
    let data: Vec<u8> = (0..nx * ny * nz)
        .map(|i| label(i / (ny * nz), i / nz % ny, i % nz))
        .collect();
    write_npy_u8(path, shape, &data).unwrap();
}

#[test]
fn import_writes_a_whole_file_as_one_revision_or_nothing() {
    let dir = tempfile::tempdir().unwrap();
    // A 1-thick floor, a core block standing on it, and uneven voxels.
    let start = |x: usize, y: usize, z: usize| match z {
        8 => 1,
        9..=12 if (10..14).contains(&x) && (20..25).contains(&y) => 2,
        _ => 0u8,
    };
    let ws = workspace_at(
        dir.path(),
        [40, 36, 34],
        [0.5, 0.75, 1.25],
        move |x, y, z| start(x as usize, y as usize, z as usize),
    );
    let file = dir.path().join("a.npy");
    let path = file.to_str().unwrap();

    // Both formats come back unchanged.
    for name in ["same.npy", "same.nii.gz"] {
        let out = dir.path().join(name);
        let out = out.to_str().unwrap();
        ok(&ws, &["export", out]);
        fails(&ws, &["import", out], 3, "no_change");
    }

    // One edit: a hole in the floor, a voxel turned from core to shell, two voxels added.
    let edited = move |x: usize, y: usize, z: usize| match (x, y, z) {
        (33, 5, 8) => 0,
        (10, 20, 9) => 1,
        (2 | 3, 30, 9) => 1,
        _ => start(x, y, z),
    };
    write_labels(&file, [40, 36, 34], edited);
    let v = fails(
        &ws,
        &["import", path, "--labels", "shell"],
        3,
        "other_labels_changed",
    );
    assert_eq!(v["error"]["changes"][0]["from"], "core", "{v}");
    let v = fails(
        &ws,
        &["import", path, "--keep-topology"],
        3,
        "topology_changed",
    );
    assert_eq!(v["error"]["example"], json!([33, 5, 8]));
    let v = ok(&ws, &["import", path, "--preview"]);
    assert_eq!(
        (&v["changed_voxels"], &v["preview"]),
        (&json!(4), &json!(true))
    );
    let v = ok(&ws, &["import", path, "-m", "by hand"]);
    assert_eq!(
        (&v["revision"], &v["added"], &v["removed"], &v["relabeled"]),
        (&json!(1), &json!(2), &json!(1), &json!(1))
    );
    let log = ok(&ws, &["log"]);
    assert_eq!(log["revisions"][1]["message"], "by hand", "{log}");
    let back = dir.path().join("back.npy");
    ok(&ws, &["export", back.to_str().unwrap()]);
    assert_eq!(std::fs::read(&back).unwrap(), std::fs::read(&file).unwrap());

    // A box replaces only that part, and the array must have its shape.
    let bx = ["--box", "4", "4", "20", "6", "7", "21"];
    write_labels(&file, [3, 4, 2], |x, _, _| u8::from(x == 2));
    let v = ok(&ws, &[&["import", path][..], &bx].concat());
    assert_eq!(
        (&v["added"], &v["changed_bbox"]["min"]),
        (&json!(8), &json!([6, 4, 20]))
    );
    fails(&ws, &["import", path], 3, "shape_mismatch");
    write_labels(&file, [3, 4, 2], |_, _, _| 9);
    let v = fails(
        &ws,
        &[&["import", path][..], &bx].concat(),
        3,
        "unknown_labels",
    );
    assert_eq!(v["error"]["unknown_labels"], json!([9]));

    // Same shape, other place in the world.
    let geom =
        VolumeGeometry::from_origin_spacing([40, 36, 34], [0.5, 0.0, 0.0], [0.5, 0.75, 1.25])
            .unwrap();
    let moved = dir.path().join("moved.nii.gz");
    let buf = VoxelBuffer::U8(vec![1; 40 * 36 * 34]);
    save_volume(
        &moved,
        &geom,
        &buf,
        &BTreeMap::new(),
        ExportDtype::Auto,
        false,
    )
    .unwrap();
    fails(
        &ws,
        &["import", moved.to_str().unwrap()],
        3,
        "affine_mismatch",
    );
    assert_eq!(
        ok(&ws, &["info"])["revision"],
        2,
        "refused files change nothing"
    );
}

#[test]
fn diff_spots_ranks_deep_changes_first_and_shows_them_inside_closed_objects() {
    // A closed box with uneven voxels. The edit adds a bar across the inside and a bump outside.
    let dims = [40usize, 36, 34];
    let start = move |x: usize, y: usize, z: usize| {
        let near = |v: usize, n: usize| !(3..n - 3).contains(&v);
        let out = |v: usize, n: usize| v == 0 || v == n - 1;
        let gone = out(x, dims[0]) || out(y, dims[1]) || out(z, dims[2]);
        u8::from(!gone && (near(x, dims[0]) || near(y, dims[1]) || near(z, dims[2])))
    };
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace_at(dir.path(), [40, 36, 34], [0.5, 0.75, 1.25], |x, y, z| {
        start(x as usize, y as usize, z as usize)
    });
    let file = dir.path().join("a.npy");
    write_labels(&file, dims, |x, y, z| match (x, y, z) {
        (3..=36, 18, 17) => 1,
        (20..=22, 35, 10) => 2,
        _ => start(x, y, z),
    });
    ok(&ws, &["import", file.to_str().unwrap()]);

    let v = ok(&ws, &["diff", "0", "1", "--spots"]);
    let spots = &v["spots"];
    assert_eq!(spots["total"], 2, "{spots}");
    let (bar, bump) = (&spots["items"][0], &spots["items"][1]);
    assert_eq!((&bar["voxels"], &bar["added"]), (&json!(34), &json!(34)));
    assert_eq!(bar["one_layer"], false);
    // The middle of the bar is out of measuring range; the bump lies on the surface, but its label
    // is new there.
    assert_eq!(bar["shift_mm"], 10.0, "{bar}");
    assert_eq!(bump["bbox"]["min"], json!([20, 35, 10]));
    assert_eq!(
        ok(&ws, &["selections"])["selections"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // The bar is visible after the edit and absent before, although a wall surrounds it.
    let meta = spots["images"][0]["meta"].as_str().unwrap();
    let side: Value = serde_json::from_str(&std::fs::read_to_string(meta).unwrap()).unwrap();
    let hit = |tile: &str| {
        let tiles = side["tiles"].as_array().unwrap();
        let t = tiles.iter().find(|t| t["name"] == tile).unwrap();
        let vp: Vec<f64> = serde_json::from_value(t["viewport"].clone()).unwrap();
        let (u, w) = (vp[0] + vp[2] / 2.0, vp[1] + vp[3] / 2.0);
        ok(&ws, &["pick", meta, &u.to_string(), &w.to_string()])["picks"][0].clone()
    };
    let after = hit("spot1_after");
    assert_eq!(
        (&after["voxel"][1], &after["voxel"][2]),
        (&json!(18), &json!(17)),
        "{after}"
    );
    let before = hit("spot1_before");
    assert_ne!(
        (&before["voxel"][1], &before["voxel"][2]),
        (&json!(18), &json!(17)),
        "{before}"
    );

    // What is left out is counted, and --label looks at one label only.
    let out = dir.path().join("s.png");
    let v = ok(
        &ws,
        &[
            "diff",
            "0",
            "1",
            "--spots",
            "1",
            "-o",
            out.to_str().unwrap(),
        ],
    );
    assert!(out.is_file());
    let deeper = &v["spots"]["not_shown"]["deeper"];
    assert_eq!(
        (&deeper["places"], &deeper["voxels"]),
        (&json!(1), &json!(3)),
        "{v}"
    );
    let v = ok(&ws, &["diff", "0", "1", "--spots", "-l", "core"]);
    assert_eq!(v["spots"]["items"][0]["voxels"], 3, "{v}");
    assert_eq!(
        ok(&ws, &["diff", "1", "1", "--spots"])["spots"]["images"],
        json!([])
    );
}

#[test]
fn openings_and_checks_compare_with_an_earlier_revision() {
    // A 10-thick wall across uneven voxels, with holes given as (y, z) ranges.
    let hole = |y: usize, z: usize, at: [usize; 2], n: usize| {
        (at[0]..at[0] + n).contains(&y) && (at[1]..at[1] + n).contains(&z)
    };
    let wall = |x: usize| (5..15).contains(&x);
    let dims = [20usize, 40, 30];
    let dir = tempfile::tempdir().unwrap();
    let ws = workspace_at(dir.path(), [20, 40, 30], [0.5, 0.6, 0.75], |x, y, z| {
        let (x, y, z) = (x as usize, y as usize, z as usize);
        let open = hole(y, z, [5, 5], 1) // gets a plug at its far end
            || hole(y, z, [12, 5], 3) // gets narrower
            || hole(y, z, [20, 5], 1) // moves by a voxel
            || hole(y, z, [28, 5], 1); // stays
        u8::from(wall(x) && !open)
    });
    let file = dir.path().join("a.npy");
    write_labels(&file, dims, |x, y, z| {
        let open = (hole(y, z, [5, 5], 1) && x < 13)
            || hole(y, z, [13, 6], 1)
            || hole(y, z, [21, 5], 1)
            || hole(y, z, [28, 5], 1)
            || hole(y, z, [28, 20], 2);
        u8::from(wall(x) && !open)
    });
    for (name, y) in [("plugged", "5"), ("tight", "13"), ("same", "28")] {
        let z = if name == "tight" { "6" } else { "5" };
        ok(&ws, &["select", name, "--box", "7", y, z, "7", y, z]);
        let way = ["--from", "0", "20", "15", "--to", "19", "20", "15"];
        let via = ["--via", name];
        ok(
            &ws,
            &[&["check", "add", name, "connected"], &way[..], &via].concat(),
        );
    }
    ok(&ws, &["import", file.to_str().unwrap()]);

    let v = ok(
        &ws,
        &[
            "scan",
            "openings",
            "--max-radius-mm",
            "1.5",
            "--against",
            "0",
        ],
    );
    let found: Vec<_> = v["items"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| (i["metrics"]["change"].as_str().unwrap(), &i["bbox"]["min"]))
        .collect();
    assert_eq!(
        v["summary"]["changes"],
        json!({ "closed": 1, "opened": 1 }),
        "{found:?}"
    );
    assert_eq!(
        (found[0].0, &found[0].1[2]),
        ("opened", &json!(20)),
        "{found:?}"
    );
    assert_eq!(
        (found[1].0, &found[1].1[1]),
        ("closed", &json!(5)),
        "{found:?}"
    );
    let v = ok(
        &ws,
        &[
            "scan",
            "openings",
            "--max-radius-mm",
            "1.5",
            "--against",
            "1",
        ],
    );
    assert_eq!(v["total_found"], 0, "{v}");

    // A narrower way is reported but only a missing one fails.
    let v = ok(&ws, &["check", "run", "tight", "same", "--against", "0"]);
    assert_eq!(v["narrower"].as_array().unwrap().len(), 1, "{v}");
    let n = &v["narrower"][0];
    let mm = |key: &str| (100.0 * n[key].as_f64().unwrap()).round();
    assert_eq!(n["name"], "tight");
    assert_eq!((mm("before_mm"), mm("now_mm")), (120.0, 60.0), "{v}");
    let v = fails(&ws, &["check", "run", "--against", "0"], 3, "checks_failed");
    let gone = &v["error"]["narrower"][0];
    assert_eq!(
        (&gone["name"], &gone["connected"]),
        (&json!("plugged"), &json!(false)),
        "{v}"
    );
}

fn write_image(path: &Path, shape: [usize; 3], value: impl Fn(usize, usize, usize) -> f32) {
    let [nx, ny, nz] = shape;
    let mut bytes = format!(
        "NRRD0004\ntype: float\ndimension: 3\nsizes: {nx} {ny} {nz}\nendian: little\n\
         encoding: raw\nspace: right-anterior-superior\n\
         space directions: (0.5,0,0) (0,0.5,0) (0,0,1)\nspace origin: (0,0,0)\n\n"
    )
    .into_bytes();
    for i in 0..nx * ny * nz {
        bytes.extend(value(i % nx, i / nx % ny, i / (nx * ny)).to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn scan_unwalled_finds_the_hole_in_a_shell() {
    let dir = tempfile::tempdir().unwrap();
    // A round shell in flat voxels. Rev 1 has a hole of 2 mm radius on its +x side.
    let (dims, spacing) = ([44u32, 44, 22], [0.5, 0.5, 1.0]);
    let from_center = |x: u32, y: u32, z: u32| {
        [(x, 22.0, 0.5), (y, 22.0, 0.5), (z, 11.0, 1.0)].map(|(v, c, s)| (f64::from(v) - c) * s)
    };
    let radius = |p: [f64; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let shell = |x, y, z| u8::from((5.0..6.5).contains(&radius(from_center(x, y, z))));
    let ws = workspace_at(dir.path(), dims, spacing, shell);

    // Empty inside with a thin film across, filled outside, blurred in between.
    let img = dir.path().join("ref.nrrd");
    write_image(&img, dims.map(|d| d as usize), |x, y, z| {
        let r = radius(from_center(x as u32, y as u32, z as u32));
        match r {
            r if r < 5.0 && x == 16 => 100.0,
            r if r < 5.6 => -900.0,
            r if r < 6.1 => -400.0,
            _ => 100.0,
        }
    });
    ok(&ws, &["image", "add", "ref", img.to_str().unwrap()]);
    let base = ["scan", "unwalled", "--image", "ref"];
    let ranges = ["--range-a", "-1000", "-800", "--range-b", "0", "200"];
    let scan = |extra: &[&str]| ok(&ws, &[&base[..], &ranges, extra].concat());
    assert_eq!(scan(&[])["total_found"], 0);

    let hole = dir.path().join("hole.npy");
    let coords: Vec<[i32; 3]> = (0..dims[2])
        .flat_map(|z| (0..dims[1]).flat_map(move |y| (0..dims[0]).map(move |x| [x, y, z])))
        .filter(|&[x, y, z]| {
            let p = from_center(x, y, z);
            shell(x, y, z) == 1 && p[0] > 0.0 && p[1].hypot(p[2]) < 2.0
        })
        .map(|v| v.map(|c| c as i32))
        .collect();
    write_coords(&hole, &coords);
    let hole = hole.to_str().unwrap();
    ok(&ws, &["sculpt", "--erase-voxels", hole, "--label", "1"]);

    let v = scan(&[]);
    assert_eq!(v["total_found"], 1, "{v}");
    let place = &v["items"][0];
    assert_eq!(place["selection"], "scan.unwalled.1");
    assert_eq!(place["metrics"]["at_image_border"], false);
    let c: Vec<f64> = serde_json::from_value(place["centroid"].clone()).unwrap();
    assert!(
        (32.0..36.0).contains(&c[0]) && (c[1] - 22.0).abs() < 1.0 && (c[2] - 11.0).abs() < 1.0,
        "{c:?}"
    );
    // The film counts as soon as thin parts do, and a box looks at one place only.
    assert!(scan(&["--min-thickness-mm", "0"])["total_found"].as_u64() > Some(1));
    let far = ["--box", "0", "0", "0", "20", "43", "21"];
    assert_eq!(scan(&far)["total_found"], 0);

    // Labelling what was found closes the hole.
    scan(&[]);
    ok(
        &ws,
        &[
            "labels",
            "relabel",
            "-s",
            "scan.unwalled.1",
            "--from",
            "0",
            "--to",
            "1",
        ],
    );
    assert_eq!(scan(&[])["total_found"], 0);

    fails(&ws, &base, 2, "usage");
    let overlap = ["--range-a", "-1000", "0", "--range-b", "0", "200"];
    fails(&ws, &[&base[..], &overlap].concat(), 2, "usage");
}
