//! End-to-end tests for reference images, path tests, checks, voxel lists, necks, and cameras.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::run_json;
use maskctl::codecs::{ExportDtype, VoxelBuffer, save_volume};
use maskctl::geometry::VolumeGeometry;
use serde_json::{Value, json};

/// Create a workspace of `dims` at 0.5 mm; labels are 1 `shell` and 2 `core`.
fn workspace(dir: &Path, dims: [u32; 3], label: impl Fn(u32, u32, u32) -> u8) -> PathBuf {
    let geom = VolumeGeometry::from_origin_spacing(dims, [0.0; 3], [0.5; 3]).unwrap();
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
