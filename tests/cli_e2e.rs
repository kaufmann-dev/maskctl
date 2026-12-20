use std::collections::BTreeMap;
use std::process::Command;

use maskctl::codecs::{ExportDtype, VoxelBuffer, save_volume};
use maskctl::geometry::VolumeGeometry;
use serde_json::Value;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_maskctl")
}

fn run_json(ws: &std::path::Path, args: &[&str]) -> (i32, Value) {
    let out = Command::new(bin())
        .arg("-w")
        .arg(ws)
        .arg("--json")
        .args(args)
        .output()
        .expect("run maskctl");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout);
    let val: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!(
            "invalid JSON ({e}) for args {args:?}: stdout={stdout:?} stderr={:?}",
            String::from_utf8_lossy(&out.stderr)
        )
    });
    (code, val)
}

#[test]
fn full_cli_workflow_sweep_commit_preview_swarm_and_fields() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("phantom.nii.gz");
    let ws = dir.path().join(".maskwork");

    let dims = [36, 36, 36];
    let geom = VolumeGeometry::from_origin_spacing(dims, [0.0, 0.0, 0.0], [0.4, 0.4, 0.4]).unwrap();
    let mut data = vec![0u8; 36 * 36 * 36];
    for z in 4..32 {
        let r = if z < 18 { 8.0f32 } else { 10.5f32 }; // intentional >1 jump at z=18
        for y in 4..32 {
            for x in 4..32 {
                let d = ((x as f32 - 18.0).powi(2) + (y as f32 - 18.0).powi(2)).sqrt();
                if d <= r {
                    data[x + 36 * (y + 36 * z)] = if z < 12 { 7 } else { 3 };
                }
            }
        }
    }
    let mut names = BTreeMap::new();
    names.insert(3, "skull".into());
    names.insert(7, "teeth_upper".into());
    save_volume(
        &input,
        &geom,
        &VoxelBuffer::U8(data),
        &names,
        ExportDtype::Auto,
        false,
    )
    .unwrap();

    // 1. init & info & --fields
    let (code, v) = run_json(&ws, &["init", input.to_str().unwrap()]);
    assert_eq!(code, 0, "{v}");
    assert_eq!(v["ok"], true);
    assert_eq!(v["revision"], 0);

    let (code, v) = run_json(&ws, &["--fields", "revision,info.orientation", "info"]);
    assert_eq!(code, 0, "{v}");
    assert_eq!(v["revision"], 0);
    assert_eq!(v["info"]["orientation"], "RAS");
    assert!(v["info"].get("labels").is_none());

    // 2. scan & profile & render & slice
    let (code, v) = run_json(&ws, &["scan", "jumps", "--labels", "skull"]);
    assert_eq!(code, 0, "{v}");
    assert!(v["summary"]["total_jump_voxels"].as_u64().unwrap() > 0);

    let (code, v) = run_json(
        &ws,
        &[
            "profile", "--axis", "x", "--along", "z", "--at", "18", "--range", "14", "22",
            "--side", "max", "--label", "skull",
        ],
    );
    assert_eq!(code, 0, "{v}");
    assert!(v["jumps_gt1"].as_u64().unwrap() >= 1);

    let (code, v) = run_json(
        &ws,
        &[
            "render", "--mode", "raking", "--view", "view", "--size", "128",
        ],
    );
    assert_eq!(code, 0, "{v}");
    assert!(std::path::Path::new(v["image"].as_str().unwrap()).is_file());

    // 3. Parallel --sweep on sharpen + commit-preview!
    let (code, v) = run_json(&ws, &["select", "teeth", "--label", "teeth_upper"]);
    assert_eq!(code, 0, "{v}");
    let (code, sw) = run_json(
        &ws,
        &["sharpen", "-s", "teeth", "--sweep", "strength=0.8,1.6"],
    );
    assert_eq!(code, 0, "{sw}");
    assert_eq!(sw["sweep"], true);
    let pid = sw["candidates"][1]["preview_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(std::path::Path::new(sw["image"].as_str().unwrap()).is_file());

    // Branch head is still 0 after sweep!
    let (code, st) = run_json(&ws, &["status"]);
    assert_eq!(code, 0, "{st}");
    assert_eq!(st["head"], 0);

    let (code, cp) = run_json(&ws, &["commit-preview", &pid, "--verify"]);
    assert_eq!(code, 0, "{cp}");
    assert_eq!(cp["revision"], 1);
    assert!(std::path::Path::new(cp["verify_image"].as_str().unwrap()).is_file());

    // 4. Swarm branches + claims + merge
    let (code, _) = run_json(
        &ws,
        &[
            "claim", "set", "vault", "--owner", "w1", "--box", "0", "0", "14", "35", "35", "35",
            "--labels", "skull",
        ],
    );
    assert_eq!(code, 0);
    let (code, _) = run_json(
        &ws,
        &[
            "branch", "create", "w-vault", "--claim", "vault", "--owner", "w1",
        ],
    );
    assert_eq!(code, 0);

    // Worker edits inside claim -> succeeds!
    let (code, dj) = run_json(
        &ws,
        &[
            "-b",
            "w-vault",
            "dejump",
            "--box",
            "4",
            "4",
            "15",
            "32",
            "32",
            "30",
            "-l",
            "skull",
            "--axis",
            "auto",
            "--mode",
            "strict-ramp",
        ],
    );
    assert_eq!(code, 0, "{dj}");

    // Worker tries to edit teeth_upper outside claim -> exit 3 claim_violation!
    let (code, rej) = run_json(
        &ws,
        &[
            "-b",
            "w-vault",
            "sharpen",
            "--box",
            "4",
            "4",
            "4",
            "32",
            "32",
            "11",
            "-l",
            "teeth_upper",
            "--strength",
            "2.0",
        ],
    );
    assert_eq!(code, 3, "{rej}");
    assert_eq!(rej["error"]["code"], "claim_violation");

    // Merge w-vault into main cleanly!
    let (code, m) = run_json(&ws, &["merge", "w-vault", "--into", "main"]);
    assert_eq!(code, 0, "{m}");
    assert_eq!(m["merged"], true);

    // Export and verify output file exists
    let out_nii = dir.path().join("out.nii.gz");
    let (code, exp) = run_json(&ws, &["export", out_nii.to_str().unwrap()]);
    assert_eq!(code, 0, "{exp}");
    assert!(out_nii.is_file());
}
