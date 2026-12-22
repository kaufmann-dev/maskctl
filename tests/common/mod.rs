use std::path::Path;
use std::process::Command;

use serde_json::Value;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_maskctl")
}

pub fn run_json(ws: &Path, args: &[&str]) -> (i32, Value) {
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
