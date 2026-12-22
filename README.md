# maskctl

Headless, pure-Rust CLI for multimodal LLM agents, alone or several in parallel, to inspect, diagnose, and surgically edit binary and multi-label 3D volumes.

See [AGENTS.md](AGENTS.md) for the complete LLM operating manual, recipes, and playbooks for parallel work.

## Highlights

- **Pure safe Rust (`unsafe_code = "forbid"`), zero GPU/OpenGL/VTK dependencies**: fast native startup (~5 ms), parallel `rayon` 3D volumetric math, and deterministic pure-CPU 2-level brick raycasting + annotated 2D slice filmstrips.
- **Multi-label native**: reads and writes `.nii`, `.nii.gz` (preserving NIfTI affine and Caret XML `LabelTable`), `.nrrd` (raw/gzip), and `.mha` (raw/zlib).
- **Round trip to your own scripts**: `export` any box as a NumPy array and `import` the result as one revision, checked for shape, affine, labels, locks, and claims.
- **Surface meshes**: `mesh` turns labels into one smooth, closed STL, and refuses to write a surface with open edges or crossing faces.
- **Reference images**: add the grey-value scan a labelmap came from, see it under label outlines, select by intensity, and pass it to scripts.
- **Path tests**: check whether two places are connected, how wide the way is, where it is narrowest, and whether it is the only one.
- **Hole-safe edits**: `--keep-topology` keeps smoothing and carving from piercing thin walls or closing small openings.
- **Small openings**: list every hole and leak up to a given width, with the source image's values at each one, or only those that closed or opened since an earlier revision.
- **Missing walls**: list the places where two materials of the source image touch although a labelled wall should separate them.
- **Edit review**: `diff A B --spots` lists the places an edit changed most and draws each one before and after, even inside closed objects.
- **Saved checks**: record what must stay true (sealed walls, open passages, untouched labels, single pieces, no contact) and re-test it after every edit.
- **Visual-first LLM fast loops**: every editing command supports `--preview`, parallel `--sweep param=v1,v2,v3` (one A/B/C/D comparison sheet + instant `commit-preview`), and inline `--verify` before/after sheets.
- **Quantization-free SDF `pipeline` + sandboxed `exec` bridge**: chain multiple continuous `f32` SDF transforms with a single final quantization, or run any ad-hoc Python/NumPy script on a cropped padded ROI `.npy` (and optional `--with-sdf`) under full label protection, claim, edit-lock, and revision-history guarantees.
- **Parallel work**: content-addressed `32³` LZ4+BLAKE3 chunk DAG, lock-free reads & compute, millisecond `flock`-serialized branch commits, spatial/label `claim` leases, O(changed-chunks) exact voxel 3-way `merge`, visual `--mode claims|branches` maps, and portable `.maskpatch` deltas.

## Build & Install

Requires Rust 1.85+ (edition 2024).

```sh
cargo build --release
# Optional: install onto PATH
cargo install --path .
```

## Quick Start

```sh
maskctl init volume.nii.gz --json
maskctl info --json
maskctl render --mode raking --view overview --json
maskctl slice --ortho --grid --json

# Parallel visual parameter sweep without modifying the branch
maskctl select core --label core --json
maskctl sharpen -s core --sweep strength=0.8,1.5,2.2 --json
maskctl commit-preview <preview_id> --verify --json

# Export back to NIfTI (with preserved affine and Caret XML label table)
maskctl export edited.nii.gz --json

# Or write labels as one smooth, closed surface
maskctl mesh part.stl --labels 1,2 --json
```

Add `--json` to any command for a single-line JSON envelope (`{"ok":true,...}` or `{"ok":false,"error":{...}}`), and `--fields a,b.c` to return only selected keys.

| Exit code | Meaning                                                                               |
| --------- | ------------------------------------------------------------------------------------- |
| `0`       | Success                                                                               |
| `1`       | Operational error (missing workspace/branch/rev/selection, `branch_head_moved`)       |
| `2`       | Usage or input format error                                                           |
| `3`       | Rejected edit, claim/lock/connectivity violation, or merge conflict (nothing written) |

## Development

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```
