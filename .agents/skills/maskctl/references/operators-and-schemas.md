# maskctl Operators, Schemas & Error Reference

Exact `--sweep` parameter names, JSON schemas (`sculpt`, `pipeline`, `warp`,
`exec`), render modes, `scan` kinds, and error recovery for `maskctl`.

## Valid `--sweep` Parameter Names

`--sweep param=v1,v2[,...]` accepts **1 to 6** comma-separated numeric values.

| Command      | Accepted `param` names                                             | Notes                                |
| ------------ | ------------------------------------------------------------------ | ------------------------------------ |
| `destep`     | `sigma_axis`, `sigma_ortho`, `max_shift`, `iterations`             | Renders sweep sheet in `raking` mode |
| `blend-seam` | `band`, `sigma_normal`, `sigma_tangent`, `max_shift`               | Renders sweep sheet in `raking` mode |
| `dejump`     | `max_shift`, `passes`, `window`                                    |                                      |
| `smooth`     | `sigma` (`sigma_mm`), `iterations` (`iters`), `max_shift`          |                                      |
| `sharpen`    | `strength`, `radius`, `crevice`, `ridge`                           |                                      |
| `straighten` | `strength`, `feather` (`feather_mm`), `thickness` (`thickness_mm`) | Auto-uses coronal 2D slice preview   |
| `morph`      | Any label (e.g., `radius`); values set `radius_mm`                 |                                      |

## `render --mode` Values

| Mode        | What it visualizes                                                           |
| ----------- | ---------------------------------------------------------------------------- |
| `smooth`    | Surface interpolated between voxels (default); thin walls and holes are kept |
| `raking`    | Grazing-light shading to expose slice stair-stepping and scan-fusion seams   |
| `voxel`     | Flat-faced voxel shading showing raw grid discretization                     |
| `labels`    | Color-coded multi-label map with legend                                      |
| `selection` | Highlights `-s/--selection` overlay on the 3D surface                        |
| `diff`      | 3D delta against `--against REV` (defaults to parent revision or rev `0`)    |
| `jumps`     | Surface-normal-aware `>1`-voxel jump magnitude heatmap                       |
| `thickness` | Local wall thickness heatmap (mm)                                            |
| `leak`      | Thin/leaking boundary diagnostic overlay                                     |
| `claims`    | Active claim boxes/labels overlay                                            |
| `branches`  | Dirty chunks per branch overlay                                              |

Views: `--view overview` (6 axis views, 3×2), `--view orbit` (3×3 orbit
around target), `--view view` (single camera with `--azimuth`/`--elevation` or
`--auto`), or `--camera X Y Z --yaw D --pitch D --fov D` to look from any open
voxel, even inside a cavity. Yaw 0 looks anterior (`+Y`), 90 right (`+X`);
pitch 90 looks superior (`+Z`). `pick` works on all of them.

## `scan` Kinds

Omit `KIND` for a full cached QA report (optionally `--reference REV --out qa/`
to write `report.json` and `report.md`). Pass a `KIND` to save selections
`scan.<KIND>.1..N` and return ranked findings with `next` commands:

| `KIND` (aliases)              | Default focus & key options                                                                                                              |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `jumps`                       | `--axis auto\|x\|y\|z` (default `auto`), `--min-jump 1.5`, `--max-jump 6.5`                                                              |
| `stairsteps`                  | `--axis x\|y\|z` (default `z`), `--min-run 3`                                                                                            |
| `islands` (`components`)      | `--min-voxels N`                                                                                                                         |
| `cavities`                    | Enclosed background voids inside foreground                                                                                              |
| `thin`                        | Walls thinner than `--min-mm 2.0`                                                                                                        |
| `spikes` (`spurs`, `pinches`) | 1-voxel protruding spurs and 2×2 diagonal checkerboard pinches                                                                           |
| `necks`                       | Pieces a cut of `--max-area-mm2 A` would free, from `--min-voxels 100` up; use `--box` on large volumes                                  |
| `openings`                    | Holes, channels and corner-only gaps up to `--max-radius-mm R`, narrowest first; `--image NAME` adds source values; dents are not listed |
| `unwalled`                    | Two materials of `--image NAME`, given as `--range-a LO HI` and `--range-b LO HI`, that touch with no label between them, largest first  |
| `contacts`                    | Pairs of distinct labels touching each other                                                                                             |
| `symmetry`                    | Estimates whole-volume left-right symmetry plane (`plane.origin_voxel`, `normal_voxel`)                                                  |
| `asymmetry`                   | Regions with largest bilateral asymmetry relative to the symmetry plane                                                                  |

Each `openings` item reports `radius_vox` as `path` does, `corner_only`, and with
`--image` the values `inside`, on both `sides`, and in the surrounding `wall`: an
opening whose inside looks like its wall is probably false. Its selection is the
narrowest cross-section, so filling exactly those voxels closes it. Pass `--box`
on large volumes. With `--against REV` only openings that closed or opened since
that revision are listed, widest first, with `change` in their metrics and the
counts in `summary.changes`; one that merely moved by up to two voxels is not.

`unwalled` finds partitions and shells that are missing from the labels. Only
unlabelled voxels count as material, and parts thinner than `--min-thickness-mm T`
(default 3 voxels) are ignored, so raise `T` if a lining is listed. Two materials
that belong together anywhere, such as the space around an object, form one large
place. Labelling a selection separates the materials there
(`labels relabel -s scan.unwalled.N --from 0 --to LABEL`). `at_image_border` marks
places next to the end of the image or to missing values, where a wall may only be
out of view.

All targeted scans accept `--within SEL`, `--box X0 Y0 Z0 X1 Y1 Z1`,
`-l/--labels`, `--limit 10`, and `--rev REV`.

## `sculpt` JSON Schema

Pass a JSON array via `--stdin` or `-f/--file PATH`. Every primitive accepts
optional `"label": <u16>` (defaults to `-l/--label` or inferred target label)
and `"action": "paint"|"erase"|"relabel"`. All coordinates and lengths are in
**voxel units**.

```json
[
  {"op": "sphere", "action": "paint", "center": [300, 200, 150], "radius": 4.5},
  {"op": "ellipsoid", "action": "erase", "center": [300, 200, 150], "radii": [5.0, 3.0, 2.0]},
  {"op": "box", "action": "erase", "min": [290, 190, 140], "max": [310, 210, 160]},
  {"op": "capsule", "action": "paint", "points": [[300, 130, 150], [300, 150, 155]], "radius": 2.0, "radii": [2.5, 1.2]},
  {"op": "chisel", "action": "erase", "points": [[305, 130, 150], [305, 148, 150]], "normal": [0, 0, 1], "depth": 4.5, "angle_deg": 45.0},
  {"op": "plane-cut", "action": "erase", "origin": [300, 140, 150], "normal": [1, 0, 0], "width": 2.0, "bbox": [[290, 125, 140], [310, 155, 160]]},
  {"op": "slab", "action": "paint", "origin": [307, 200, 240], "normal": [1, 0, 0], "thickness": 3.0, "bbox": [[295, 175, 205], [319, 235, 275]]},
  {"op": "flood-fill", "action": "relabel", "seed": [300, 200, 150], "max_voxels": 50000, "label": 7},
  {"op": "voxels", "action": "paint", "coords": [[300, 200, 150], [301, 200, 150]]}
]
```

To write voxels computed elsewhere, skip JSON: `sculpt -l LABEL
--paint-voxels P.npy --erase-voxels E.npy` takes integer N×3 `X Y Z` arrays and
commits one revision. Unlike the batch above it never skips silently: if any
voxel is outside the volume, `--box`, or `--selection`, holds another label, or
is in both lists, it writes nothing and exits 3 with `error.refused`
(`count` and one `example` per reason).

To commit a whole edited array with any number of labels, use `import FILE
[--box ...] [--labels L,...]`. An `.npy` file must have exactly the shape of
`--box` (or of the volume); `.nii`, `.nii.gz`, `.nrrd`, and `.mha` files must
lie on the workspace grid. It writes everything or nothing.

Notes:
- `capsule`: optional `radii` array (one radius per point) creates tapered
  capsules/cones and overrides `radius`.
- `chisel`: default `action` is `"erase"`, default `angle_deg` is `45.0`;
  `normal` points **into** the material along the cut direction.
- `plane-cut`: requires `"bbox"` or `-s/--selection` to bound the cut.
- `slab`: default `action` is `"paint"`; `"bbox"` is required.
- CLI single-primitive shortcuts: `--sphere CX CY CZ R`,
  `--bridge X0 Y0 Z0 X1 Y1 Z1 R`,
  `--chisel X0 Y0 Z0 X1 Y1 Z1 NX NY NZ DEPTH ANGLE_DEG` (use `--action paint|erase|relabel`, default `erase`).

## `pipeline` JSON Schema

Pass a JSON array via `--steps '[...]'`, `-f/--file`, or `--stdin`. All steps
run sequentially on a continuous `f32` SDF and quantize back to voxels once at
the end:

```json
[
  {"op": "smooth", "method": "taubin", "sigma_mm": 0.6, "iterations": 2, "max_shift_mm": 1.0, "min_thickness_mm": 1.0},
  {"op": "destep", "axis": 2, "sigma_axis": 2.0, "sigma_ortho": 0.75, "iterations": 2, "max_shift_mm": 1.0, "protect_features": true, "min_thickness_mm": 1.4},
  {"op": "sharpen", "mode": "unsharp", "radius_mm": 1.2, "strength": 1.5, "crevice_boost": 1.8, "ridge_boost": 1.2, "max_shift_mm": 0.8},
  {"op": "straighten", "symmetry_plane": true, "mode": "shift", "strength": 0.9, "feather_mm": 3.0, "thickness_mm": 1.2},
  {"op": "warp", "handles": [{"from": [300, 200, 150], "to": [302, 200, 150], "radius": 12.0}]},
  {"op": "mirror", "copy_positive_to_negative": true, "blend_vox": 2.0},
  {"op": "offset", "delta_mm": -0.3},
  {"op": "subtract-sphere", "center": [300, 200, 150], "radius_mm": 3.0}
]
```

Notes:
- `destep.axis` in `pipeline` JSON is an integer (`0`=x, `1`=y, `2`=z; default `2`).
- `straighten`: if `symmetry_plane` is false and `origin`/`normal` are omitted,
  fits a plane via PCA on the selection.
- `offset`: **negative `delta_mm` dilates**; **positive `delta_mm` erodes**.
- `subtract-sphere`: `center` is in voxel coords; `radius_mm` is in mm.

## `warp` Handles JSON Schema

For `maskctl warp -s SEL --stdin` (or `-f FILE`):

```json
[
  {"from": [300.0, 200.0, 150.0], "to": [304.0, 200.0, 150.0], "radius": 15.0}
]
```

`from`, `to`, and `radius` are in **voxel units** (compactly-supported Wendland
C2 RBF). Or skip handles with `--mirror-symmetry --copy-side pos|neg --blend-vox 2.0`.

## `exec` Sandbox Contract

```sh
maskctl exec -s roi_box --pad 8 --with-sdf --preview --json -- python3 -c '...'
```

Environment variables injected into the child process:
- `MASKCTL_ROI_IN`: C-order `uint16` `(nx, ny, nz)` `.npy` (read as `arr[x, y, z]`)
- `MASKCTL_ROI_OUT`: write modified C-order `uint8`/`uint16`/`float32` `(nx, ny, nz)` `.npy` here
- `MASKCTL_ACTIVE`: C-order `uint8` `(nx, ny, nz)` editable mask (`1` = editable; **voxels with `0` are never modified**)
- `MASKCTL_META`: JSON containing `revision`, `branch`, `origin_ijk`, `selection_box`, `padded_box`, `shape`, `spacing_mm`, `index_to_world`, `target_label`, `labels`
- `MASKCTL_SDF_IN` / `MASKCTL_SDF_OUT` (only with `--with-sdf`): C-order `float32` `(nx, ny, nz)` SDF in mm (`<= 0.0` is inside `target_label`)
- `MASKCTL_IMAGE_IN` (only with `--image NAME`): C-order `float32` `(nx, ny, nz)` image values, `NaN` where the image has no data
- `MASKCTL_IMAGE_COVERED` (only with `--image NAME`): C-order `uint8`, `1` where the image has data

Write either `MASKCTL_ROI_OUT` or `MASKCTL_SDF_OUT` (if both exist,
`MASKCTL_ROI_OUT` takes precedence).

## Error Codes & Recovery

| Code                                                             | Exit | Cause & Recovery                                                                                                                                 |
| ---------------------------------------------------------------- | ---: | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `workspace_not_found`                                            |  `1` | Run `maskctl init <volume> --json` or pass `-w/--workspace` / `MASKCTL_WORKSPACE`.                                                               |
| `not_found`                                                      |  `1` | Missing branch, revision, selection, claim, landmark, or label. Check `info`/`selections`/`branch list`.                                         |
| `branch_head_moved`                                              |  `1` | Branch head changed since computation or preview. Re-run on the new head (or isolate workers on `-b` branches).                                  |
| `stale_selection`                                                |  `1` | Refresh the selection with `maskctl select NAME --rerun --json`.                                                                                 |
| `usage` / `invalid_format` / `json_error`                        |  `2` | Fix CLI flags, JSON payload syntax, or input volume format (`.nii`, `.nii.gz`, `.nrrd`, `.mha`).                                                 |
| `no_change`                                                      |  `3` | Parameters moved 0 voxels across the zero level set. Increase strength/radius/sigma or inspect with `--sweep`.                                   |
| `claim_overlap`                                                  |  `3` | Make claim boxes/labels disjoint, or pass `--allow-overlap` explicitly.                                                                          |
| `claim_violation` / `foreign_claim_violation`                    |  `3` | Narrow `--selection`, `--box`, or `--label` to stay inside the worker's own claim.                                                               |
| `protected_label` / `protected_selection` / `deviation_exceeded` |  `3` | Reduce `--max-shift-mm`, narrow selection, or inspect/adjust `maskctl lock`.                                                                     |
| `connectivity_broken` / `thin_wall_violation`                    |  `3` | Lower strength/shift, raise `--feather-mm`, or inspect thin regions with `slice --ortho`.                                                        |
| `merge_conflict` / `patch_conflict`                              |  `3` | Inspect auto-saved `merge.conflicts` with `slice --ortho -s merge.conflicts`, then re-run with `--strategy theirs\|ours\|union\|label-priority`. |
| `grid_mismatch`                                                  |  `3` | Cannot merge or patch across different grid dimensions (e.g., after `resample`). Resample on `main` only.                                        |
| `volume_too_large`                                               |  `3` | `resample` exceeded the 1.2B-voxel safety cap; choose a larger `--spacing-mm`.                                                                   |
| `shape_mismatch` / `affine_mismatch` (`import`)                  |  `3` | The file is not on the workspace grid. Pass the `--box` it was exported with, or resample it.                                                    |
| `unknown_labels` / `other_labels_changed`                        |  `3` | `import`: create the missing labels with `labels create`, or correct the file or `--labels`.                                                     |
| `empty_mesh` / `crossing_faces` / `invalid_mesh` (`mesh`)        |  `3` | No valid surface, nothing was written. Clean the labels (`clean --drop-islands --fix-pinches`), or try `--smooth light` or `--max-error-mm 0`.   |
| `exec_failed` / `shape_mismatch` / `no_output`                   |  `3` | Child script failed, wrote wrong `(nx, ny, nz)` shape, or wrote neither `MASKCTL_ROI_OUT` nor `MASKCTL_SDF_OUT`.                                 |
