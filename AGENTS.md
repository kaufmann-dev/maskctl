# maskctl Operating Guide for LLM Agents & `/swarm`

You inspect and edit binary and multi-label 3D volumes (`.nii`, `.nii.gz`, `.nrrd`, `.mha`) via a content-addressed `32³` chunked workspace (`.maskwork/`). Every command supports `--json` (always pass it and check `ok`) and `--fields a,b.c` to keep output compact.

## Core Loop (Fast Visual Feedback)

1. `maskctl init volume.nii.gz --json`: imports the volume as revision `0` on `main`, preserving the RAS+ affine and Caret XML label table.
2. `maskctl info --json`: read `dimensions`, `spacing_mm`, `orientation` (`LPS`/`RAS`), and every label's `id`, `name`, `voxels`, and `bbox`.
3. `maskctl scan --json`: cached full-volume QA overview (islands, cavities, `>1` voxel jumps, Z stair-stepping, spurs/pinches). Narrow with `maskctl scan KIND --json` (`jumps`, `stairsteps`, `islands`, `cavities`, `thin`, `necks`, `openings`, `unwalled`, `spikes`, `contacts`, `symmetry`, `asymmetry`), which saves `scan.KIND.N` selections and prints a `next` command.
4. **See**:
   - `maskctl render --mode raking --view overview --json`: 6 axis views under grazing light to expose stair-stepping; `--mode labels` to inspect all labels; `--labels core` to isolate one label even where labels touch; `--cut-plane x 307 +` to cut the volume open.
   - `maskctl slice --axis coronal --range 160 230 --count 9 --box 270 160 190 345 230 285 --grid --json`: 3×3 filmstrip with **direct voxel coordinate rulers** along top/left margins (read `[x, y, z]` straight off the image—no `pick` needed for 2D slices!). Add `--ghost-adjacent` (cyan = `s-1`, magenta = `s+1`) or `--overlay-jumps` to spot multi-voxel jumps immediately.
   - `maskctl slice --ortho --at-xyz X Y Z --json`: Axial + Coronal + Sagittal tri-planar crosshairs.
   - `maskctl pick <meta.json> U V [U V ...] --json`: exact ray-cast or slice unprojection → `voxel`, `adjacent_air`, `world_mm`, `label`, `label_name`, `face_normal`, `smooth_normal`.
   - `maskctl profile --axis y --along z --at 307 --range 380 440 --side min --label shell --json`: zero-image exact 1D contour heights and step deltas (`jumps_gt1`, `max_step`).
   - `maskctl image add scan scan.nii.gz --json`, then `maskctl slice --image scan --window LO HI ... --json`: the grey-value source image under label outlines, resampled through both affines. Purple means the image has no data there. Add `--compare REV` for side-by-side panels. If a source image exists, look at it before deciding what is real.
   - `maskctl path --from X Y Z --to X Y Z [--through LABELS] [--via X Y Z|SEL] [--box ...] [--within SEL] [--block SEL] --json`: is there a way between two places (background by default), how wide is it, and where is it narrowest? Use it to prove an opening is open or a wall is sealed. It takes the widest way, so name the opening you mean with `--via` unless `only_way` is `true`. Add `--image NAME --open-range LO HI` to measure the same way in a reference image.
   - `maskctl scan openings --max-radius-mm R [--box ...] [--image NAME] --json`: every small hole, channel, or corner-only leak, narrowest first, with source values inside, beside, and around it. Dents are not listed. With `--against REV` it lists only the ones that closed or opened since that revision (`metrics.change`), which also covers openings without a saved check.
   - `maskctl scan unwalled --image NAME --range-a LO HI --range-b LO HI [--min-thickness-mm T] [--box ...] --json`: places where two materials of the reference image touch with no label between them, i.e. walls that are missing from the labels.
   - `maskctl check add NAME connected|separated|label-unchanged|max-components|no-contact ... --json`, then `maskctl check run --json` after every edit: saved facts that must stay true. Exit 3 lists every failure. `check run --against REV` also gives each opening's earlier width and lists the ones that got `narrower`. `check add` returns `warnings` for checks too weak to catch damage.
   - `maskctl render --camera X Y Z --yaw D --pitch D [--fov D] --json`: view from an exact voxel, including from inside cavities (yaw 0 = anterior, 90 = right; pitch 90 = superior); `pick` works on it. `--mode smooth` interpolates the surface between voxels, `--mode voxel` shows the exact blocks.
5. **Select**: `maskctl select NAME --box X0 Y0 Z0 X1 Y1 Z1 --label shell --json` (also `--slab`, `--sphere`, `--world-box`, `--component`, `--contact`, `--surface`, `--thin MAX_MM`, `--facing`, `--image NAME --intensity LO HI`, `--mode add|subtract|intersect`, `--dilate`, `--erode`, `--shared`).
6. **Tune Visually Without Trial-and-Error (`--sweep` / `--preview`)**:
   - Instead of blind edit → render → undo loops, pass `--sweep param=v1,v2,v3` on `destep`, `dejump`, `smooth`, `sharpen`, `straighten`, or `morph`.
   - `maskctl` runs all candidates in parallel in memory, saves them as previews without mutating the branch, and emits **one** annotated comparison PNG with metrics stamped on each tile.
   - Open that single image, choose the winner, and promote it in `< 5 ms`:
     ```sh
     maskctl commit-preview <preview_id> --verify --json
     ```
   - Say why with `-m "..."` on any command that commits (or on its `--preview`); `maskctl log --json` shows it as `message`.
7. **Default Safety**: Editing label `L` ONLY modifies transitions between `0` (background) and `L` unless `--overwrite-labels` or `--overwrite-all` is passed. Set `maskctl lock --max-deviation-mm 2.0 --protect-label core` to guard everything else. Add `--keep-topology` to any reshaping command so it cannot open or close a hole, split a piece, or join two (`held_back` counts the skipped voxels; openings can still get narrower).
8. **Export**: `maskctl export part.npy --box X0 Y0 Z0 X1 Y1 Z1 --json` writes a raw array indexed `[x, y, z]` for scripts (`origin_voxel` in the output is its offset). `maskctl import part.npy --box X0 Y0 Z0 X1 Y1 Z1 -m "why" --json` commits the edited array as one revision with all its labels, or refuses it as a whole (`--labels L,...` names the only labels it may change; `--keep-topology` refuses opened or closed holes). To test it first: `maskctl branch create try`, import with `-b try`, run `check run -b try` and `diff HEAD_BEFORE HEAD_TRY --spots`, then `maskctl merge try`. `maskctl export edited.nii.gz --json` writes the deliverable (atomic write + read-back verification, preserving affine and Caret XML label table). Extract surface meshes afterwards with `medsurface labelmap extract edited.nii.gz -o edited.stl`.

## Recipes for Common Requests

### 1. Delete visible stair-stepping ("delete any visible stair stepping")

```sh
# 1) Inspect terraces under grazing light and quantify them
maskctl render --mode raking --view overview --json
maskctl scan stairsteps --labels shell --axis z --json

# 2) Select the terraced region (e.g. everything above z=340) and sweep sigma_axis
maskctl select upper --slab z 340 555 --label shell --json
maskctl destep -s upper --axis z --sweep sigma_axis=1.5,2.5,3.5 --json

# 3) Inspect the single sweep PNG under raking light, then commit the cleanest candidate
maskctl commit-preview <preview_id> --verify --json
```

Notes:
- `--protect-features` is ON by default (freezes high-curvature tips, rims, and small openings); pass `--no-protect-features` only inside broad, smooth areas.
- Use `--axis auto` for multi-axis/fused scans or `--normal NX NY NZ` for tilted slice planes.
- Use `maskctl blend-seam --seam-box 0 0 0 615 461.5 461.5 --band-mm 8.0` (for a smaller scan fused inside a larger one) or `--axis-plane z 461.5 --axis-plane y 461.5` to remove scan-fusion registration steps with 4th-order curvature-preserving fairing (no grooves on curved surfaces) and zero edits outside the seam ribbon.
- Use `maskctl clean --heal-holes --max-hole-mm 4.0 --hole-axis x` to close small unintended thin-wall perforations along the wall's tangent plane without straightening the wall or bridging neighboring gaps.
- `--min-thickness-mm 1.4` prevents thinning fragile walls.
- Use `--band z 320 380` to ramp smoothly from frozen (`<=320`) to fully faired (`>=380`).

### 2. Fix `>1` voxel contour jumps ("sometimes the voxels jump by more than 1, fix that")

```sh
# 1) Locate genuine >1-voxel jumps (surface-normal-aware: avoids shallow dome false positives)
maskctl scan jumps --labels shell --axis auto --json
# Or check a specific profile quantitatively without images:
maskctl profile --axis y --along z --at 307 --range 380 440 --side min --label shell --json

# 2) Repair via localized SDF ramping (or --mode strict-ramp for discrete Lipschitz-1 beveling)
maskctl dejump -s scan.jumps.1 --axis auto --mode strict-ramp --max-shift-mm 1.2 --verify --json

# 3) Confirm jump count dropped
maskctl scan jumps --within scan.jumps.1 --labels shell --axis auto --json
```

### 3. Sharpen ridges and grooves ("make the edges crisper")

```sh
# 1) Isolate one label cleanly
maskctl render --labels core --view orbit --mode smooth --json

# 2) Sweep SDF unsharp sharpening (crevice_boost deepens valleys; ridge_boost sharpens ridges)
maskctl select core --label core --json
maskctl sharpen -s core --crevice-boost 1.6 --ridge-boost 1.2 --sweep strength=0.8,1.5,2.2 --json
maskctl commit-preview <preview_id> --verify --json

# 3) Optional: deepen concave grooves further
maskctl sharpen -s core --mode crevices --radius-mm 1.2 --strength 1.4 --preview --json

# 4) Optional: carve crisp grooves with V-groove chisel blades (other labels are protected automatically)
maskctl sculpt -l core --stdin --verify --json <<'EOF'
[
  {"op":"chisel","action":"erase","points":[[305,130,150],[305,148,150]],"normal":[0,0,1],"depth":4.5,"angle_deg":45}
]
EOF
```

Tip: If the voxel spacing (`0.4 mm`) limits edge sharpness, optionally supersample first with `maskctl resample --spacing-mm 0.2` (smooth multi-label SDF upsampling).

### 4. Straighten a thin wall ("straighten this wall")

```sh
# 1) Inspect the wall with a coronal filmstrip (voxel coords are printed on the rulers!)
maskctl slice --axis coronal --range 155 235 --count 9 --box 270 155 190 345 235 290 --grid --json

# 2) Estimate the bilateral symmetry plane of the whole object
maskctl scan symmetry --labels shell --json

# 3) Select the space around the wall, between its attachments (`straighten` isolates
#    the central wall automatically and ignores neighboring walls)
maskctl select plate --box 290 175 202 322 238 276 --label shell --json

# 4) Sweep straightening strength with a coronal slice preview!
maskctl straighten -s plate --symmetry-plane --mode shift --feather-mm 2.4 \
  --preview-slice coronal --sweep strength=0.5,0.8,1.0 --json
maskctl commit-preview <preview_id> --verify --json
```

Notes:
- `--mode shift` preserves the wall's exact thickness (unit-Jacobian 2D column shift) and feathers smoothly into its attachments while protecting neighboring walls automatically.
- Avoid `--thin` if the wall has a thick bump, since excluding the bump pins it as an attachment.
- Use `--mode rebuild --thickness-mm 1.0` if the wall has perforations or missing pieces that need reconstruction.
- Use `--axis-plane x 307` or `--plane-points X1 Y1 Z1 X2 Y2 Z2 X3 Y3 Z3` when aligning to a custom plane instead of the global symmetry plane.

### 5. Chain edits without double quantization (`pipeline`)

```sh
maskctl pipeline -s core --verify --json --steps '[
  {"op":"smooth","method":"taubin","sigma_mm":0.5,"iterations":2},
  {"op":"sharpen","strength":1.5,"crevice_boost":1.8,"ridge_boost":1.2}
]'
```

### 6. Custom ad-hoc Python/NumPy transforms (`exec`)

When a task needs bespoke math not covered by built-in operators, run Python directly inside `maskctl`'s transactional ROI sandbox (enforces claims, edit lock, label protection, `--preview`, `--verify`, undo, and 3-way swarm merges!):

```sh
maskctl exec -s plate --pad 8 --with-sdf --preview --json -- python3 -c '
import os, json, numpy as np
meta = json.load(open(os.environ["MASKCTL_META"]))
phi = np.load(os.environ["MASKCTL_SDF_IN"])
# Modify continuous SDF in mm (<= 0 is inside target label)
np.save(os.environ["MASKCTL_SDF_OUT"], phi)
'
```

Environment variables provided to the script:
- `MASKCTL_ROI_IN` / `MASKCTL_ROI_OUT`: C-order `uint16` `(nx, ny, nz)` `.npy` paths
- `MASKCTL_ACTIVE`: C-order `uint8` `(nx, ny, nz)` selection mask (`1` = editable)
- `MASKCTL_META`: JSON with `origin_ijk`, `shape`, `spacing_mm`, `index_to_world`, `target_label`, `labels`
- `MASKCTL_SDF_IN` / `MASKCTL_SDF_OUT` (with `--with-sdf`): C-order `float32` SDF in mm
- `MASKCTL_IMAGE_IN` / `MASKCTL_IMAGE_COVERED` (with `--image NAME`): C-order `float32` image values (`NaN` = no data) and `uint8` coverage

## Antigravity `/swarm` Playbooks

### Mode A: Shared Workspace (`workspace: "inherit"` or shared `MASKCTL_WORKSPACE`)

1. **Coordinator** initializes, sets non-overlapping claims, and forks one branch per worker:
   ```sh
   maskctl init volume.nii.gz --json
   maskctl claim set upper --owner w-upper --box 100 80 340 500 610 565 --labels shell --json
   maskctl claim set core  --owner w-core  --labels core --json
   maskctl claim set plate --owner w-plate --box 265 130 185 350 265 305 --labels shell --json
   maskctl branch create upper --claim upper --owner w-upper --json
   maskctl branch create core  --claim core  --owner w-core  --json
   maskctl branch create plate --claim plate --owner w-plate --json
   maskctl render --mode claims --view overview --json
   ```
2. **Each Worker** sets `MASKCTL_BRANCH=<name>` (or passes `-b <name>`) and works completely independently:
   - Reads, renders, sweeps, edits, and commits are lock-free across workers (only ref finalization holds `.lock` for ~1 ms).
   - Selections created without `--shared` stay isolated to each worker's branch.
   - Any attempt to edit outside the worker's claim is rejected with exit code `3` (`claim_violation` / `foreign_claim_violation`).
3. **Coordinator** monitors with `maskctl status --json` (and `maskctl render --mode branches --json`), then 3-way merges:
   ```sh
   maskctl merge upper --json
   maskctl merge core  --json
   maskctl merge plate --json
   maskctl scan --reference 0 --out qa/ --json
   maskctl export edited.nii.gz --json
   ```
   If two workers touched the same voxels, `merge` exits `3` (`merge_conflict`), saves selection `merge.conflicts`, and lets the coordinator inspect (`maskctl slice --ortho -s merge.conflicts`) or resolve with `--strategy theirs|ours|union|label-priority`.

### Mode B: Isolated Clones (`workspace: "share"` / `"branch"`)

When each swarm worker has its own directory copy:
- Worker exports a compact sparse delta patch: `maskctl patch export -o core.maskpatch --json`
- Coordinator applies each worker's patch onto `main` with full 3-way conflict detection: `maskctl patch apply core.maskpatch --json`

## Error Recovery

| Error code                                                       | Exit | Recovery                                                                                                                                               |
| ---------------------------------------------------------------- | ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `branch_head_moved`                                              | `1`  | Another process committed on the same branch while you computed; re-run your command on the new head (or isolate workers onto separate `-b` branches). |
| `claim_overlap`                                                  | `3`  | Adjust claim boxes/labels to be disjoint, or pass `--allow-overlap` explicitly.                                                                        |
| `claim_violation` / `foreign_claim_violation`                    | `3`  | Narrow your `--selection` / `--box` / `--label` to stay inside your worker's claim.                                                                    |
| `protected_label` / `protected_selection` / `deviation_exceeded` | `3`  | Reduce `--max-shift-mm`, narrow your selection, or adjust `maskctl lock`.                                                                              |
| `connectivity_broken` / `thin_wall_violation`                    | `3`  | Reduce strength/shift, raise `--feather-mm`, or inspect thin areas with `maskctl slice --ortho`.                                                       |
| `merge_conflict` / `patch_conflict`                              | `3`  | Inspect `merge.conflicts` with `maskctl slice --ortho -s merge.conflicts`, then re-run with `--strategy theirs\|ours\|union\|label-priority`.          |
| `no_change`                                                      | `3`  | Parameters were too small to move any voxel across the zero level set; increase strength/radius or inspect with `--sweep`.                             |
