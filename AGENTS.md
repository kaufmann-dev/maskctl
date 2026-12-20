# maskctl Operating Guide for LLM Agents & `/swarm`

You inspect and edit binary and multi-label 3D medical volumes (`.nii`, `.nii.gz`, `.nrrd`, `.mha`) via a content-addressed `32³` chunked workspace (`.maskwork/`). Every command supports `--json` (always pass it and check `ok`) and `--fields a,b.c` to keep output compact.

## Core Loop (Fast Visual Feedback)

1. `maskctl init volume.nii.gz --json`: imports the volume as revision `0` on `main`, preserving the RAS+ affine and Caret XML label table.
2. `maskctl info --json`: read `dimensions`, `spacing_mm`, `orientation` (`LPS`/`RAS`), and every label's `id`, `name`, `voxels`, and `bbox`.
3. `maskctl scan --json`: cached full-volume QA overview (islands, cavities, `>1` voxel jumps, Z stair-stepping, spurs/pinches). Narrow with `maskctl scan KIND --json` (`jumps`, `stairsteps`, `islands`, `cavities`, `thin`, `spikes`, `contacts`, `symmetry`, `asymmetry`), which saves `scan.KIND.N` selections and prints a `next` command.
4. **See**:
   - `maskctl render --mode raking --view overview --json`: 6 anatomical views under grazing light to expose stair-stepping; `--mode labels` to inspect all labels; `--labels teeth_upper` to isolate one label even in a closed bite; `--cut-plane x 307 +` to slice open internal anatomy.
   - `maskctl slice --axis coronal --range 160 230 --count 9 --box 270 160 190 345 230 285 --grid --json`: 3×3 filmstrip with **direct voxel coordinate rulers** along top/left margins (read `[x, y, z]` straight off the image—no `pick` needed for 2D slices!). Add `--ghost-adjacent` (cyan = `s-1`, magenta = `s+1`) or `--overlay-jumps` to spot multi-voxel jumps immediately.
   - `maskctl slice --ortho --at-xyz X Y Z --json`: Axial + Coronal + Sagittal tri-planar crosshairs.
   - `maskctl pick <meta.json> U V [U V ...] --json`: exact ray-cast or slice unprojection → `voxel`, `adjacent_air`, `world_mm`, `label`, `label_name`, `face_normal`, `smooth_normal`.
   - `maskctl profile --axis y --along z --at 307 --range 380 440 --side min --label skull --json`: zero-image exact 1D contour heights and step deltas (`jumps_gt1`, `max_step`).
5. **Select**: `maskctl select NAME --box X0 Y0 Z0 X1 Y1 Z1 --label skull --json` (also `--slab`, `--sphere`, `--world-box`, `--component`, `--contact`, `--surface`, `--thin MAX_MM`, `--facing`, `--mode add|subtract|intersect`, `--dilate`, `--erode`, `--shared`).
6. **Tune Visually Without Trial-and-Error (`--sweep` / `--preview`)**:
   - Instead of blind edit → render → undo loops, pass `--sweep param=v1,v2,v3` on `destep`, `dejump`, `smooth`, `sharpen`, `straighten`, or `morph`.
   - `maskctl` runs all candidates in parallel in memory, saves them as previews without mutating the branch, and emits **one** annotated comparison PNG with metrics stamped on each tile.
   - Open that single image, choose the winner, and promote it in `< 5 ms`:
     ```sh
     maskctl commit-preview <preview_id> --verify --json
     ```
7. **Default Safety**: Editing label `L` ONLY modifies transitions between `0` (background) and `L` unless `--overwrite-labels` or `--overwrite-all` is passed. Set `maskctl lock --max-deviation-mm 2.0 --protect-label mandible` to guard untouched anatomy.
8. **Export**: `maskctl export edited.nii.gz --json` (atomic write + read-back verification, preserving affine and Caret XML label table). Extract surface meshes afterwards with `medsurface labelmap extract edited.nii.gz -o edited.stl`.

## Recipes for Common Requests

### 1. Delete visible stair-stepping ("delete any visible stair stepping")

```sh
# 1) Inspect terraces under grazing light and quantify them
maskctl render --mode raking --view overview --json
maskctl scan stairsteps --labels skull --axis z --json

# 2) Select the terraced region (e.g. cranial vault above z=340) and sweep sigma_axis
maskctl select vault --slab z 340 555 --label skull --json
maskctl destep -s vault --axis z --sweep sigma_axis=1.5,2.5,3.5 --json

# 3) Inspect the single sweep PNG under raking light, then commit the cleanest candidate
maskctl commit-preview <preview_id> --verify --json
```

Notes:
- `--protect-features` is ON by default (freezes high-curvature teeth, rims, and foramina); pass `--no-protect-features` only inside clean broad areas like the skull vault.
- Use `--axis auto` for multi-axis/fused scans or `--normal NX NY NZ` for tilted CT slice planes.
- Use `maskctl blend-seam --seam-box 0 0 0 615 461.5 461.5 --band-mm 8.0` (for bounded CBCT-inside-CT FOV seams) or `--axis-plane z 461.5 --axis-plane y 461.5` to remove scan-fusion registration steps with 4th-order curvature-preserving fairing (zero dome grooving) and zero edits outside the seam ribbon.
- Use `maskctl clean --heal-holes --max-hole-mm 4.0 --hole-axis x` to close small unintended thin-wall perforations (e.g., nasal septum, cribriform plate, orbital walls) along the wall's tangent plane without straightening the wall or bridging across airways.
- `--min-thickness-mm 1.4` prevents thinning fragile walls like the orbital floor.
- Use `--band z 320 380` to ramp smoothly from frozen (`<=320`) to fully faired (`>=380`).

### 2. Fix `>1` voxel contour jumps ("sometimes the voxels jump by more than 1, fix that")

```sh
# 1) Locate genuine >1-voxel jumps (surface-normal-aware: avoids shallow dome false positives)
maskctl scan jumps --labels skull --axis auto --json
# Or check a specific profile quantitatively without images:
maskctl profile --axis y --along z --at 307 --range 380 440 --side min --label skull --json

# 2) Repair via localized SDF ramping (or --mode strict-ramp for discrete Lipschitz-1 beveling)
maskctl dejump -s scan.jumps.1 --axis auto --mode strict-ramp --max-shift-mm 1.2 --verify --json

# 3) Confirm jump count dropped
maskctl scan jumps --within scan.jumps.1 --labels skull --axis auto --json
```

### 3. Make teeth sharper ("make the teeth sharper")

```sh
# 1) Isolate upper/lower teeth cleanly (even in a closed bite!)
maskctl render --labels teeth_upper --view orbit --mode smooth --json

# 2) Sweep SDF unsharp sharpening (crevice_boost deepens interdental valleys; ridge_boost sharpens cusps)
maskctl select t_up --label teeth_upper --json
maskctl sharpen -s t_up --crevice-boost 1.6 --ridge-boost 1.2 --sweep strength=0.8,1.5,2.2 --json
maskctl commit-preview <preview_id> --verify --json

# 3) Optional: deepen concave interdental embrasures further
maskctl sharpen -s t_up --mode crevices --radius-mm 1.2 --strength 1.4 --preview --json

# 4) Optional: carve crisp interdental grooves with V-groove chisel blades (label 3 skull is auto-protected!)
maskctl sculpt -l teeth_upper --stdin --verify --json <<'EOF'
[
  {"op":"chisel","action":"erase","points":[[305,130,150],[305,148,150]],"normal":[0,0,1],"depth":4.5,"angle_deg":45}
]
EOF
```

Tip: If the voxel spacing (`0.4 mm`) limits cusp sharpness, optionally supersample first with `maskctl resample --spacing-mm 0.2` (smooth multi-label SDF upsampling).

### 4. Straighten the nasal septum ("straighten the nasal septum")

```sh
# 1) Inspect the nasal cavity with a coronal filmstrip (voxel coords are printed on the rulers!)
maskctl slice --axis coronal --range 155 235 --count 9 --box 270 155 190 345 235 290 --grid --json

# 2) Estimate the whole-skull bilateral mid-sagittal symmetry plane
maskctl scan symmetry --labels skull --json

# 3) Select the nasal septum cavity between palate floor and ethmoid roof (`straighten`
#    automatically isolates the central septum cluster and ignores lateral turbinates!)
maskctl select septum --box 290 175 202 322 238 276 --label skull --json

# 4) Sweep straightening strength with a coronal slice preview!
maskctl straighten -s septum --symmetry-plane --mode shift --feather-mm 2.4 \
  --preview-slice coronal --sweep strength=0.5,0.8,1.0 --json
maskctl commit-preview <preview_id> --verify --json
```

Notes:
- `--mode shift` preserves the septum's exact natural wall thickness (unit-Jacobian 2D column shift) and feathers smoothly into roof/floor/posterior attachments while protecting lateral turbinates automatically.
- Avoid `--thin` if the septum has a thick bony spur, since excluding the spur core pins it as an attachment.
- Use `--mode rebuild --thickness-mm 1.0` if the septum has perforations or missing pieces that need reconstruction.
- Use `--axis-plane x 307` or `--plane-points X1 Y1 Z1 X2 Y2 Z2 X3 Y3 Z3` when aligning to a custom plane instead of the global symmetry plane.

### 5. Chain edits without double quantization (`pipeline`)

```sh
maskctl pipeline -s t_up --verify --json --steps '[
  {"op":"smooth","method":"taubin","sigma_mm":0.5,"iterations":2},
  {"op":"sharpen","strength":1.5,"crevice_boost":1.8,"ridge_boost":1.2}
]'
```

### 6. Custom ad-hoc Python/NumPy transforms (`exec`)

When a task needs bespoke math not covered by built-in operators, run Python directly inside `maskctl`'s transactional ROI sandbox (enforces claims, anatomy lock, label protection, `--preview`, `--verify`, undo, and 3-way swarm merges!):

```sh
maskctl exec -s septum --pad 8 --with-sdf --preview --json -- python3 -c '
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

## Antigravity `/swarm` Playbooks

### Mode A: Shared Workspace (`workspace: "inherit"` or shared `MASKCTL_WORKSPACE`)

1. **Coordinator** initializes, sets non-overlapping claims, and forks one branch per worker:
   ```sh
   maskctl init fused_cranio_overlap_first.nii.gz --json
   maskctl claim set vault  --owner w-vault  --box 100 80 340 500 610 565 --labels skull --json
   maskctl claim set teeth  --owner w-teeth  --labels teeth_upper,teeth_lower --json
   maskctl claim set septum --owner w-septum --box 265 130 185 350 265 305 --labels skull --json
   maskctl branch create vault  --claim vault  --owner w-vault  --json
   maskctl branch create teeth  --claim teeth  --owner w-teeth  --json
   maskctl branch create septum --claim septum --owner w-septum --json
   maskctl render --mode claims --view overview --json
   ```
2. **Each Worker** sets `MASKCTL_BRANCH=<name>` (or passes `-b <name>`) and works completely independently:
   - Reads, renders, sweeps, edits, and commits are lock-free across workers (only ref finalization holds `.lock` for ~1 ms).
   - Selections created without `--shared` stay isolated to each worker's branch.
   - Any attempt to edit outside the worker's claim is rejected with exit code `3` (`claim_violation` / `foreign_claim_violation`).
3. **Coordinator** monitors with `maskctl status --json` (and `maskctl render --mode branches --json`), then 3-way merges:
   ```sh
   maskctl merge vault  --json
   maskctl merge teeth  --json
   maskctl merge septum --json
   maskctl scan --reference 0 --out qa/ --json
   maskctl export edited.nii.gz --json
   ```
   If two workers touched the same voxels, `merge` exits `3` (`merge_conflict`), saves selection `merge.conflicts`, and lets the coordinator inspect (`maskctl slice --ortho -s merge.conflicts`) or resolve with `--strategy theirs|ours|union|label-priority`.

### Mode B: Isolated Clones (`workspace: "share"` / `"branch"`)

When each swarm worker has its own directory copy:
- Worker exports a compact sparse delta patch: `maskctl patch export -o teeth.maskpatch --json`
- Coordinator applies each worker's patch onto `main` with full 3-way conflict detection: `maskctl patch apply teeth.maskpatch --json`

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
