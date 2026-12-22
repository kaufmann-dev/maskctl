---
name: maskctl
description: Use the maskctl CLI to inspect, diagnose, and surgically edit binary and multi-label 3D volumes (.nii, .nii.gz, .nrrd, .mha) headlessly via pure-CPU 3D raycasts, annotated 2D slice filmstrips, parameter sweeps, continuous SDF operators, custom Python/NumPy ROI scripts, and parallel branches, claims, merges, and patches. Use when the user asks to inspect, clean, destep, dejump, blend fusion seams, heal thin-wall holes, sharpen ridges, straighten thin walls, sculpt, relabel, or edit 3D labelmaps in parallel with maskctl.
---

# maskctl

Operate the installed `maskctl` CLI on binary and multi-label 3D
volumes (`.nii`, `.nii.gz`, `.nrrd`, `.mha`). For exact `--sweep` parameter
names, `sculpt`/`pipeline`/`warp`/`exec` JSON schemas, all 11 render modes,
`scan` kinds, and full error recovery, read
[references/operators-and-schemas.md](references/operators-and-schemas.md).

## Mental Model & Conventions

- **Workspace**: `maskctl` stores revisions as a Git-like DAG of `32³`
  LZ4+BLAKE3 content-addressed chunks in `.maskwork/` (override with
  `-w/--workspace` or `MASKCTL_WORKSPACE`), with branch refs defaulting to
  `main` (override with `-b/--branch` or `MASKCTL_BRANCH`).
- **Scope**: `maskctl` inspects, diagnoses, and surgically edits discrete 3D
  labelmaps (`.nii`, `.nii.gz`, `.nrrd`, `.mha`) and exports them with
  preserved affine and Caret XML `LabelTable`, or as surface meshes. It does not read DICOM or
  perform rigid scan registration.
- **Always pass `--json`**: Every command prints a single-line JSON envelope on
  stdout (`{"ok":true,...}` or `{"ok":false,"error":{"code":...,"message":...}}`).
  Pass `--fields a,b.c` on verbose queries (`info`, `scan`, `log`, `status`) to
  keep responses compact.
- **Deterministic exit codes**:
  - `0` — success.
  - `1` — operational error (`workspace_not_found`, `not_found`,
    `branch_head_moved`, `stale_selection`, I/O).
  - `2` — usage, bad flag/JSON, or invalid input format.
  - `3` — rejected edit, claim/lock/connectivity/thin-wall violation,
    `no_change`, `grid_mismatch`, or merge/patch conflict (**nothing written**).
- **Default label protection**: Every editing operator runs with
  `WritePolicy::TargetOnly` — it ONLY flips transitions between `0`
  (background) and `target_label` (inferred as the dominant nonzero label in
  the selection if `-l/--label` is omitted). Other labels stay untouched unless
  `--overwrite-labels L1,L2` or `--overwrite-all` is passed.

## Core Visual-First Loop

Never edit blindly. Follow this loop:

1. **Initialize & orient**:
   ```sh
   maskctl init volume.nii.gz --json
   maskctl info --json
   ```
   Read `dimensions`, `spacing_mm`, `orientation` (`LPS`/`RAS`), and each
   label's `id`, `name`, `voxels`, and `bbox`.
2. **Quantify defects before editing**:
   ```sh
   maskctl scan --json
   maskctl scan jumps --labels shell --axis auto --json
   ```
   Omit `KIND` for a cached full-volume QA summary; pass `jumps`, `stairsteps`,
   `islands`, `cavities`, `thin`, `necks`, `openings`, `unwalled`, `spikes`, `contacts`,
   `symmetry`, or `asymmetry` to detect ranked clusters, auto-save selections `scan.KIND.1..N`,
   and get a ready-to-run `next` command.
3. **Choose the right visual or quantitative view**:
   - **Terraces & fusion seams**: `maskctl render --mode raking --view overview --json`
   - **Multi-label / isolated label**: `maskctl render --mode labels --view overview --json` or `--labels core --view orbit --mode smooth` (add `--hide`, `--ghost`, `--cut-plane AXIS POS +|-`, `--clip`, `--clip-box`, `--compare REV`, `--against REV`, `--auto`).
   - **Interior & direct voxel coordinates**:
     ```sh
     maskctl slice --axis coronal --range 155 235 --count 9 \
       --box 270 155 190 345 235 290 --grid --json
     ```
     2D slices draw **voxel coordinate rulers** along top/left margins — read
     `[x, y, z]` straight off the PNG without calling `pick`. Add
     `--ghost-adjacent` (cyan=`s-1`, magenta=`s+1`), `--overlay-jumps` (red
     `>1`-vox jumps), `--against REV` (green=added, red=removed,
     amber=relabeled), `--ortho --at-xyz X Y Z` (tri-planar crosshairs), or
     `--ascii` (zero-image text grid for `<= 120×120` crops).
   - **Source image under the labels**:
     ```sh
     maskctl image add scan scan.nii.gz --json
     maskctl slice --image scan --window 0 1500 --axis coronal --at 200 --json
     ```
     Accepts signed/float `.nii(.gz)`, `.nrrd`, `.mha`, and grid-shaped `.npy`;
     alignment comes from the affines. Purple = no data there, so never read it
     as "dark". Pass `--no-data VALUE` to `image add` if the file pads with a
     fixed value; only padding connected to the image border is dropped. The
     stored copy is kept out of git. `--compare REV` shows two revisions side by side.
   - **Look around inside a cavity**:
     `maskctl render --camera 140 90 60 --yaw 90 --pitch -10 --json` (yaw 0 =
     anterior, 90 = right; pitch 90 = superior), then `pick` on the result.
   - **Is it open or sealed?**
     ```sh
     maskctl path --from 120 80 60 --to 160 80 60 --box 100 60 40 180 100 80 --json
     ```
     Runs through background unless `--through LABELS` says otherwise. Returns
     `connected`, `radius_vox`, `narrowest_voxel`, and saves the way as
     selection `path.route`. `--connectivity 26` also finds corner-only leaks;
     `--block SEL` plugs a known opening and `--within SEL` limits the search.
     - It takes the *widest* way. `only_way: false` means another opening also
       connects the places; `null` means the narrowest point is not enclosed.
       Name the opening you mean with `--via X Y Z` (a voxel inside it,
       repeatable): the way must then cross it from one side to the other.
     - With `--box` and no connection, `leaves_box: true` means it is sealed
       only inside the box; a detour outside is possible.
     - `--image NAME --open-range LO HI` repeats the search in a reference image
       (values in the range are open) and returns it under `image`, so you can
       compare an opening's width with the source.
   - **Find small openings**: `maskctl scan openings --max-radius-mm R --box ... --image NAME --json`
     lists holes and leaks with the source values in and around each one. Decide
     case by case which are real; nothing is filled automatically.
   - **Keep it true**: save what later edits must not break, then re-test all of it
     with one command (exit 3 if anything fails):
     ```sh
     maskctl check add passage connected --from 20 60 60 --to 90 60 60 --via 55 60 60 --min-radius-mm 1.0
     maskctl check add wall separated --from 120 80 60 --to 160 80 60 --connectivity 26
     maskctl check add core-kept label-unchanged --labels core --since 0
     maskctl check add one-piece max-components --labels shell --max 1
     maskctl check add covered no-contact --a core --b 0
     maskctl check run --json
     ```
     `check run --against REV` also measures the earlier revision and lists the
     openings that got `narrower`; `scan openings --against REV` lists small ones
     that closed or opened, with or without a check.
     Read `warnings` when adding `connected` checks: they name checks that would
     still pass with the intended opening closed or pinched.
   - **Exact 3D pixel → voxel unprojection**: `maskctl pick <meta.json> U V [U V ...] --json`
     returns `voxel`, `adjacent_air`, `world_mm`, `label`, `label_name`,
     `face_normal`, and `smooth_normal`.
   - **Zero-image jump/step profile**: `maskctl profile --axis y --along z --at 307 --range 380 440 --side min --label shell --json`
     prints exact contour heights, `jumps_gt1`, and `max_step`.
4. **Target with named selections**:
   ```sh
   maskctl select upper --slab z 340 555 --label shell --json
   ```
   Supports `--box`, `--world-box`, `--sphere`, `--world-sphere`, `--slab`,
   `--halfspace`, `--label`, `--component X Y Z`, `--contact A B RAD`,
   `--from`, `--all`, `--rerun`; combinators `--mode replace|add|subtract|intersect`;
   filters `--surface DEPTH`, `--thin MAX_MM`, `--facing NX NY NZ DEG`,
   `--image NAME --intensity LO HI`, `--dilate N`, `--erode N`. Selections are branch-local unless `--shared` or
   named `region.*`.
5. **Tune with `--sweep` or `--preview`, then `commit-preview`**:
   - Avoid edit → render → undo loops. Pass `--sweep param=v1,v2,v3` (1–6
     numeric values) on `destep`, `blend-seam`, `dejump`, `smooth`, `sharpen`,
     `straighten`, or `morph`.
   - `maskctl` evaluates candidates without mutating the branch, saves each
     preview, and writes **one** annotated comparison PNG with `preview_id` and
     metrics per tile. Open that single image, pick the winner, and promote it
     in `< 5 ms`:
     ```sh
     maskctl commit-preview <preview_id> --verify --json
     ```
   - Use `--preview-slice coronal|axial|sagittal` when 2D slices show the
     change better than 3D raycasts (`straighten` automatically uses coronal).
   - Note: committing anything else on the branch invalidates pending previews
     (`branch_head_moved`, exit `1`).
   - Add `-m "why"` to any command that commits or previews; `log` shows it.
6. **Guard, verify, and export**:
   - Protect everything else globally with
     `maskctl lock --max-deviation-mm 2.0 --protect-label core --json`
     (clear with `maskctl lock --off --json`), and add per-edit
     `--keep-topology` or `--guard-min-thickness-mm` where needed.
   - `--keep-topology` skips every voxel change that would open or close a hole,
     split a piece, or join two, and reports the count as `held_back`. Use it
     when smoothing near thin walls or small openings. It does not protect an
     opening's *width*: pair it with `check add ... --min-radius-mm`.
   - Review what an edit changed with `maskctl diff A B --spots 24 --json` and
     open its `images`: each changed place before, after, and with its changes
     marked, deepest change first (selections `diff.spot.K`). It is built to
     expose side effects such as stray ridges and filled gaps. Places where
     only the outermost voxel layer changed come last; `not_shown` counts what
     was left out, so a clean sheet is not proof for those.
   - Verify with `maskctl diff 0 <head> --json` and
     `maskctl scan --reference 0 --out qa/ --json`.
   - Export atomically (preserving affine + Caret XML `LabelTable`):
     ```sh
     maskctl export edited.nii.gz --json
     ```
     For a surface, `maskctl mesh part.stl --labels 1,2 --json` merges the labels
     into one closed STL in RAS+ mm and leaves the volume unchanged. Compare
     `pieces`, `cavities`, and `through_holes` with what you expect. `--smooth
     auto` can leave slight steps on thin rims: look at them up close; `light`
     moves the surface least, `strong` suits noisy labels but wears down detail.
     Leave out labels that mark empty space.
     For your own scripts, `maskctl export part.npy --box X0 Y0 Z0 X1 Y1 Z1`
     writes a raw array indexed `[x, y, z]`; `origin_voxel` is its offset.
     `maskctl import part.npy --box X0 Y0 Z0 X1 Y1 Z1 -m "why" --json` commits
     the edited array as one revision, or refuses it as a whole. Do that on a
     test branch first (`branch create try`, then `-b try`), so `check run`,
     `diff`, and `render --compare` can judge it before `merge try`.

## Operator Selection Guide

| Task                                      | Command & key flags                                                                                               |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Remove slice stair-stepping               | `destep -s SEL --axis z\|y\|x\|auto` (or `--normal NX NY NZ`) `--sweep sigma_axis=1.5,2.5,3.5`                    |
| Blend scan-fusion registration seams/lips | `blend-seam --seam-box X0 Y0 Z0 X1 Y1 Z1 --band-mm 8.0` (or repeatable `--axis-plane AXIS COORD` / `--plane ...`) |
| Repair `>1`-voxel contour jumps           | `scan jumps` → `dejump -s scan.jumps.1 --axis auto --mode strict-ramp --max-shift-mm 1.2`                         |
| Heal small through-holes in thin plates   | `clean -s SEL --heal-holes --max-hole-mm 4.0 --hole-axis x\|y\|z`                                                 |
| Drop islands, fill cavities, fix pinches  | `clean -s SEL --drop-islands --min-voxels N --fill-cavities --despeckle 2 --fix-pinches`                          |
| Sharpen ridges & grooves                  | `sharpen -s SEL --crevice-boost 1.6 --ridge-boost 1.2 --sweep strength=0.8,1.5,2.2`; optional `--mode crevices`   |
| Straighten a thin curved wall             | `straighten -s SEL --symmetry-plane --mode shift --feather-mm 2.4 --sweep strength=0.5,0.8,1.0`                   |
| Volume-preserving smoothing               | `smooth -s SEL --method taubin\|gaussian\|mean-curvature\|median --sigma-mm 0.8 --iterations 3`                   |
| Exact 3D Euclidean morphology             | `morph -s SEL --op dilate\|erode\|open\|close --radius-mm 0.8`                                                    |
| Precision geometric carving / painting    | `sculpt -l LABEL --stdin` (or `--sphere`, `--bridge`, `--chisel`)                                                 |
| Smooth RBF warp or bilateral mirroring    | `warp -s SEL --stdin` (handles) or `warp -s SEL --mirror-symmetry --copy-side pos\|neg`                           |
| Chain SDF ops with single quantization    | `pipeline -s SEL --steps '[...]'`                                                                                 |
| Custom Python/NumPy math on padded ROI    | `exec -s SEL --pad 8 --with-sdf --preview -- python3 -c '...'`                                                    |
| Commit an array edited elsewhere          | `import FILE.npy --box X0 Y0 Z0 X1 Y1 Z1` (or a whole `.nii.gz`/`.nrrd`/`.mha`), `--labels L,...`, `--preview`    |
| Write labels as a printable surface       | `mesh OUT.stl --labels L,... --smooth auto\|light\|strong`, `--close-slits`, `--transform M.json`                 |
| Manage labels or split fused structures   | `labels list\|create\|rename\|merge\|delete\|relabel\|separate`                                                   |
| Supersample / change isotropic voxel grid | `resample --spacing-mm 0.2` (`--preview` checks resulting dimensions/voxels first)                                |
| Place named landmarks & export            | `landmark set NAME --at X Y Z`, `landmark measure`, `landmark export out.mrk.json`                                |

## Critical Gotchas (Read Before Editing)

- **`destep` feature & thickness protection**: `--protect-features` is ON by
  default (freezes tips, rims, small openings); pass `--no-protect-features`
  only inside broad, smooth zones. `--min-thickness-mm`
  (default `1.4`) strictly prevents inward erosion at or below the threshold.
  `--band AXIS FROZEN_VOX FULL_VOX` uses **voxel coordinates** (not physical
  mm).
- **`blend-seam` bounded vs unbounded planes**: For a partial-FOV scan fused
  inside a wider scan (a smaller scan inside a larger one), prefer `--seam-box` over infinite
  `--axis-plane`: it automatically derives
  finite interior faces so no blending stripe leaks past the FOV corners. Uses
  4th-order curvature-preserving Twicing fairing (no grooves on curved surfaces) and edits
  nothing outside `±band_mm`.
- **`straighten` + `--thin` trap**: Do NOT filter the selection with `--thin`
  when a wall has a thick bump — excluding the bump makes
  `straighten` treat it as a pinned external attachment! `straighten --mode shift`
  already isolates the central wall and ignores neighboring walls
  automatically. Switch to `--mode rebuild --thickness-mm 1.0` only when the
  wall has perforations or missing pieces.
- **`clean --heal-holes` axis**: Pass `--hole-axis` matching the wall normal
  (e.g., `x` for a wall facing left-right, `z` for a floor) so
  anisotropic pancake closing heals perforations along the wall's tangent plane
  without thickening the wall or bridging neighboring gaps.
- **`exec` does NOT auto-expand into air**: Built-in SDF operators (`destep`,
  `blend-seam`, `dejump`, `smooth`, `sharpen`, `straighten`, `morph`,
  `pipeline`) expand `active` into adjacent background air within `reach_vox`
  so label-filtered selections (`select --label shell`) can shift surfaces
  outward. **`exec` writes ONLY where `MASKCTL_ACTIVE == 1`**. If a Python
  script must grow or shift a label outward into air, use a spatial `--box` or
  `--dilate` the selection first. Arrays are C-order `(nx, ny, nz)` (`arr[x,y,z]`)
  and `sdf <= 0.0` is inside the target label.
- **`pipeline` `offset` sign**: Negative `delta_mm` **dilates**; positive
  `delta_mm` **erodes** (SDF is negative inside foreground).
- **`resample` breaks 3-way merges**: Changing grid dimensions makes branches
  unmergeable (`grid_mismatch`, exit `3`). Run `resample` on `main` before
  branching for parallel work, or after all merges finish.

## Parallel Work Playbooks

### Mode A: One Shared Workspace (same directory or `MASKCTL_WORKSPACE`)

1. **Coordinator** initializes, creates disjoint spatial/label claims, forks
   one branch per worker, and visually verifies the partition:
   ```sh
   maskctl init fused.nii.gz --json
   maskctl claim set upper --owner w-upper --box 100 80 340 500 610 565 --labels shell --json
   maskctl claim set core  --owner w-core  --labels core --json
   maskctl claim set plate --owner w-plate --box 265 130 185 350 265 305 --labels shell --json
   maskctl branch create upper --claim upper --owner w-upper --json
   maskctl branch create core  --claim core  --owner w-core  --json
   maskctl branch create plate --claim plate --owner w-plate --json
   maskctl render --mode claims --view overview --json
   ```
2. **Each Worker** sets `MASKCTL_BRANCH=<name>` (or passes `-b <name>`):
   - Reads, renders, sweeps, and commits are lock-free across workers (`.lock`
     is held only ~1 ms for ref finalization).
   - Non-shared selections stay branch-local; any edit outside the worker's
     claim or into another worker's exclusive claim fails with exit `3`
     (`claim_violation` / `foreign_claim_violation`).
3. **Coordinator** monitors via `maskctl status --json` and
   `maskctl render --mode branches --json`, then runs O(changed-chunks) exact
   3-way merges:
   ```sh
   maskctl merge upper --into main --json
   maskctl merge core  --into main --json
   maskctl merge plate --into main --json
   maskctl scan --reference 0 --out qa/ --json
   maskctl export edited.nii.gz --json
   ```
   On `merge_conflict` (exit `3`), inspect the auto-saved `merge.conflicts`
   selection (`maskctl slice --ortho -s merge.conflicts --grid --json`) and
   resolve with `--strategy theirs|ours|union|label-priority`.

### Mode B: Separate Copies of the Workspace

- Worker exports its sparse LZ4 delta:
  `maskctl patch export -o core.maskpatch --json`
- Coordinator applies onto `main` with 3-way conflict detection:
  `maskctl patch apply core.maskpatch --json` (supports `--dry-run` and
  `--strategy`).
