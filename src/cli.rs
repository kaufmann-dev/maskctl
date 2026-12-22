//! `clap` command-line front end with `--json`, `--fields`, `-b`/`MASKCTL_BRANCH`,
//! universal `--preview`/`--sweep`/`--verify`, and deterministic exit codes (`0/1/2/3`).

use std::io::{self, Read, Write};
use std::path::PathBuf;

use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use serde_json::{Map, Value, json};

use crate::analyze::path::{Endpoint, PathSpec};
use crate::api;
use crate::checks::Check;
use crate::codecs::ExportDtype;
use crate::error::{EXIT_OK, MaskctlError, Result};
use crate::geometry::VoxelBox;
use crate::mesh::{MeshParams, Smoothing};
use crate::ops::cleanup::{CleanParams, MorphOp};
use crate::ops::dejump::{DejumpMode, DejumpParams};
use crate::ops::destep::DestepParams;
use crate::ops::harness::{EditOptions, WritePolicy};
use crate::ops::pipeline::PipelineStep;
use crate::ops::sculpt::{SculptAction, SculptPrim, VoxelLists};
use crate::ops::seam::BlendSeamParams;
use crate::ops::sharpen::{SharpenMode, SharpenParams};
use crate::ops::smooth::{SmoothMethod, SmoothParams};
use crate::ops::straighten::{StraightenMode, StraightenParams, WarpHandle};
use crate::parallel::MergeStrategy;
use crate::render::camera::FreeCamera;
use crate::render::raycast::RenderMode;
use crate::selection::{IntensityFilter, SelectMode, SelectOp, SelectStep};
use crate::store::workspace::{DEFAULT_WORKSPACE_DIR, Workspace};

#[derive(Parser)]
#[command(
    name = "maskctl",
    version,
    about = "Headless CLI for LLM-driven inspection and volumetric editing of 3D labelmaps, with parallel branches"
)]
pub struct Cli {
    /// Workspace directory (default: .maskwork)
    #[arg(short = 'w', long, env = "MASKCTL_WORKSPACE", default_value = DEFAULT_WORKSPACE_DIR, global = true)]
    pub workspace: PathBuf,

    /// Branch to work on (default: refs/HEAD, initially main)
    #[arg(short = 'b', long, env = "MASKCTL_BRANCH", global = true)]
    pub branch: Option<String>,

    /// Emit compact JSON envelope on stdout
    #[arg(long, global = true)]
    pub json: bool,

    /// Print only these comma-separated dotted result keys (e.g. items.selection,items.next)
    #[arg(long, global = true)]
    pub fields: Option<String>,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Args, Clone, Debug)]
pub struct MessageArg {
    /// Why this edit is made; stored with the revision and shown by `log`
    #[arg(short = 'm', long)]
    pub message: Option<String>,
}

#[derive(Args, Clone, Debug)]
pub struct CommonEditArgs {
    #[command(flatten)]
    pub note: MessageArg,

    /// Target selection name
    #[arg(short = 's', long)]
    pub selection: Option<String>,

    /// Explicit voxel box: X0 Y0 Z0 X1 Y1 Z1
    #[arg(long, num_args = 6, value_names = ["X0", "Y0", "Z0", "X1", "Y1", "Z1"])]
    pub r#box: Option<Vec<u32>>,

    /// Target label ID or name (inferred from selection if omitted)
    #[arg(short = 'l', long)]
    pub label: Option<String>,

    /// Dry-run without committing: saves a preview candidate and renders original | preview | diff
    #[arg(long)]
    pub preview: bool,

    /// Automatically render a tight before/after comparison PNG alongside the commit
    #[arg(long)]
    pub verify: bool,

    /// Allow overwriting these comma-separated labels in addition to background/target
    #[arg(long)]
    pub overwrite_labels: Option<String>,

    /// Allow overwriting any label inside the active mask
    #[arg(long)]
    pub overwrite_all: bool,

    /// Skip every voxel change that would open or close a hole, split a piece, or join two, corner
    /// contacts included. Reports the number skipped as `held_back`; exact voxel lists are refused
    /// as a whole instead
    #[arg(long)]
    pub keep_topology: bool,

    /// Reject if the edit thins any foreground wall below this thickness (mm)
    #[arg(long)]
    pub guard_min_thickness_mm: Option<f64>,

    /// Use a 2D slice along AXIS (x|y|z|sagittal|coronal|axial) for preview/sweep/verify sheets
    #[arg(long)]
    pub preview_slice: Option<String>,
}

impl CommonEditArgs {
    fn to_box(&self) -> Result<Option<VoxelBox>> {
        parse_box(self.r#box.as_deref())
    }

    fn to_options(
        &self,
        ws: &Workspace,
        rev_geom: Option<&crate::geometry::VolumeGeometry>,
    ) -> Result<EditOptions> {
        let write_policy = if self.overwrite_all {
            WritePolicy::OverwriteAll
        } else if let Some(ref spec) = self.overwrite_labels {
            WritePolicy::OverwriteLabels(ws.resolve_label_list(spec)?)
        } else {
            WritePolicy::TargetOnly
        };
        let preview_slice_axis = match (&self.preview_slice, rev_geom) {
            (Some(ax), Some(g)) => Some(g.resolve_axis(ax)?),
            (Some(ax), None) => Some(match ax.to_ascii_lowercase().as_str() {
                "x" | "sagittal" => 0,
                "y" | "coronal" => 1,
                _ => 2,
            }),
            _ => None,
        };
        Ok(EditOptions {
            preview: self.preview,
            verify: self.verify,
            write_policy,
            keep_topology: self.keep_topology,
            min_thickness_guard_mm: self.guard_min_thickness_mm,
            verify_mode: RenderMode::Smooth,
            preview_slice_axis,
            render_only_labels: None,
            allow_no_change: false,
        })
    }
}

#[derive(Args, Clone, Debug)]
pub struct PathArgs {
    /// Start: voxel X Y Z, or a selection name
    #[arg(long, num_args = 1..=3, required = true, value_names = ["X|SELECTION", "Y", "Z"])]
    pub from: Vec<String>,
    /// End: voxel X Y Z, or a selection name
    #[arg(long, num_args = 1..=3, required = true, value_names = ["X|SELECTION", "Y", "Z"])]
    pub to: Vec<String>,
    /// Opening the way must cross from one side to the other: a voxel in it, or a selection.
    /// Repeat for several, in order
    #[arg(long, num_args = 1..=3, action = ArgAction::Append, value_names = ["X|SELECTION", "Y", "Z"])]
    pub via: Vec<String>,
    /// Labels the way may run through, comma-separated (0 = background)
    #[arg(long, default_value = "0")]
    pub through: String,
    /// Search only this voxel box: X0 Y0 Z0 X1 Y1 Z1 (much faster than the whole volume)
    #[arg(long, num_args = 6, value_names = ["X0", "Y0", "Z0", "X1", "Y1", "Z1"])]
    pub r#box: Option<Vec<u32>>,
    /// Stay inside this selection
    #[arg(long, value_name = "SELECTION")]
    pub within: Option<String>,
    /// Treat this selection as solid, e.g. to plug a known opening
    #[arg(long, value_name = "SELECTION")]
    pub block: Option<String>,
    /// Neighbors a step may take: 6 (faces) or 26 (also edges and corners)
    #[arg(long, value_parser = ["6", "26"], default_value = "6")]
    pub connectivity: String,
}

impl PathArgs {
    fn to_spec(&self, ws: &Workspace) -> Result<PathSpec> {
        Ok(PathSpec {
            from: parse_endpoint(&self.from)?,
            to: parse_endpoint(&self.to)?,
            via: parse_endpoints(&self.via)?,
            within: self.within.clone(),
            through: ws.resolve_label_list(&self.through)?,
            bbox: parse_box(self.r#box.as_deref())?,
            block: self.block.clone(),
            conn26: self.connectivity == "26",
        })
    }
}

fn parse_endpoint(v: &[String]) -> Result<Endpoint> {
    match v {
        [name] => Ok(Endpoint::Selection(name.clone())),
        [x, y, z] => {
            let n = |s: &String| {
                s.parse::<u32>().map_err(|_| {
                    MaskctlError::usage(format!("{s:?} is not a voxel index in X Y Z"))
                })
            };
            Ok(Endpoint::Voxel([n(x)?, n(y)?, n(z)?]))
        }
        _ => Err(MaskctlError::usage(
            "--from, --to and --via take X Y Z or one selection name",
        )),
    }
}

/// Split a flat list into places: a number starts X Y Z, anything else is a selection name.
fn parse_endpoints(mut v: &[String]) -> Result<Vec<Endpoint>> {
    let mut out = Vec::new();
    while let Some(first) = v.first() {
        let n = if first.parse::<u32>().is_ok() {
            3.min(v.len())
        } else {
            1
        };
        if n == 2 || (n == 1 && first.parse::<u32>().is_ok()) {
            return Err(MaskctlError::usage(
                "--via takes X Y Z or one selection name",
            ));
        }
        out.push(parse_endpoint(&v[..n])?);
        v = &v[n..];
    }
    Ok(out)
}

fn parse_box(v: Option<&[u32]>) -> Result<Option<VoxelBox>> {
    v.map(|v| VoxelBox::new([v[0], v[1], v[2]], [v[3], v[4], v[5]]))
        .transpose()
}

#[derive(Clone, Copy, ValueEnum)]
pub enum ExportDtypeArg {
    Auto,
    U8,
    U16,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum SmoothingArg {
    Auto,
    Light,
    Strong,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum MergeStrategyArg {
    Fail,
    Ours,
    Theirs,
    Union,
    LabelPriority,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum RenderModeArg {
    Smooth,
    Raking,
    Voxel,
    Labels,
    Selection,
    Diff,
    Jumps,
    Thickness,
    Leak,
    Claims,
    Branches,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum SelectModeArg {
    Replace,
    Add,
    Subtract,
    Intersect,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum DejumpModeArg {
    SdfRamp,
    StrictRamp,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum SmoothMethodArg {
    Taubin,
    Gaussian,
    MeanCurvature,
    Median,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum SharpenModeArg {
    Unsharp,
    Crevices,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum StraightenModeArg {
    Shift,
    Rebuild,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum MorphOpArg {
    Dilate,
    Erode,
    Open,
    Close,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum SculptActionArg {
    Paint,
    Erase,
    Relabel,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Import a NIfTI (.nii/.nii.gz), NRRD (.nrrd), or MetaImage (.mha) labelmap as revision 0
    Init {
        input: PathBuf,
        /// Optional JSON file mapping positive integer label IDs to names
        #[arg(long)]
        label_names: Option<PathBuf>,
        /// Replace an existing workspace
        #[arg(long)]
        force: bool,
    },

    /// Dimensions, spacing, orientation, and per-label counts/volumes/bboxes
    Info {
        #[arg(long)]
        rev: Option<u64>,
    },

    /// Workspace status: branch, HEAD, lock, active claims, and dirty-chunk overlaps
    Status,

    /// Revision history on the current branch (or --all revisions across all branches)
    Log {
        #[arg(long)]
        all: bool,
    },

    /// Move current branch head to its parent revision
    Undo,

    /// Re-apply the most recently undone revision on the current branch
    Redo,

    /// Point current branch head at any revision
    Checkout { rev: u64 },

    /// Compare two revisions (voxel deltas, Dice/IoU, max/p95 surface shift in mm)
    ///
    /// With --spots, also list the places that changed, farthest-moved surface first, save them as
    /// selections `diff.spot.K`, and draw each one before, after, and with its changes marked.
    /// Places where only the outermost layer of voxels changed come last. `not_shown` counts what
    /// was left out.
    Diff {
        rev_a: u64,
        rev_b: u64,
        #[arg(short = 'l', long)]
        label: Option<String>,
        /// Show the N most striking changed places
        #[arg(long, value_name = "N", num_args = 0..=1, default_missing_value = "12")]
        spots: Option<usize>,
        /// File for the --spots image
        #[arg(short, long, requires = "spots")]
        output: Option<PathBuf>,
    },

    /// Save the labels in a file as one revision (counterpart of `export`), or refuse the whole file
    ///
    /// Refused if the shape or affine does not match, a label is unknown, the lock or a claim is
    /// violated, or labels outside --labels change.
    Import {
        /// .npy integer array indexed [x, y, z], or .nii, .nii.gz, .nrrd, .mha on the workspace grid
        file: PathBuf,
        #[command(flatten)]
        note: MessageArg,
        /// Replace only this voxel box; an .npy file must have exactly its shape
        #[arg(long, num_args = 6, value_names = ["X0", "Y0", "Z0", "X1", "Y1", "Z1"])]
        r#box: Option<Vec<u32>>,
        /// Refuse the file if it changes any label but these
        #[arg(short = 'l', long)]
        labels: Option<String>,
        /// Save as a preview candidate instead of committing
        #[arg(long)]
        preview: bool,
        /// Refuse the file if it would open or close a hole, split a piece, or join two
        #[arg(long)]
        keep_topology: bool,
    },

    /// Atomically export a revision to .nii, .nii.gz (with Caret XML), .nrrd, or .mha
    Export {
        /// .nii, .nii.gz, .nrrd, .mha, or .npy (array indexed [x, y, z], no affine)
        output: PathBuf,
        /// Export only this voxel box (.npy only): X0 Y0 Z0 X1 Y1 Z1
        #[arg(long, num_args = 6, value_names = ["X0", "Y0", "Z0", "X1", "Y1", "Z1"])]
        r#box: Option<Vec<u32>>,
        #[arg(long)]
        rev: Option<u64>,
        #[arg(long, value_enum, default_value_t = ExportDtypeArg::Auto)]
        dtype: ExportDtypeArg,
        #[arg(long)]
        strip_metadata: bool,
    },

    /// Write labels as one smooth, closed .stl surface in RAS+ mm; the labels themselves stay unchanged
    Mesh {
        /// Binary .stl file
        output: PathBuf,
        /// Comma-separated IDs or names that become one surface (default: the only label there is)
        #[arg(long)]
        labels: Option<String>,
        /// auto keeps small detail and smooths broad surfaces; strong is for noisy labels
        #[arg(long, value_enum, default_value_t = SmoothingArg::Auto)]
        smooth: SmoothingArg,
        /// Surface error allowed when removing triangles; 0 keeps them all (default: 0.05 voxel)
        #[arg(long)]
        max_error_mm: Option<f64>,
        /// Fill pinholes and slits up to about one by two voxels that run right through; larger gaps stay
        #[arg(long)]
        close_slits: bool,
        /// JSON file with a 4x4 matrix (array of rows) applied to the RAS+ mm coordinates
        #[arg(long)]
        transform: Option<PathBuf>,
        #[arg(long)]
        rev: Option<u64>,
    },

    /// Manage branches for parallel editing
    Branch {
        #[command(subcommand)]
        action: BranchCmd,
    },

    /// Manage spatial and label claims (leases) so that parallel workers do not overlap
    Claim {
        #[command(subcommand)]
        action: ClaimCmd,
    },

    /// Exact O(changed-chunks) voxel-level 3-way merge of a worker branch
    Merge {
        source: String,
        #[command(flatten)]
        note: MessageArg,
        #[arg(long, default_value = "main")]
        into: String,
        #[arg(long, value_enum, default_value_t = MergeStrategyArg::Fail)]
        strategy: MergeStrategyArg,
        #[arg(long)]
        dry_run: bool,
    },

    /// Export or apply portable LZ4 sparse delta `.maskpatch` files between separate copies of a workspace
    Patch {
        #[command(subcommand)]
        action: PatchCmd,
    },

    /// Headless pure-CPU 3D raycast renders (11 modes) + pickable sidecar JSON
    Render {
        #[arg(long, value_enum, default_value_t = RenderModeArg::Smooth)]
        mode: RenderModeArg,
        /// overview (6 axis views, the default) | orbit (3x3) | view (single; implied by --camera)
        #[arg(long)]
        view: Option<String>,
        #[arg(short = 's', long)]
        selection: Option<String>,
        #[arg(long, num_args = 3, allow_hyphen_values = true)]
        target: Option<Vec<f64>>,
        #[arg(long, num_args = 3, allow_hyphen_values = true)]
        world_target: Option<Vec<f64>>,
        #[arg(long, allow_hyphen_values = true)]
        azimuth: Option<f64>,
        #[arg(long, allow_hyphen_values = true)]
        elevation: Option<f64>,
        #[arg(long)]
        radius: Option<f64>,
        #[arg(long, default_value_t = 384)]
        size: u32,
        /// Render only these comma-separated label IDs/names
        #[arg(long)]
        labels: Option<String>,
        /// Hide these comma-separated label IDs/names
        #[arg(long)]
        hide: Option<String>,
        /// Render these comma-separated labels semi-transparently
        #[arg(long)]
        ghost: Option<String>,
        /// Spherical cutaway radius (mm) around target
        #[arg(long)]
        clip: Option<f64>,
        /// Box cutaway in voxel coords: X0 Y0 Z0 X1 Y1 Z1
        #[arg(long, num_args = 6)]
        clip_box: Option<Vec<u32>>,
        /// Half-space cutaway: AXIS POS (+|-) e.g. `--cut-plane x 307 +`
        #[arg(long, num_args = 3, allow_hyphen_values = true)]
        cut_plane: Option<Vec<String>>,
        /// Show REV side-by-side (left) with current revision (right)
        #[arg(long)]
        compare: Option<u64>,
        /// Reference revision for --mode diff
        #[arg(long)]
        against: Option<u64>,
        /// Automatically pick an unobstructed view seeing the target/selection
        #[arg(long)]
        auto: bool,
        #[arg(long)]
        perspective: bool,
        /// Put the camera at voxel X Y Z (perspective), e.g. inside a cavity; aim with --yaw/--pitch
        #[arg(long, num_args = 3, value_names = ["X", "Y", "Z"], allow_hyphen_values = true,
              conflicts_with_all = ["target", "world_target", "azimuth", "elevation", "radius", "auto", "perspective"])]
        camera: Option<Vec<f64>>,
        /// Degrees: 0 looks anterior (+Y), 90 right (+X), 180 posterior, -90 left
        #[arg(
            long,
            requires = "camera",
            default_value_t = 0.0,
            allow_hyphen_values = true
        )]
        yaw: f64,
        /// Degrees: 90 looks straight superior (+Z), -90 inferior
        #[arg(
            long,
            requires = "camera",
            default_value_t = 0.0,
            allow_hyphen_values = true
        )]
        pitch: f64,
        /// Vertical field of view in degrees
        #[arg(long, requires = "camera", default_value_t = 70.0)]
        fov: f64,
        #[arg(long)]
        ticks: bool,
        #[arg(long)]
        rev: Option<u64>,
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },

    /// Self-describing 2D slice, multi-slice filmstrip, tri-planar --ortho, or --ascii view
    Slice {
        /// x|y|z|sagittal|coronal|axial
        #[arg(long)]
        axis: Option<String>,
        #[arg(long)]
        at: Option<u32>,
        #[arg(long, allow_hyphen_values = true)]
        at_mm: Option<f64>,
        /// Multi-slice range: LO HI
        #[arg(long, num_args = 2)]
        range: Option<Vec<u32>>,
        #[arg(long)]
        step: Option<u32>,
        /// Number of slices across --range or selection (e.g. 9 for a 3x3 filmstrip)
        #[arg(long)]
        count: Option<usize>,
        /// Tri-planar Axial + Coronal + Sagittal view with crosshairs
        #[arg(long)]
        ortho: bool,
        /// Crosshair center X Y Z for --ortho
        #[arg(long, num_args = 3)]
        at_xyz: Option<Vec<u32>>,
        #[arg(short = 's', long)]
        selection: Option<String>,
        #[arg(long, num_args = 6)]
        r#box: Option<Vec<u32>>,
        #[arg(long)]
        labels: Option<String>,
        #[arg(long)]
        hide: Option<String>,
        #[arg(long, default_value_t = 384)]
        size: u32,
        /// Draw voxel gridlines when zoomed in
        #[arg(long)]
        grid: bool,
        /// Tint slice-1 (cyan) and slice+1 (magenta) boundaries to expose >1 voxel jumps
        #[arg(long)]
        ghost_adjacent: bool,
        /// Highlight voxels jumping >1 voxel between adjacent slices in bright red
        #[arg(long)]
        overlay_jumps: bool,
        /// Show diff (green=added, red=removed, amber=relabeled) against REV
        #[arg(long)]
        against: Option<u64>,
        /// Show REV next to the current revision for every slice
        #[arg(long, value_name = "REV", conflicts_with = "ascii")]
        compare: Option<u64>,
        /// Draw this reference image in grey under label outlines (see `image add`)
        #[arg(long, conflicts_with = "ascii")]
        image: Option<String>,
        /// Image values shown as black and white (default: the image's full range)
        #[arg(long, num_args = 2, value_names = ["LO", "HI"], allow_hyphen_values = true, requires = "image")]
        window: Option<Vec<f32>>,
        /// Emit compact ASCII character grid directly on stdout (crops <= 120x120)
        #[arg(long)]
        ascii: bool,
        #[arg(long)]
        rev: Option<u64>,
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },

    /// Map image pixels U V [U V ...] from any render or slice sidecar back to exact voxel/mm coords
    Pick {
        meta: PathBuf,
        #[arg(required = true)]
        coords: Vec<f64>,
    },

    /// Print exact 1D boundary height curve and adjacent step deltas (zero-image jump check)
    Profile {
        /// Height axis to measure (x|y|z)
        #[arg(long)]
        axis: String,
        /// Axis to traverse along (x|y|z)
        #[arg(long)]
        along: String,
        /// Fixed index on the third axis
        #[arg(long)]
        at: u32,
        #[arg(long, num_args = 2)]
        range: Option<Vec<u32>>,
        /// Measure min or max surface edge
        #[arg(long, default_value = "max")]
        side: String,
        #[arg(short = 'l', long)]
        label: Option<String>,
        #[arg(long)]
        rev: Option<u64>,
    },

    /// Inspect counts, bbox, centroid, and label breakdown of a named selection
    Query {
        name: String,
        #[arg(long)]
        voxels: bool,
        #[arg(long, default_value_t = 200)]
        limit: usize,
        #[arg(long)]
        rev: Option<u64>,
    },

    /// Create or update a named voxel selection (branch-local unless --shared or `region.*`)
    Select {
        name: String,
        #[arg(long, num_args = 6)]
        r#box: Option<Vec<u32>>,
        #[arg(long, num_args = 6, allow_hyphen_values = true)]
        world_box: Option<Vec<f64>>,
        #[arg(long, num_args = 4, allow_hyphen_values = true)]
        sphere: Option<Vec<f64>>,
        #[arg(long, num_args = 4, allow_hyphen_values = true)]
        world_sphere: Option<Vec<f64>>,
        /// Slab along AXIS LO HI (e.g. `--slab z 350 552`)
        #[arg(long, num_args = 3)]
        slab: Option<Vec<String>>,
        /// Halfspace: OX OY OZ NX NY NZ
        #[arg(long, num_args = 6, allow_hyphen_values = true)]
        halfspace: Option<Vec<f64>>,
        /// Comma-separated label IDs/names
        #[arg(short = 'l', long)]
        label: Option<String>,
        /// Connected component containing seed voxel X Y Z
        #[arg(long, num_args = 3)]
        component: Option<Vec<u32>>,
        /// Contact band between two labels: LABEL_A LABEL_B RADIUS_VOX
        #[arg(long, num_args = 3)]
        contact: Option<Vec<String>>,
        /// Copy from another selection
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        rerun: bool,
        #[arg(long, value_enum, default_value_t = SelectModeArg::Replace)]
        mode: SelectModeArg,
        /// Keep only surface voxels within DEPTH voxels of a label boundary
        #[arg(long)]
        surface: Option<u32>,
        /// Keep only walls thinner than MAX_MM (e.g. `--thin 3.2`)
        #[arg(long)]
        thin: Option<f64>,
        /// Keep only surface voxels whose outward normal is within DEG of NX NY NZ
        #[arg(long, num_args = 4, allow_hyphen_values = true)]
        facing: Option<Vec<f64>>,
        /// Keep only voxels whose value in --image lies in LO..=HI (alone: searches the whole volume)
        #[arg(long, num_args = 2, value_names = ["LO", "HI"], allow_hyphen_values = true, requires = "image")]
        intensity: Option<Vec<f32>>,
        /// Reference image used by --intensity
        #[arg(long, requires = "intensity")]
        image: Option<String>,
        #[arg(long, default_value_t = 0)]
        dilate: u32,
        #[arg(long, default_value_t = 0)]
        erode: u32,
        /// Store in shared selections (visible to all branches)
        #[arg(long)]
        shared: bool,
    },

    /// List named selections on this branch and in shared regions
    Selections,

    /// Unified diagnostics: omit KIND for full cached QA report (with optional --out qa/),
    /// or pass jumps | stairsteps | islands | cavities | thin | necks | openings | unwalled | spikes | contacts | symmetry | asymmetry
    Scan {
        kind: Option<String>,
        #[arg(long)]
        within: Option<String>,
        #[arg(long, num_args = 6)]
        r#box: Option<Vec<u32>>,
        #[arg(short = 'l', long)]
        labels: Option<String>,
        /// jumps: auto|x|y|z (default auto); stairsteps: x|y|z (default z)
        #[arg(long)]
        axis: Option<String>,
        #[arg(long, default_value_t = 1.5)]
        min_jump: f32,
        #[arg(long, default_value_t = 6.5)]
        max_jump: f32,
        #[arg(long, default_value_t = 3)]
        min_run: usize,
        #[arg(long, default_value_t = 2.0)]
        min_mm: f64,
        /// necks: report pieces that a cut of at most this area would free (default 6 voxel faces)
        #[arg(long)]
        max_area_mm2: Option<f64>,
        /// openings: widest opening reported, as `radius_mm` in `path` (default 2 voxels)
        #[arg(long)]
        max_radius_mm: Option<f64>,
        /// openings: also report this reference image's values in, beside, and around each opening;
        /// unwalled: the image to compare with
        #[arg(long, value_name = "NAME")]
        image: Option<String>,
        /// openings: list only openings that closed or opened since this revision, widest first
        #[arg(long, value_name = "REV")]
        against: Option<u64>,
        /// unwalled: image values of the first material (inclusive); lists where it touches the second
        /// with no label between them
        #[arg(long, num_args = 2, value_names = ["LO", "HI"], allow_hyphen_values = true)]
        range_a: Option<Vec<f32>>,
        /// unwalled: image values of the second material
        #[arg(long, num_args = 2, value_names = ["LO", "HI"], allow_hyphen_values = true)]
        range_b: Option<Vec<f32>>,
        /// unwalled: ignore parts of a material thinner than this, such as linings (default 3 voxels)
        #[arg(long)]
        min_thickness_mm: Option<f64>,
        /// islands: largest size counted as debris; necks: smallest piece reported (default 100)
        #[arg(long)]
        min_voxels: Option<u64>,
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long)]
        reference: Option<u64>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        rev: Option<u64>,
    },

    /// Test whether two places are connected, how wide the way is, and where it is narrowest
    ///
    /// Reports `radius_vox`/`radius_mm` of the widest route: the distance from its narrowest voxel
    /// to the nearest solid voxel, center to center (a one-voxel-wide opening has radius 1).
    /// The route is saved as selection `path.route`.
    Path {
        #[command(flatten)]
        route: PathArgs,
        /// Also run the search in this reference image and report it under `image`
        #[arg(long, value_name = "NAME", requires = "open_range")]
        image: Option<String>,
        /// Image values that count as open
        #[arg(long, num_args = 2, value_names = ["LO", "HI"], requires = "image", allow_negative_numbers = true)]
        open_range: Option<Vec<f32>>,
        #[arg(long)]
        rev: Option<u64>,
    },

    /// Save facts that must stay true and re-test them after edits (`run` exits 3 on any failure)
    Check {
        #[command(subcommand)]
        action: CheckCmd,
    },

    /// Show, set, or clear the workspace edit lock (max surface deviation + protected labels/selections)
    Lock {
        /// Largest allowed surface shift vs. the reference revision; needed to set a lock
        #[arg(long)]
        max_deviation_mm: Option<f64>,
        #[arg(long)]
        reference: Option<u64>,
        #[arg(long = "protect-label")]
        protect_labels: Vec<String>,
        #[arg(long = "protect-selection")]
        protect_selections: Vec<String>,
        #[arg(long)]
        off: bool,
    },

    /// Reference images: grey-value volumes aligned to the labelmap by their affines
    Image {
        #[command(subcommand)]
        action: ImageCmd,
    },

    /// Named landmarks (set, list, rm, measure, 3D Slicer .mrk.json export)
    Landmark {
        #[command(subcommand)]
        action: LandmarkCmd,
    },

    /// Remove slice stair-step terraces using feature-preserving, thickness-safe anisotropic SDF fairing
    Destep {
        #[command(flatten)]
        edit: CommonEditArgs,
        /// Stepping axis: z | y | x | auto (multi-axis balanced fairing for tilted/fused scans)
        #[arg(long, default_value = "z")]
        axis: String,
        /// Arbitrary tilted slice normal in voxel space: NX NY NZ (overrides --axis)
        #[arg(long, num_args = 3, allow_hyphen_values = true)]
        normal: Option<Vec<f32>>,
        #[arg(long, default_value_t = 2.0)]
        sigma_axis: f32,
        #[arg(long, default_value_t = 0.75)]
        sigma_ortho: f32,
        #[arg(long, default_value_t = 2)]
        iterations: usize,
        #[arg(long, default_value_t = 1.0)]
        max_shift_mm: f32,
        #[arg(long)]
        no_protect_features: bool,
        #[arg(long, default_value_t = 0.45)]
        curvature_limit: f32,
        #[arg(long, default_value_t = 1.4)]
        min_thickness_mm: f32,
        #[arg(long, default_value_t = 4.0)]
        feather_vox: f32,
        /// Linear band ramp: AXIS FROZEN_VOX FULL_VOX
        #[arg(long, num_args = 3)]
        band: Option<Vec<String>>,
        /// Parallel visual sweep, e.g. `--sweep sigma_axis=1.5,2.5,3.5`
        #[arg(long)]
        sweep: Option<String>,
    },

    /// Seamlessly blend registration steps/lips across one or more 3D scan-fusion seam planes
    BlendSeam {
        #[command(flatten)]
        edit: CommonEditArgs,
        /// Axis-aligned seam plane: AXIS COORD (repeatable, e.g. `--axis-plane z 459 --axis-plane y 462`)
        #[arg(long = "axis-plane", num_args = 2, action = clap::ArgAction::Append)]
        axis_planes: Vec<String>,
        /// Arbitrary seam plane: OX OY OZ NX NY NZ (repeatable)
        #[arg(long = "plane", num_args = 6, allow_hyphen_values = true, action = clap::ArgAction::Append)]
        planes: Vec<f64>,
        /// Bounded inner-scan FOV box: X0 Y0 Z0 X1 Y1 Z1 (auto-derives finite interior seam faces, e.g. a smaller scan inside a larger one)
        #[arg(long = "seam-box", num_args = 6)]
        seam_box: Option<Vec<f64>>,
        #[arg(long, default_value_t = 6.0)]
        band_mm: f32,
        #[arg(long, default_value_t = 3.5)]
        sigma_normal_mm: f32,
        #[arg(long, default_value_t = 1.0)]
        sigma_tangent_mm: f32,
        #[arg(long, default_value_t = 1)]
        iterations: usize,
        #[arg(long, default_value_t = 1.8)]
        max_shift_mm: f32,
        #[arg(long, default_value_t = 1.2)]
        min_thickness_mm: f32,
        #[arg(long, default_value_t = 4.0)]
        feather_vox: f32,
        /// Parallel visual sweep, e.g. `--sweep sigma_normal=2.0,3.5,5.0`
        #[arg(long)]
        sweep: Option<String>,
    },

    /// Fix >1 voxel contour jumps via localized SDF ramping and optional strict Lipschitz-1 beveling
    Dejump {
        #[command(flatten)]
        edit: CommonEditArgs,
        /// auto (surface-normal-aware) | x | y | z
        #[arg(long, default_value = "auto")]
        axis: String,
        #[arg(long, default_value_t = 1)]
        max_step: u32,
        #[arg(long, default_value_t = 6.5)]
        max_fixable_jump: f32,
        #[arg(long, default_value_t = 1.2)]
        max_shift_mm: f32,
        #[arg(long, default_value_t = 4)]
        passes: usize,
        #[arg(long, default_value_t = 2.5)]
        window_vox: f32,
        #[arg(long, default_value_t = 1.0)]
        min_thickness_mm: f32,
        #[arg(long, default_value_t = 3.0)]
        feather_vox: f32,
        #[arg(long, value_enum, default_value_t = DejumpModeArg::SdfRamp)]
        mode: DejumpModeArg,
        /// Parallel visual sweep, e.g. `--sweep max_shift=0.8,1.2,1.8`
        #[arg(long)]
        sweep: Option<String>,
    },

    /// Volume-preserving SDF smoothing (taubin, gaussian, mean-curvature, median)
    Smooth {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(long, value_enum, default_value_t = SmoothMethodArg::Taubin)]
        method: SmoothMethodArg,
        #[arg(long, default_value_t = 0.8)]
        sigma_mm: f32,
        #[arg(long, default_value_t = 3)]
        iterations: usize,
        #[arg(long, default_value_t = 1.0)]
        max_shift_mm: f32,
        #[arg(long, default_value_t = 1.0)]
        min_thickness_mm: f32,
        #[arg(long, default_value_t = 3.0)]
        feather_vox: f32,
        #[arg(long)]
        sweep: Option<String>,
    },

    /// Sharpen ridges, tips, and grooves via SDF unsharp masking or crevice deepening
    Sharpen {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(long, value_enum, default_value_t = SharpenModeArg::Unsharp)]
        mode: SharpenModeArg,
        #[arg(long, default_value_t = 1.2)]
        radius_mm: f32,
        #[arg(long, default_value_t = 1.4)]
        strength: f32,
        #[arg(long, default_value_t = 1.4)]
        crevice_boost: f32,
        #[arg(long, default_value_t = 1.0)]
        ridge_boost: f32,
        #[arg(long, default_value_t = 0.8)]
        max_shift_mm: f32,
        #[arg(long, default_value_t = 0.8)]
        min_thickness_mm: f32,
        #[arg(long, default_value_t = 2.0)]
        feather_vox: f32,
        /// Parallel visual sweep, e.g. `--sweep strength=0.8,1.5,2.2`
        #[arg(long)]
        sweep: Option<String>,
    },

    /// Straighten thin curved walls onto a target plane while preserving thickness & attachments
    Straighten {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(long, value_enum, default_value_t = StraightenModeArg::Shift)]
        mode: StraightenModeArg,
        #[arg(long, default_value_t = 1.0)]
        strength: f32,
        #[arg(long, default_value_t = 2.0)]
        feather_mm: f32,
        #[arg(long, default_value_t = 1.2)]
        thickness_mm: f32,
        #[arg(long, default_value_t = 6.0)]
        search_band_mm: f32,
        /// Exact axis-aligned plane: AXIS COORD (e.g. `--axis-plane x 307`)
        #[arg(long, num_args = 2)]
        axis_plane: Option<Vec<String>>,
        /// Custom plane origin + normal: OX OY OZ NX NY NZ
        #[arg(long, num_args = 6, allow_hyphen_values = true)]
        plane: Option<Vec<f64>>,
        /// Plane through 3 anchor points: X1 Y1 Z1 X2 Y2 Z2 X3 Y3 Z3
        #[arg(long, num_args = 9, allow_hyphen_values = true)]
        plane_points: Option<Vec<f64>>,
        /// Align to the whole-volume left-right symmetry plane
        #[arg(long)]
        symmetry_plane: bool,
        /// Parallel visual sweep, e.g. `--sweep strength=0.6,0.85,1.0`
        #[arg(long)]
        sweep: Option<String>,
    },

    /// Smooth Wendland RBF control-point warp (JSON handles) or bilateral symmetry mirror
    Warp {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(short = 'f', long)]
        file: Option<PathBuf>,
        #[arg(long)]
        stdin: bool,
        #[arg(long)]
        mirror_symmetry: bool,
        /// Which side to copy from when --mirror-symmetry is set: pos | neg
        #[arg(long, default_value = "pos")]
        copy_side: String,
        #[arg(long, default_value_t = 2.0)]
        blend_vox: f64,
    },

    /// Precision geometric sculpting & carving (JSON batch or direct --sphere/--bridge/--chisel)
    Sculpt {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(short = 'f', long)]
        file: Option<PathBuf>,
        #[arg(long)]
        stdin: bool,
        #[arg(long, value_enum, default_value_t = SculptActionArg::Erase)]
        action: SculptActionArg,
        /// Single sphere: CX CY CZ R
        #[arg(long, num_args = 4, allow_hyphen_values = true)]
        sphere: Option<Vec<f64>>,
        /// Single capsule/bridge: X0 Y0 Z0 X1 Y1 Z1 R
        #[arg(long, num_args = 7, allow_hyphen_values = true)]
        bridge: Option<Vec<f64>>,
        /// Single V-groove chisel: X0 Y0 Z0 X1 Y1 Z1 NX NY NZ DEPTH ANGLE_DEG
        #[arg(long, num_args = 11, allow_hyphen_values = true)]
        chisel: Option<Vec<f64>>,
        /// Exact voxels to set to --label: integer N×3 .npy of voxel X Y Z.
        /// If any voxel cannot be written, nothing is
        #[arg(long, value_name = "FILE.npy", conflicts_with_all = ["file", "stdin", "sphere", "bridge", "chisel", "action"])]
        paint_voxels: Option<PathBuf>,
        /// Exact voxels to clear (same format and rules; may be combined with --paint-voxels)
        #[arg(long, value_name = "FILE.npy", conflicts_with_all = ["file", "stdin", "sphere", "bridge", "chisel", "action"])]
        erase_voxels: Option<PathBuf>,
    },

    /// Unified topological cleanup: drop islands, fill cavities, heal thin-wall holes, despeckle, fix pinches
    Clean {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(long)]
        drop_islands: bool,
        #[arg(long)]
        min_voxels: Option<u64>,
        #[arg(long)]
        min_mm3: Option<f64>,
        #[arg(long)]
        keep_largest: Option<usize>,
        #[arg(long)]
        fill_cavities: bool,
        #[arg(long)]
        max_cavity_voxels: Option<u64>,
        /// Heal small through-holes in thin plates via anisotropic pancake closing (preserves curvature!)
        #[arg(long)]
        heal_holes: bool,
        #[arg(long, default_value_t = 4.0)]
        max_hole_mm: f32,
        /// Normal axis of the perforated thin wall: x | y | z | sagittal | coronal | axial
        #[arg(long)]
        hole_axis: Option<String>,
        #[arg(long, default_value_t = 0)]
        despeckle: usize,
        #[arg(long)]
        fix_pinches: bool,
    },

    /// Exact 3D Euclidean morphology (dilate, erode, open, close) via separable EDT
    Morph {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(long, value_enum)]
        op: MorphOpArg,
        #[arg(long)]
        radius_mm: Option<f32>,
        #[arg(long)]
        radius_vox: Option<f32>,
        #[arg(long)]
        sweep: Option<String>,
    },

    /// Multi-label table CRUD and seeded geodesic separation
    Labels {
        #[command(subcommand)]
        action: LabelsCmd,
    },

    /// Smooth multi-label SDF resampling to a new isotropic spacing (mm)
    Resample {
        #[command(flatten)]
        note: MessageArg,
        #[arg(long)]
        spacing_mm: f64,
        #[arg(long)]
        preview: bool,
    },

    /// Quantization-free multi-step continuous SDF pipeline (JSON array of steps)
    Pipeline {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(long)]
        steps: Option<String>,
        #[arg(short = 'f', long)]
        file: Option<PathBuf>,
        #[arg(long)]
        stdin: bool,
    },

    /// Run any custom command/script (e.g. python3) on a cropped padded ROI `.npy` (and optional `--with-sdf`)
    Exec {
        #[command(flatten)]
        edit: CommonEditArgs,
        #[arg(long, default_value_t = 6)]
        pad: u32,
        /// Also export `MASKCTL_SDF_IN` (float32 SDF) and accept `MASKCTL_SDF_OUT`
        #[arg(long)]
        with_sdf: bool,
        /// Also export this reference image as `MASKCTL_IMAGE_IN` (float32, NaN = no data) and
        /// `MASKCTL_IMAGE_COVERED` (uint8)
        #[arg(long)]
        image: Option<String>,
        /// Command and arguments after `--`
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },

    /// Promote a previously generated `--preview` or `--sweep` candidate directly to a commit
    CommitPreview {
        preview_id: String,
        #[command(flatten)]
        note: MessageArg,
        #[arg(long)]
        verify: bool,
    },
}

impl Commands {
    /// The `-m` text of a committing command.
    fn message(&self) -> Option<&str> {
        let note = match self {
            Self::Destep { edit, .. }
            | Self::BlendSeam { edit, .. }
            | Self::Dejump { edit, .. }
            | Self::Smooth { edit, .. }
            | Self::Sharpen { edit, .. }
            | Self::Straighten { edit, .. }
            | Self::Warp { edit, .. }
            | Self::Sculpt { edit, .. }
            | Self::Clean { edit, .. }
            | Self::Morph { edit, .. }
            | Self::Pipeline { edit, .. }
            | Self::Exec { edit, .. } => &edit.note,
            Self::CommitPreview { note, .. }
            | Self::Import { note, .. }
            | Self::Merge { note, .. }
            | Self::Resample { note, .. }
            | Self::Patch {
                action: PatchCmd::Apply { note, .. },
            }
            | Self::Labels {
                action:
                    LabelsCmd::Merge { note, .. }
                    | LabelsCmd::Delete { note, .. }
                    | LabelsCmd::Relabel { note, .. }
                    | LabelsCmd::Separate { note, .. },
            } => note,
            _ => return None,
        };
        note.message.as_deref()
    }
}

#[derive(Subcommand)]
pub enum BranchCmd {
    Create {
        name: String,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        owner: Option<String>,
        #[arg(long)]
        claim: Option<String>,
    },
    List,
    Switch {
        name: String,
    },
    Delete {
        name: String,
    },
}

#[derive(Subcommand)]
pub enum ClaimCmd {
    Set {
        name: String,
        #[arg(long)]
        owner: String,
        #[arg(long, num_args = 6)]
        r#box: Option<Vec<u32>>,
        #[arg(long, num_args = 6, allow_hyphen_values = true)]
        world_box: Option<Vec<f64>>,
        #[arg(long)]
        labels: Option<String>,
        #[arg(long)]
        allow_overlap: bool,
    },
    List,
    Release {
        name: String,
    },
}

#[derive(Subcommand)]
pub enum PatchCmd {
    Export {
        #[arg(long)]
        from: Option<u64>,
        #[arg(long)]
        to: Option<u64>,
        #[arg(short = 'o', long)]
        output: PathBuf,
    },
    Apply {
        patch: PathBuf,
        #[command(flatten)]
        note: MessageArg,
        #[arg(long, value_enum, default_value_t = MergeStrategyArg::Fail)]
        strategy: MergeStrategyArg,
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Subcommand)]
pub enum ImageCmd {
    /// Add or replace an image from .nii, .nii.gz, .nrrd, .mha, or a grid-shaped .npy
    Add {
        name: String,
        file: PathBuf,
        /// Padding value, e.g. outside a round field of view. Only voxels connected to the image's
        /// border count as "not measured"; the same value further inside is kept
        #[arg(long, allow_hyphen_values = true)]
        no_data: Option<f32>,
    },
    List,
    Rm {
        name: String,
    },
}

#[derive(Subcommand)]
pub enum CheckCmd {
    /// Add or replace a check; it runs once and is refused if it cannot run
    Add {
        name: String,
        #[command(subcommand)]
        kind: CheckKind,
    },
    List,
    Rm {
        name: String,
    },
    /// Run all checks, or only NAMES
    Run {
        names: Vec<String>,
        #[arg(long)]
        rev: Option<u64>,
        /// Also measure every `connected` check in this revision and list the ones that got
        /// narrower since (only their saved minimum width makes a check fail)
        #[arg(long, value_name = "REV")]
        against: Option<u64>,
    },
}

#[derive(Subcommand)]
pub enum CheckKind {
    /// Two places are connected (see `path`), optionally with a minimum width
    Connected {
        #[command(flatten)]
        route: PathArgs,
        /// Smallest allowed `radius_mm` as reported by `path`
        #[arg(long)]
        min_radius_mm: Option<f64>,
    },
    /// Two places are not connected (see `path`)
    Separated {
        #[command(flatten)]
        route: PathArgs,
    },
    /// Labels are voxel-identical to an earlier revision
    LabelUnchanged {
        /// Comma-separated label IDs/names
        #[arg(long)]
        labels: String,
        #[arg(long, value_name = "REV")]
        since: u64,
    },
    /// Labels together form at most MAX connected pieces
    MaxComponents {
        /// Comma-separated label IDs/names
        #[arg(long)]
        labels: String,
        #[arg(long)]
        max: usize,
    },
    /// Two label groups never share a voxel face
    NoContact {
        /// Comma-separated label IDs/names (0 = background)
        #[arg(long)]
        a: String,
        /// Comma-separated label IDs/names (0 = background)
        #[arg(long)]
        b: String,
        /// Only look inside this voxel box: X0 Y0 Z0 X1 Y1 Z1
        #[arg(long, num_args = 6, value_names = ["X0", "Y0", "Z0", "X1", "Y1", "Z1"])]
        r#box: Option<Vec<u32>>,
    },
}

impl CheckKind {
    fn to_check(&self, ws: &Workspace) -> Result<Check> {
        Ok(match self {
            Self::Connected {
                route,
                min_radius_mm,
            } => Check::Connected {
                path: route.to_spec(ws)?,
                min_radius_mm: *min_radius_mm,
            },
            Self::Separated { route } => Check::Separated {
                path: route.to_spec(ws)?,
            },
            Self::LabelUnchanged { labels, since } => Check::LabelUnchanged {
                labels: ws.resolve_label_list(labels)?,
                since: *since,
            },
            Self::MaxComponents { labels, max } => Check::MaxComponents {
                labels: ws.resolve_label_list(labels)?,
                max: *max,
            },
            Self::NoContact { a, b, r#box } => Check::NoContact {
                a: ws.resolve_label_list(a)?,
                b: ws.resolve_label_list(b)?,
                bbox: parse_box(r#box.as_deref())?,
            },
        })
    }
}

#[derive(Subcommand)]
pub enum LandmarkCmd {
    Set {
        name: String,
        #[arg(long, num_args = 3, allow_hyphen_values = true)]
        at: Option<Vec<f64>>,
        #[arg(long, num_args = 3, allow_hyphen_values = true)]
        at_world: Option<Vec<f64>>,
        #[arg(long, default_value_t = 6)]
        snap_radius: u32,
    },
    List,
    Rm {
        name: String,
    },
    Measure {
        #[arg(long, num_args = 2)]
        between: Option<Vec<String>>,
    },
    Export {
        output: PathBuf,
        #[arg(long, default_value = "LPS")]
        coordinate_system: String,
    },
}

#[derive(Subcommand)]
pub enum LabelsCmd {
    List {
        #[arg(long)]
        rev: Option<u64>,
    },
    Create {
        name: String,
        #[arg(long)]
        id: Option<u16>,
    },
    Rename {
        target: String,
        new_name: String,
    },
    Merge {
        src: String,
        dst: String,
        #[command(flatten)]
        note: MessageArg,
        #[arg(long)]
        preview: bool,
        #[arg(long)]
        verify: bool,
    },
    Delete {
        target: String,
        #[command(flatten)]
        note: MessageArg,
        #[arg(long)]
        preview: bool,
        #[arg(long)]
        verify: bool,
    },
    Relabel {
        #[command(flatten)]
        note: MessageArg,
        #[arg(short = 's', long)]
        selection: String,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        to: String,
        #[arg(long)]
        preview: bool,
        #[arg(long)]
        verify: bool,
    },
    Separate {
        #[command(flatten)]
        note: MessageArg,
        #[arg(short = 'l', long)]
        label: String,
        #[arg(long)]
        seed_a: String,
        #[arg(long)]
        seed_b: String,
        #[arg(long)]
        label_a: String,
        #[arg(long)]
        label_b: String,
        #[arg(long, default_value_t = 0)]
        gap_vox: u32,
        #[arg(short = 's', long)]
        selection: Option<String>,
        #[arg(long)]
        preview: bool,
        #[arg(long)]
        verify: bool,
    },
}

pub fn run() -> i32 {
    let cli = Cli::parse();
    let json_out = cli.json;
    let fields: Option<Vec<Vec<String>>> = cli.fields.as_deref().map(|f| {
        f.split(',')
            .map(|p| {
                p.trim()
                    .split('.')
                    .map(str::to_string)
                    .collect::<Vec<String>>()
            })
            .filter(|v| !v.is_empty() && !v[0].is_empty())
            .collect()
    });

    match dispatch(cli) {
        Ok(mut val) => {
            if let Some(ref fpaths) = fields {
                val = filter_fields(&val, fpaths);
            }
            if json_out {
                let mut env = Map::new();
                env.insert("ok".into(), Value::Bool(true));
                if let Value::Object(map) = val {
                    for (k, v) in map {
                        env.insert(k, v);
                    }
                } else {
                    env.insert("data".into(), val);
                }
                write_stdout(&format!("{}\n", Value::Object(env)));
            } else if let Some(ascii) = val.get("ascii").and_then(Value::as_str) {
                write_stdout(ascii);
            } else {
                write_stdout(&format!("{}\n", format_human(&val, 0)));
            }
            EXIT_OK
        }
        Err(err) => {
            let code = err.exit_code();
            if json_out {
                write_stdout(&format!(
                    "{}\n",
                    json!({ "ok": false, "error": err.to_json() })
                ));
            } else {
                let _ = writeln!(io::stderr().lock(), "error [{}]: {}", err.code(), err);
            }
            code
        }
    }
}

fn write_stdout(s: &str) {
    let mut out = io::stdout().lock();
    if let Err(e) = out.write_all(s.as_bytes())
        && e.kind() != io::ErrorKind::BrokenPipe
    {
        let _ = writeln!(io::stderr().lock(), "error [io]: {e}");
    }
}

fn read_json_input(file: Option<&PathBuf>, stdin: bool, inline: Option<&str>) -> Result<String> {
    if let Some(s) = inline {
        return Ok(s.to_string());
    }
    if stdin {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s)?;
        return Ok(s);
    }
    if let Some(p) = file {
        return Ok(std::fs::read_to_string(p)?);
    }
    Err(MaskctlError::usage(
        "provide --file PATH, --stdin, or inline JSON",
    ))
}

fn dispatch(cli: Cli) -> Result<Value> {
    let ws_root = cli.workspace;
    if let Commands::Init {
        input,
        label_names,
        force,
    } = cli.command
    {
        return api::init(&ws_root, &input, label_names.as_deref(), force);
    }

    let mut ws = Workspace::open(&ws_root)?;
    ws.message = cli.command.message().map(str::to_string);
    let branch = ws.resolve_branch(cli.branch.as_deref())?;

    match cli.command {
        Commands::Init { .. } => unreachable!(),
        Commands::Info { rev } => api::info(&ws, &branch, rev),
        Commands::Status => api::status(&ws, &branch),
        Commands::Log { all } => api::log(&ws, &branch, all),
        Commands::Undo => api::undo(&ws, &branch),
        Commands::Redo => api::redo(&ws, &branch),
        Commands::Checkout { rev } => api::checkout(&ws, &branch, rev),
        Commands::Diff {
            rev_a,
            rev_b,
            label,
            spots,
            output,
        } => api::diff(
            &ws,
            &branch,
            rev_a,
            rev_b,
            label.as_deref(),
            spots,
            output.as_deref(),
        ),
        Commands::Import {
            file,
            note: _,
            r#box,
            labels,
            preview,
            keep_topology,
        } => {
            let opts = EditOptions {
                preview,
                keep_topology,
                ..EditOptions::default()
            };
            let bbox = parse_box(r#box.as_deref())?;
            api::import(&ws, &branch, &file, bbox, labels.as_deref(), &opts)
        }
        Commands::Export {
            output,
            rev,
            dtype,
            strip_metadata,
            r#box,
        } => {
            let dt = match dtype {
                ExportDtypeArg::Auto => ExportDtype::Auto,
                ExportDtypeArg::U8 => ExportDtype::U8,
                ExportDtypeArg::U16 => ExportDtype::U16,
            };
            let bbox = parse_box(r#box.as_deref())?;
            api::export(&ws, &branch, &output, rev, dt, strip_metadata, bbox)
        }
        Commands::Mesh {
            output,
            labels,
            smooth,
            max_error_mm,
            close_slits,
            transform,
            rev,
        } => {
            let params = MeshParams {
                smoothing: match smooth {
                    SmoothingArg::Auto => Smoothing::Auto,
                    SmoothingArg::Light => Smoothing::Light,
                    SmoothingArg::Strong => Smoothing::Strong,
                },
                max_error_mm,
                close_slits,
            };
            let labels = labels.as_deref();
            api::mesh(
                &ws,
                &branch,
                &output,
                rev,
                labels,
                transform.as_deref(),
                params,
            )
        }
        Commands::Branch { action } => match action {
            BranchCmd::Create {
                name,
                from,
                owner,
                claim,
            } => api::branch_create(&ws, &name, from.as_deref(), owner, claim),
            BranchCmd::List => api::branch_list(&ws),
            BranchCmd::Switch { name } => api::branch_switch(&ws, &name),
            BranchCmd::Delete { name } => api::branch_delete(&ws, &name),
        },
        Commands::Claim { action } => match action {
            ClaimCmd::Set {
                name,
                owner,
                r#box,
                world_box,
                labels,
                allow_overlap,
            } => {
                let b = r#box
                    .map(|v| VoxelBox::new([v[0], v[1], v[2]], [v[3], v[4], v[5]]))
                    .transpose()?;
                let wb = world_box.map(|v| ([v[0], v[1], v[2]], [v[3], v[4], v[5]]));
                api::claim_set(
                    &ws,
                    &branch,
                    &name,
                    owner,
                    b,
                    wb,
                    labels.as_deref(),
                    allow_overlap,
                )
            }
            ClaimCmd::List => api::claim_list(&ws),
            ClaimCmd::Release { name } => api::claim_release(&ws, &name),
        },
        Commands::Merge {
            note: _,
            source,
            into,
            strategy,
            dry_run,
        } => api::merge(&ws, &source, &into, map_strategy(strategy), dry_run),
        Commands::Patch { action } => match action {
            PatchCmd::Export { from, to, output } => {
                api::patch_export(&ws, &branch, from, to, &output)
            }
            PatchCmd::Apply {
                note: _,
                patch,
                strategy,
                dry_run,
            } => api::patch_apply(&ws, &branch, &patch, map_strategy(strategy), dry_run),
        },
        Commands::Render {
            mode,
            view,
            selection,
            target,
            world_target,
            azimuth,
            elevation,
            radius,
            size,
            labels,
            hide,
            ghost,
            clip,
            clip_box,
            cut_plane,
            compare,
            against,
            auto,
            perspective,
            camera,
            yaw,
            pitch,
            fov,
            ticks,
            rev,
            output,
        } => {
            let tv = target.map(|v| [v[0], v[1], v[2]]);
            let tw = world_target.map(|v| [v[0], v[1], v[2]]);
            let cb = clip_box
                .map(|v| VoxelBox::new([v[0], v[1], v[2]], [v[3], v[4], v[5]]))
                .transpose()?;
            let cp = match &cut_plane {
                Some(v) => {
                    let pos: f64 = v[1]
                        .parse()
                        .map_err(|_| MaskctlError::usage("--cut-plane POS must be a number"))?;
                    Some((v[0].as_str(), pos, v[2].as_str()))
                }
                None => None,
            };
            if !(1.0..=170.0).contains(&fov) {
                return Err(MaskctlError::usage(
                    "--fov must be between 1 and 170 degrees",
                ));
            }
            if camera.is_some() && view.as_deref().is_some_and(|v| v != "view") {
                return Err(MaskctlError::usage(
                    "--camera renders a single view; drop --view or use --view view",
                ));
            }
            let free_camera = camera.map(|v| FreeCamera {
                voxel: [v[0], v[1], v[2]],
                yaw_deg: yaw,
                pitch_deg: pitch,
                fov_deg: fov,
            });
            api::render(
                &ws,
                &branch,
                map_render_mode(mode),
                view.as_deref().unwrap_or("overview"),
                selection.as_deref(),
                tv,
                tw,
                azimuth,
                elevation,
                radius,
                size,
                labels.as_deref(),
                hide.as_deref(),
                ghost.as_deref(),
                clip,
                cb,
                cp,
                compare,
                against,
                auto,
                perspective,
                free_camera,
                ticks,
                rev,
                output.as_deref(),
            )
        }
        Commands::Slice {
            axis,
            at,
            at_mm,
            range,
            step,
            count,
            ortho,
            at_xyz,
            selection,
            r#box,
            labels,
            hide,
            size,
            grid,
            ghost_adjacent,
            overlay_jumps,
            against,
            compare,
            image,
            window,
            ascii,
            rev,
            output,
        } => {
            let rng = range.map(|v| (v[0], v[1]));
            let xyz = at_xyz.map(|v| [v[0], v[1], v[2]]);
            let bb = r#box
                .map(|v| VoxelBox::new([v[0], v[1], v[2]], [v[3], v[4], v[5]]))
                .transpose()?;
            api::slice(
                &ws,
                &branch,
                axis.as_deref(),
                at,
                at_mm,
                rng,
                step,
                count,
                ortho,
                xyz,
                selection.as_deref(),
                bb,
                labels.as_deref(),
                hide.as_deref(),
                size,
                grid,
                ghost_adjacent,
                overlay_jumps,
                against,
                compare,
                image.as_deref(),
                window.map(|v| [v[0], v[1]]),
                ascii,
                rev,
                output.as_deref(),
            )
        }
        Commands::Pick { meta, coords } => api::pick(&ws, &meta, &coords),
        Commands::Profile {
            axis,
            along,
            at,
            range,
            side,
            label,
            rev,
        } => api::profile(
            &ws,
            &branch,
            &axis,
            &along,
            at,
            range.map(|v| (v[0], v[1])),
            &side,
            label.as_deref(),
            rev,
        ),
        Commands::Query {
            name,
            voxels,
            limit,
            rev,
        } => api::query_selection(&ws, &branch, &name, voxels, limit, rev),
        Commands::Select {
            name,
            r#box,
            world_box,
            sphere,
            world_sphere,
            slab,
            halfspace,
            label,
            component,
            contact,
            from,
            all,
            rerun,
            mode,
            surface,
            thin,
            facing,
            intensity,
            image,
            dilate,
            erode,
            shared,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let filter_labels = match &label {
                Some(s)
                    if r#box.is_some()
                        || world_box.is_some()
                        || sphere.is_some()
                        || world_sphere.is_some()
                        || slab.is_some()
                        || halfspace.is_some()
                        || from.is_some() =>
                {
                    ws.resolve_label_list(s)?
                }
                _ => Vec::new(),
            };
            let op = if rerun {
                SelectOp::All
            } else if let Some(v) = r#box {
                SelectOp::Box {
                    min: [v[0], v[1], v[2]],
                    max: [v[3], v[4], v[5]],
                }
            } else if let Some(v) = world_box {
                SelectOp::WorldBox {
                    min: [v[0], v[1], v[2]],
                    max: [v[3], v[4], v[5]],
                }
            } else if let Some(v) = sphere {
                SelectOp::Sphere {
                    center: [v[0], v[1], v[2]],
                    radius: v[3],
                }
            } else if let Some(v) = world_sphere {
                SelectOp::WorldSphere {
                    center: [v[0], v[1], v[2]],
                    radius_mm: v[3],
                }
            } else if let Some(v) = slab {
                let ax = man.geometry.resolve_axis(&v[0])?;
                let lo: u32 = v[1]
                    .parse()
                    .map_err(|_| MaskctlError::usage("--slab LO must be an integer"))?;
                let hi: u32 = v[2]
                    .parse()
                    .map_err(|_| MaskctlError::usage("--slab HI must be an integer"))?;
                SelectOp::Slab { axis: ax, lo, hi }
            } else if let Some(v) = halfspace {
                SelectOp::Halfspace {
                    origin: [v[0], v[1], v[2]],
                    normal: [v[3], v[4], v[5]],
                }
            } else if let Some(v) = component {
                SelectOp::Component {
                    seed: [v[0], v[1], v[2]],
                    conn26: false,
                }
            } else if let Some(v) = contact {
                let la = ws.resolve_label(&v[0])?;
                let lb = ws.resolve_label(&v[1])?;
                let rad: u32 = v[2]
                    .parse()
                    .map_err(|_| MaskctlError::usage("--contact RADIUS_VOX must be integer"))?;
                SelectOp::Contact {
                    label_a: la,
                    label_b: lb,
                    radius_vox: rad,
                }
            } else if let Some(f) = from {
                SelectOp::From { name: f }
            } else if let Some(s) = label {
                SelectOp::Labels {
                    labels: ws.resolve_label_list(&s)?,
                }
            } else if all {
                SelectOp::All
            } else if intensity.is_some() {
                let full = VoxelBox::full(man.geometry.dimensions);
                SelectOp::Box {
                    min: full.min,
                    max: full.max,
                }
            } else {
                return Err(MaskctlError::usage(
                    "select needs one of --box, --world-box, --sphere, --slab, --label, --component, --contact, --from, --all, --intensity, or --rerun",
                ));
            };
            let sm = match mode {
                SelectModeArg::Replace => SelectMode::Replace,
                SelectModeArg::Add => SelectMode::Add,
                SelectModeArg::Subtract => SelectMode::Subtract,
                SelectModeArg::Intersect => SelectMode::Intersect,
            };
            let step = SelectStep {
                mode: sm,
                op,
                surface_depth: surface,
                thin_max_mm: thin,
                facing: facing.map(|v| [v[0], v[1], v[2], v[3]]),
                dilate_vox: dilate,
                erode_vox: erode,
                filter_labels,
                intensity: intensity.zip(image).map(|(v, image)| IntensityFilter {
                    image,
                    lo: v[0],
                    hi: v[1],
                }),
            };
            api::select(&ws, &branch, &name, step, rerun, shared)
        }
        Commands::Selections => api::selections_list(&ws, &branch),
        Commands::Scan {
            kind,
            within,
            r#box,
            labels,
            axis,
            min_jump,
            max_jump,
            min_run,
            min_mm,
            max_area_mm2,
            max_radius_mm,
            image,
            against,
            range_a,
            range_b,
            min_thickness_mm,
            min_voxels,
            limit,
            reference,
            out,
            rev,
        } => {
            let bb = r#box
                .map(|v| VoxelBox::new([v[0], v[1], v[2]], [v[3], v[4], v[5]]))
                .transpose()?;
            api::scan(
                &ws,
                &branch,
                kind.as_deref(),
                within.as_deref(),
                bb,
                labels.as_deref(),
                axis.as_deref(),
                min_jump,
                max_jump,
                min_run,
                min_mm,
                max_area_mm2,
                min_voxels,
                max_radius_mm,
                image.as_deref(),
                against,
                [range_a, range_b].map(|r| r.map(|v| [v[0], v[1]])),
                min_thickness_mm,
                limit,
                reference,
                out.as_deref(),
                rev,
            )
        }
        Commands::Path {
            route,
            image,
            open_range,
            rev,
        } => {
            let image = image
                .as_deref()
                .zip(open_range.as_deref().map(|r| [r[0], r[1]]));
            api::path(&ws, &branch, &route.to_spec(&ws)?, image, rev)
        }
        Commands::Check { action } => match action {
            CheckCmd::Add { name, kind } => {
                api::check_add(&ws, &branch, &name, kind.to_check(&ws)?)
            }
            CheckCmd::List => api::check_list(&ws),
            CheckCmd::Rm { name } => api::check_rm(&ws, &name),
            CheckCmd::Run {
                names,
                rev,
                against,
            } => api::check_run(&ws, &branch, rev, &names, against),
        },
        Commands::Lock {
            max_deviation_mm,
            reference,
            protect_labels,
            protect_selections,
            off,
        } => api::lock_cmd(
            &ws,
            &branch,
            max_deviation_mm,
            reference,
            protect_labels,
            protect_selections,
            off,
        ),
        Commands::Image { action } => match action {
            ImageCmd::Add {
                name,
                file,
                no_data,
            } => api::image_add(&ws, &branch, &name, &file, no_data),
            ImageCmd::List => api::image_list(&ws, &branch),
            ImageCmd::Rm { name } => api::image_rm(&ws, &name),
        },
        Commands::Landmark { action } => match action {
            LandmarkCmd::Set {
                name,
                at,
                at_world,
                snap_radius,
            } => api::landmark_set(
                &ws,
                &branch,
                &name,
                at.map(|v| [v[0], v[1], v[2]]),
                at_world.map(|v| [v[0], v[1], v[2]]),
                snap_radius,
            ),
            LandmarkCmd::List => api::landmark_list(&ws),
            LandmarkCmd::Rm { name } => api::landmark_rm(&ws, &name),
            LandmarkCmd::Measure { between } => {
                let pair = between.as_ref().map(|v| (v[0].as_str(), v[1].as_str()));
                api::landmark_measure(&ws, pair)
            }
            LandmarkCmd::Export {
                output,
                coordinate_system,
            } => api::landmark_export(&ws, &output, &coordinate_system),
        },
        Commands::Destep {
            edit,
            axis,
            normal,
            sigma_axis,
            sigma_ortho,
            iterations,
            max_shift_mm,
            no_protect_features,
            curvature_limit,
            min_thickness_mm,
            feather_vox,
            band,
            sweep,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let parsed_band = match band {
                Some(v) => {
                    let bax = man.geometry.resolve_axis(&v[0])?;
                    let fr: f32 = v[1]
                        .parse()
                        .map_err(|_| MaskctlError::usage("--band FROZEN must be numeric"))?;
                    let fu: f32 = v[2]
                        .parse()
                        .map_err(|_| MaskctlError::usage("--band FULL must be numeric"))?;
                    Some((bax, fr, fu))
                }
                None => None,
            };
            let params = DestepParams {
                axis: 2,
                normal: normal.map(|v| [v[0], v[1], v[2]]),
                isotropic: false,
                sigma_axis,
                sigma_ortho,
                iterations,
                max_shift_mm,
                protect_features: !no_protect_features,
                curvature_limit,
                min_thickness_mm,
                feather_vox,
                band: parsed_band,
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::destep(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                &axis,
                params,
                sweep.as_deref(),
                opts,
            )
        }
        Commands::BlendSeam {
            edit,
            axis_planes,
            planes,
            seam_box,
            band_mm,
            sigma_normal_mm,
            sigma_tangent_mm,
            iterations,
            max_shift_mm,
            min_thickness_mm,
            feather_vox,
            sweep,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let mut ap = Vec::new();
            for pair in axis_planes.as_chunks::<2>().0 {
                let pos: f64 = pair[1]
                    .parse()
                    .map_err(|_| MaskctlError::usage("--axis-plane COORD must be numeric"))?;
                ap.push((pair[0].clone(), pos));
            }
            let mut ep = Vec::new();
            for chunk in planes.as_chunks::<6>().0 {
                ep.push((
                    [chunk[0], chunk[1], chunk[2]],
                    [chunk[3], chunk[4], chunk[5]],
                ));
            }
            let parsed_seam_box = seam_box.map(|v| [v[0], v[1], v[2], v[3], v[4], v[5]]);
            let params = BlendSeamParams {
                planes: Vec::new(),
                band_mm,
                sigma_normal_mm,
                sigma_tangent_mm,
                iterations,
                max_shift_mm,
                min_thickness_mm,
                feather_vox,
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::blend_seam(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                &ap,
                &ep,
                parsed_seam_box,
                params,
                sweep.as_deref(),
                opts,
            )
        }
        Commands::Dejump {
            edit,
            axis,
            max_step,
            max_fixable_jump,
            max_shift_mm,
            passes,
            window_vox,
            min_thickness_mm,
            feather_vox,
            mode,
            sweep,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let params = DejumpParams {
                axis: crate::analyze::jumps::JumpAxis::Auto,
                max_step,
                max_fixable_jump,
                max_shift_mm,
                passes,
                window_vox,
                min_thickness_mm,
                feather_vox,
                mode: match mode {
                    DejumpModeArg::SdfRamp => DejumpMode::SdfRamp,
                    DejumpModeArg::StrictRamp => DejumpMode::StrictRamp,
                },
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::dejump(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                &axis,
                params,
                sweep.as_deref(),
                opts,
            )
        }
        Commands::Smooth {
            edit,
            method,
            sigma_mm,
            iterations,
            max_shift_mm,
            min_thickness_mm,
            feather_vox,
            sweep,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let params = SmoothParams {
                method: match method {
                    SmoothMethodArg::Taubin => SmoothMethod::Taubin,
                    SmoothMethodArg::Gaussian => SmoothMethod::Gaussian,
                    SmoothMethodArg::MeanCurvature => SmoothMethod::MeanCurvature,
                    SmoothMethodArg::Median => SmoothMethod::Median,
                },
                sigma_mm,
                iterations,
                max_shift_mm,
                min_thickness_mm,
                feather_vox,
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::smooth(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                params,
                sweep.as_deref(),
                opts,
            )
        }
        Commands::Sharpen {
            edit,
            mode,
            radius_mm,
            strength,
            crevice_boost,
            ridge_boost,
            max_shift_mm,
            min_thickness_mm,
            feather_vox,
            sweep,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let params = SharpenParams {
                mode: match mode {
                    SharpenModeArg::Unsharp => SharpenMode::Unsharp,
                    SharpenModeArg::Crevices => SharpenMode::Crevices,
                },
                radius_mm,
                strength,
                crevice_boost,
                ridge_boost,
                max_shift_mm,
                min_thickness_mm,
                feather_vox,
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::sharpen(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                params,
                sweep.as_deref(),
                opts,
            )
        }
        Commands::Straighten {
            edit,
            mode,
            strength,
            feather_mm,
            thickness_mm,
            search_band_mm,
            axis_plane,
            plane,
            plane_points,
            symmetry_plane,
            sweep,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let ap = match &axis_plane {
                Some(v) => {
                    let pos: f64 = v[1]
                        .parse()
                        .map_err(|_| MaskctlError::usage("--axis-plane COORD must be numeric"))?;
                    Some((v[0].as_str(), pos))
                }
                None => None,
            };
            let pon = plane.map(|v| ([v[0], v[1], v[2]], [v[3], v[4], v[5]]));
            let ppts =
                plane_points.map(|v| ([v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]));
            let params = StraightenParams {
                origin_voxel: [0.0; 3],
                normal_voxel: [1.0, 0.0, 0.0],
                mode: match mode {
                    StraightenModeArg::Shift => StraightenMode::Shift,
                    StraightenModeArg::Rebuild => StraightenMode::Rebuild,
                },
                strength,
                feather_mm,
                thickness_mm,
                search_band_mm,
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::straighten(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                ap,
                pon,
                ppts,
                symmetry_plane,
                params,
                sweep.as_deref(),
                opts,
            )
        }
        Commands::Warp {
            edit,
            file,
            stdin,
            mirror_symmetry,
            copy_side,
            blend_vox,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let handles = if !mirror_symmetry {
                let txt = read_json_input(file.as_ref(), stdin, None)?;
                let hs: Vec<WarpHandle> = serde_json::from_str(&txt)
                    .map_err(|e| MaskctlError::usage(format!("invalid warp handles JSON: {e}")))?;
                Some(hs)
            } else {
                None
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::warp(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                handles,
                mirror_symmetry,
                !copy_side.eq_ignore_ascii_case("neg"),
                blend_vox,
                opts,
            )
        }
        Commands::Sculpt {
            edit,
            file,
            stdin,
            action,
            sphere,
            bridge,
            chisel,
            paint_voxels,
            erase_voxels,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            if paint_voxels.is_some() || erase_voxels.is_some() {
                let read = |p: Option<PathBuf>| {
                    p.map_or(Ok(Vec::new()), |p| crate::codecs::npy::read_npy_coords(&p))
                };
                let lists = VoxelLists {
                    paint: read(paint_voxels)?,
                    erase: read(erase_voxels)?,
                };
                let opts = edit.to_options(&ws, Some(&man.geometry))?;
                return api::sculpt_voxels(
                    &ws,
                    &branch,
                    edit.selection.as_deref(),
                    edit.to_box()?,
                    edit.label.as_deref(),
                    &lists,
                    opts,
                );
            }
            let act = match action {
                SculptActionArg::Paint => SculptAction::Paint,
                SculptActionArg::Erase => SculptAction::Erase,
                SculptActionArg::Relabel => SculptAction::Relabel,
            };
            let prims: Vec<SculptPrim> = if file.is_some() || stdin {
                let txt = read_json_input(file.as_ref(), stdin, None)?;
                serde_json::from_str(&txt)
                    .map_err(|e| MaskctlError::usage(format!("invalid sculpt batch JSON: {e}")))?
            } else if let Some(v) = sphere {
                vec![SculptPrim::Sphere {
                    action: act,
                    center: [v[0], v[1], v[2]],
                    radius: v[3],
                    label: None,
                }]
            } else if let Some(v) = bridge {
                vec![SculptPrim::Capsule {
                    action: act,
                    points: vec![[v[0], v[1], v[2]], [v[3], v[4], v[5]]],
                    radius: v[6],
                    radii: None,
                    label: None,
                }]
            } else if let Some(v) = chisel {
                vec![SculptPrim::Chisel {
                    action: act,
                    points: vec![[v[0], v[1], v[2]], [v[3], v[4], v[5]]],
                    normal: [v[6], v[7], v[8]],
                    depth: v[9],
                    angle_deg: v[10],
                    label: None,
                }]
            } else {
                return Err(MaskctlError::usage(
                    "sculpt needs --file, --stdin, --sphere, --bridge, --chisel, --paint-voxels, or --erase-voxels",
                ));
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::sculpt(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                &prims,
                opts,
            )
        }
        Commands::Clean {
            edit,
            drop_islands,
            min_voxels,
            min_mm3,
            keep_largest,
            fill_cavities,
            max_cavity_voxels,
            heal_holes,
            max_hole_mm,
            hole_axis,
            despeckle,
            fix_pinches,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let resolved_hole_axis = hole_axis
                .as_deref()
                .map(|s| man.geometry.resolve_axis(s))
                .transpose()?;
            let params = CleanParams {
                drop_islands: drop_islands
                    || min_voxels.is_some()
                    || min_mm3.is_some()
                    || keep_largest.is_some(),
                min_voxels,
                keep_largest,
                fill_cavities: fill_cavities || max_cavity_voxels.is_some(),
                max_cavity_voxels,
                heal_holes,
                max_hole_mm,
                hole_axis: resolved_hole_axis,
                despeckle_iters: despeckle,
                fix_pinches,
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::clean(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                params,
                min_mm3,
                opts,
            )
        }
        Commands::Morph {
            edit,
            op,
            radius_mm,
            radius_vox,
            sweep,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let r_mm = match (radius_mm, radius_vox) {
                (Some(m), _) => m,
                (None, Some(v)) => v * man.geometry.spacing[0] as f32,
                (None, None) => man.geometry.spacing[0] as f32,
            };
            let mop = match op {
                MorphOpArg::Dilate => MorphOp::Dilate,
                MorphOpArg::Erode => MorphOp::Erode,
                MorphOpArg::Open => MorphOp::Open,
                MorphOpArg::Close => MorphOp::Close,
            };
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::morph(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                mop,
                r_mm,
                sweep.as_deref(),
                opts,
            )
        }
        Commands::Labels { action } => match action {
            LabelsCmd::List { rev } => api::labels_list(&ws, &branch, rev),
            LabelsCmd::Create { name, id } => api::labels_create(&ws, &name, id),
            LabelsCmd::Rename { target, new_name } => api::labels_rename(&ws, &target, &new_name),
            LabelsCmd::Merge {
                note: _,
                src,
                dst,
                preview,
                verify,
            } => api::labels_merge(
                &ws,
                &branch,
                &src,
                &dst,
                &EditOptions {
                    preview,
                    verify,
                    write_policy: WritePolicy::OverwriteAll,
                    verify_mode: RenderMode::Labels,
                    ..Default::default()
                },
            ),
            LabelsCmd::Delete {
                note: _,
                target,
                preview,
                verify,
            } => api::labels_delete(
                &ws,
                &branch,
                &target,
                &EditOptions {
                    preview,
                    verify,
                    write_policy: WritePolicy::OverwriteAll,
                    verify_mode: RenderMode::Labels,
                    ..Default::default()
                },
            ),
            LabelsCmd::Relabel {
                note: _,
                selection,
                from,
                to,
                preview,
                verify,
            } => api::labels_relabel(
                &ws,
                &branch,
                &selection,
                from.as_deref(),
                &to,
                &EditOptions {
                    preview,
                    verify,
                    write_policy: WritePolicy::OverwriteAll,
                    verify_mode: RenderMode::Labels,
                    ..Default::default()
                },
            ),
            LabelsCmd::Separate {
                note: _,
                label,
                seed_a,
                seed_b,
                label_a,
                label_b,
                gap_vox,
                selection,
                preview,
                verify,
            } => api::labels_separate(
                &ws,
                &branch,
                &label,
                &seed_a,
                &seed_b,
                &label_a,
                &label_b,
                gap_vox,
                selection.as_deref(),
                &EditOptions {
                    preview,
                    verify,
                    write_policy: WritePolicy::OverwriteAll,
                    verify_mode: RenderMode::Labels,
                    ..Default::default()
                },
            ),
        },
        Commands::Resample {
            note: _,
            spacing_mm,
            preview,
        } => api::resample(&ws, &branch, spacing_mm, preview),
        Commands::Pipeline {
            edit,
            steps,
            file,
            stdin,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let raw = read_json_input(file.as_ref(), stdin, steps.as_deref())?;
            let parsed: Vec<PipelineStep> = serde_json::from_str(&raw)
                .map_err(|e| MaskctlError::usage(format!("invalid pipeline steps JSON: {e}")))?;
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::pipeline(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                &parsed,
                &opts,
            )
        }
        Commands::Exec {
            edit,
            pad,
            with_sdf,
            image,
            cmd,
        } => {
            let head = ws.resolve_rev(&branch, None)?;
            let man = ws.manifest(head)?;
            let opts = edit.to_options(&ws, Some(&man.geometry))?;
            api::exec_script(
                &ws,
                &branch,
                edit.selection.as_deref(),
                edit.to_box()?,
                edit.label.as_deref(),
                pad,
                with_sdf,
                image.as_deref(),
                &cmd,
                &opts,
            )
        }
        Commands::CommitPreview {
            preview_id,
            verify,
            note: _,
        } => api::commit_preview_cmd(&ws, &branch, &preview_id, verify),
    }
}

fn map_strategy(s: MergeStrategyArg) -> MergeStrategy {
    match s {
        MergeStrategyArg::Fail => MergeStrategy::Fail,
        MergeStrategyArg::Ours => MergeStrategy::Ours,
        MergeStrategyArg::Theirs => MergeStrategy::Theirs,
        MergeStrategyArg::Union => MergeStrategy::Union,
        MergeStrategyArg::LabelPriority => MergeStrategy::LabelPriority,
    }
}

fn map_render_mode(m: RenderModeArg) -> RenderMode {
    match m {
        RenderModeArg::Smooth => RenderMode::Smooth,
        RenderModeArg::Raking => RenderMode::Raking,
        RenderModeArg::Voxel => RenderMode::Voxel,
        RenderModeArg::Labels => RenderMode::Labels,
        RenderModeArg::Selection => RenderMode::Selection,
        RenderModeArg::Diff => RenderMode::Diff,
        RenderModeArg::Jumps => RenderMode::Jumps,
        RenderModeArg::Thickness => RenderMode::Thickness,
        RenderModeArg::Leak => RenderMode::Leak,
        RenderModeArg::Claims => RenderMode::Claims,
        RenderModeArg::Branches => RenderMode::Branches,
    }
}

fn filter_fields(val: &Value, paths: &[Vec<String>]) -> Value {
    if paths.iter().any(|p| p.is_empty()) {
        return val.clone();
    }
    match val {
        Value::Array(arr) => Value::Array(arr.iter().map(|v| filter_fields(v, paths)).collect()),
        Value::Object(map) => {
            let mut out = Map::new();
            let mut seen = Vec::new();
            for p in paths {
                if !seen.contains(&p[0]) {
                    seen.push(p[0].clone());
                }
            }
            for k in seen {
                if let Some(v) = map.get(&k) {
                    let sub: Vec<Vec<String>> = paths
                        .iter()
                        .filter(|p| p[0] == k)
                        .map(|p| p[1..].to_vec())
                        .collect();
                    out.insert(k, filter_fields(v, &sub));
                }
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn format_human(val: &Value, indent: usize) -> String {
    let pad = " ".repeat(indent);
    match val {
        Value::Object(map) => {
            let mut lines = Vec::new();
            for (k, v) in map {
                match v {
                    Value::Object(_) => {
                        lines.push(format!("{pad}{k}:"));
                        lines.push(format_human(v, indent + 2));
                    }
                    Value::Array(arr) if !arr.is_empty() && arr.iter().any(|x| x.is_object()) => {
                        lines.push(format!("{pad}{k}:"));
                        for item in arr {
                            lines.push(format!("{pad}  - {}", compact_inline(item)));
                        }
                    }
                    _ => lines.push(format!("{pad}{k}: {}", compact_inline(v))),
                }
            }
            lines.join("\n")
        }
        other => format!("{pad}{}", compact_inline(other)),
    }
}

fn compact_inline(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if f.fract().abs() < 1e-9 && f.abs() < 1e15 {
                    format!("{}", f as i64)
                } else {
                    format!("{f:.4}")
                }
            } else {
                n.to_string()
            }
        }
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let inner: Vec<String> = arr.iter().map(compact_inline).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{k}={}", compact_inline(v)))
                .collect();
            inner.join(", ")
        }
    }
}
