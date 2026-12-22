//! Parallel work on one volume: branches, spatial/label claims, 3-way voxel merge, and portable patches.

pub mod branch;
pub mod claim;
pub mod merge;
pub mod patch;

pub use branch::{
    BranchSummary, WorkspaceStatus, create_branch, delete_branch, list_branches, workspace_status,
};
pub use claim::{Claim, list_claims, release_claim, set_claim, verify_claim};
pub use merge::{MergeResult, MergeStrategy, merge_branch};
pub use patch::{apply_patch, export_patch};
