//! Content-addressed `32^3` voxel chunks, manifests, and atomic `.maskwork/` workspace storage.

pub mod chunk;
pub mod manifest;
pub mod workspace;

pub use chunk::{CHUNK_SIZE, CHUNK_VOXELS, ChunkData, ChunkSummary};
pub use manifest::{ChangeStats, ManifestChunk, RevisionManifest, RoiVolume};
pub use workspace::{
    AnatomyLock, BranchRef, Config, DEFAULT_WORKSPACE_DIR, LabelInfo, PreviewRecord, RevisionMeta,
    Workspace, default_label_color,
};
