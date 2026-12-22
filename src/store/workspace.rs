//! The `.maskwork/` workspace: revisions, branch refs, flock-atomic commits, labels, and previews.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use fs4::fs_std::FileExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::codecs::{DecodedVolume, StorageDtype, VolumeFormat};
use crate::error::{MaskctlError, Result};
use crate::geometry::{VoxelBox, now_iso};
use crate::store::chunk::hash_to_hex;
use crate::store::manifest::{ChangeStats, RevisionManifest};

pub const DEFAULT_WORKSPACE_DIR: &str = ".maskwork";
pub const DEFAULT_BRANCH: &str = "main";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LabelInfo {
    pub id: u16,
    pub name: String,
    pub color: [u8; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EditLock {
    pub max_deviation_mm: f64,
    pub reference_rev: u64,
    #[serde(default)]
    pub protect_labels: Vec<u16>,
    #[serde(default)]
    pub protect_selections: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    pub version: u32,
    pub source: String,
    pub source_format: VolumeFormat,
    pub source_dtype: StorageDtype,
    pub created: String,
    pub labels: BTreeMap<u16, LabelInfo>,
    pub lock: Option<EditLock>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct State {
    pub next_rev: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BranchRef {
    pub name: String,
    pub head: u64,
    #[serde(default)]
    pub redo: Vec<u64>,
    pub base: u64,
    pub owner: Option<String>,
    pub claim: Option<String>,
    pub updated: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RevisionMeta {
    pub rev: u64,
    pub tree_hash: String,
    pub parents: Vec<u64>,
    pub branch: String,
    pub owner: Option<String>,
    pub command: String,
    pub args: Value,
    pub timestamp: String,
    pub changed_chunks: usize,
    pub changed_voxels: u64,
    pub added: u64,
    pub removed: u64,
    pub relabeled: u64,
    pub changed_bbox: Option<VoxelBox>,
    pub label_deltas: BTreeMap<u16, i64>,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub result: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreviewRecord {
    pub id: String,
    pub branch: String,
    pub parent_rev: u64,
    pub command: String,
    pub args: Value,
    pub stats: ChangeStats,
    pub summary: String,
    #[serde(default)]
    pub message: Option<String>,
    pub metrics: Value,
    pub created: String,
    #[serde(default)]
    pub render_only_labels: Option<Vec<u16>>,
    #[serde(default)]
    pub verify_mode: Option<String>,
    #[serde(default)]
    pub preview_slice_axis: Option<usize>,
}

/// Deterministic high-contrast color palette for multi-label volumes.
pub fn default_label_color(id: u16) -> [u8; 3] {
    const PALETTE: &[[u8; 3]] = &[
        [135, 175, 225], // 1: steel blue
        [85, 220, 235],  // 2: bright cyan
        [232, 224, 210], // 3: warm ivory
        [240, 140, 80],  // 4: orange
        [130, 215, 130], // 5: green
        [195, 130, 235], // 6: lavender
        [250, 215, 85],  // 7: gold
        [235, 95, 115],  // 8: coral
        [85, 145, 245],  // 9: blue
        [155, 230, 210], // 10: mint
        [245, 165, 200], // 11: pink
        [200, 215, 90],  // 12: lime
    ];
    if id == 0 {
        return [24, 28, 34];
    }
    let idx = (id as usize - 1) % PALETTE.len();
    PALETTE[idx]
}

pub fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(val)?)
}

/// Write the whole file or leave what was there.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::Builder::new()
        .prefix(".tmp-")
        .tempfile_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    tmp.persist(path).map_err(|e| MaskctlError::Io(e.error))?;
    Ok(())
}

pub fn check_ref_name(name: &str, kind: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        || name.starts_with('.')
    {
        return Err(MaskctlError::usage(format!(
            "invalid {kind} name {name:?} (use 1..=64 of A-Z, a-z, 0-9, _, -, .)"
        )));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct Workspace {
    pub root: PathBuf,
    /// Message stored with every revision or preview this process writes.
    pub message: Option<String>,
}

impl Workspace {
    pub fn create(
        root: &Path,
        decoded: &DecodedVolume,
        source: &Path,
        extra_label_names: &BTreeMap<u16, String>,
        force: bool,
    ) -> Result<(Self, RevisionMeta, RevisionManifest)> {
        if root.exists() {
            if !force {
                return Err(MaskctlError::usage(format!(
                    "workspace {} already exists (pass --force to replace it)",
                    root.display()
                )));
            }
            fs::remove_dir_all(root)?;
        }
        fs::create_dir_all(root.join("objects"))?;
        fs::create_dir_all(root.join("revs"))?;
        fs::create_dir_all(root.join("refs/branches"))?;
        fs::create_dir_all(root.join("claims"))?;
        fs::create_dir_all(root.join("selections/shared"))?;
        fs::create_dir_all(root.join("selections/branches"))?;
        fs::create_dir_all(root.join("renders"))?;
        fs::create_dir_all(root.join("previews"))?;

        let ws = Self {
            root: root.to_path_buf(),
            message: None,
        };
        let manifest = RevisionManifest::from_voxel_buffer(
            &ws.objects_dir(),
            decoded.geometry.clone(),
            &decoded.voxels,
        )?;
        let present = manifest.label_stats(&ws.objects_dir())?;

        // Build complete label table from embedded Caret XML + CLI overrides + present IDs.
        let mut labels = BTreeMap::new();
        let mut all_ids: HashSet<u16> = present.keys().copied().collect();
        all_ids.extend(decoded.label_names.keys().copied());
        all_ids.extend(extra_label_names.keys().copied());
        for id in all_ids {
            if id == 0 {
                continue;
            }
            let name = extra_label_names
                .get(&id)
                .or_else(|| decoded.label_names.get(&id))
                .cloned()
                .unwrap_or_else(|| format!("label_{id}"));
            labels.insert(
                id,
                LabelInfo {
                    id,
                    name,
                    color: default_label_color(id),
                },
            );
        }

        let source_abs = fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
        let cfg = Config {
            version: 1,
            source: source_abs.to_string_lossy().to_string(),
            source_format: decoded.format,
            source_dtype: decoded.source_dtype,
            created: now_iso(),
            labels,
            lock: None,
        };
        write_json_atomic(&root.join("config.json"), &cfg)?;

        let meta = RevisionMeta {
            rev: 0,
            tree_hash: hash_to_hex(&manifest.tree_hash),
            parents: Vec::new(),
            branch: DEFAULT_BRANCH.to_string(),
            owner: None,
            command: "init".to_string(),
            args: json!({"input": source.to_string_lossy()}),
            timestamp: now_iso(),
            changed_chunks: manifest
                .chunks
                .iter()
                .filter(|c| c.has_any_nonzero())
                .count(),
            changed_voxels: present.values().map(|(c, _)| *c).sum(),
            added: present.values().map(|(c, _)| *c).sum(),
            removed: 0,
            relabeled: 0,
            changed_bbox: manifest.foreground_bbox(),
            label_deltas: present.iter().map(|(&k, (c, _))| (k, *c as i64)).collect(),
            summary: format!("init from {}", source.display()),
            message: None,
            result: json!({}),
        };

        let rev_dir = ws.rev_dir(0);
        fs::create_dir_all(&rev_dir)?;
        manifest.write_to_file(&rev_dir.join("manifest.bin"))?;
        write_json_atomic(&rev_dir.join("meta.json"), &meta)?;

        let main_ref = BranchRef {
            name: DEFAULT_BRANCH.to_string(),
            head: 0,
            redo: Vec::new(),
            base: 0,
            owner: None,
            claim: None,
            updated: now_iso(),
        };
        write_json_atomic(&ws.branch_path(DEFAULT_BRANCH), &main_ref)?;
        fs::write(root.join("refs/HEAD"), format!("{DEFAULT_BRANCH}\n"))?;
        write_json_atomic(&root.join("state.json"), &State { next_rev: 1 })?;

        Ok((ws, meta, manifest))
    }

    pub fn open(root: &Path) -> Result<Self> {
        if !root.join("config.json").is_file() || !root.join("state.json").is_file() {
            return Err(MaskctlError::workspace_not_found(format!(
                "no workspace at {} (run `maskctl init <input>` first)",
                root.display()
            )));
        }
        Ok(Self {
            root: root.to_path_buf(),
            message: None,
        })
    }

    // ------------------------------------------------------------------ paths

    pub fn objects_dir(&self) -> PathBuf {
        self.root.join("objects")
    }

    pub fn revs_dir(&self) -> PathBuf {
        self.root.join("revs")
    }

    pub fn rev_dir(&self, rev: u64) -> PathBuf {
        self.revs_dir().join(rev.to_string())
    }

    pub fn branch_path(&self, name: &str) -> PathBuf {
        self.root.join("refs/branches").join(format!("{name}.json"))
    }

    pub fn claims_dir(&self) -> PathBuf {
        self.root.join("claims")
    }

    pub fn renders_dir(&self) -> PathBuf {
        let p = self.root.join("renders");
        let _ = fs::create_dir_all(&p);
        p
    }

    pub fn previews_dir(&self) -> PathBuf {
        let p = self.root.join("previews");
        let _ = fs::create_dir_all(&p);
        p
    }

    pub fn shared_selections_dir(&self) -> PathBuf {
        let p = self.root.join("selections/shared");
        let _ = fs::create_dir_all(&p);
        p
    }

    pub fn branch_selections_dir(&self, branch: &str) -> PathBuf {
        let p = self.root.join("selections/branches").join(branch);
        let _ = fs::create_dir_all(&p);
        p
    }

    pub fn images_dir(&self) -> PathBuf {
        let p = self.root.join("images");
        let _ = fs::create_dir_all(&p);
        p
    }

    pub fn checks_path(&self) -> PathBuf {
        self.root.join("checks.json")
    }

    pub fn landmarks_path(&self) -> PathBuf {
        self.root.join("landmarks.json")
    }

    // ------------------------------------------------------------------ advisory lock

    /// Acquire the workspace advisory file lock for brief ref/config/claim transactions.
    pub fn with_lock<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce() -> Result<T>,
    {
        let lock_path = self.root.join(".lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        file.lock_exclusive()?;
        let res = f();
        let _ = FileExt::unlock(&file);
        res
    }

    // ------------------------------------------------------------------ config & state

    pub fn config(&self) -> Result<Config> {
        let text = fs::read_to_string(self.root.join("config.json"))?;
        Ok(serde_json::from_str(&text)?)
    }

    pub fn save_config(&self, cfg: &Config) -> Result<()> {
        write_json_atomic(&self.root.join("config.json"), cfg)
    }

    pub fn state(&self) -> Result<State> {
        let text = fs::read_to_string(self.root.join("state.json"))?;
        Ok(serde_json::from_str(&text)?)
    }

    pub fn save_state(&self, st: &State) -> Result<()> {
        write_json_atomic(&self.root.join("state.json"), st)
    }

    pub fn default_branch(&self) -> Result<String> {
        let p = self.root.join("refs/HEAD");
        if p.is_file() {
            let s = fs::read_to_string(p)?.trim().to_string();
            if !s.is_empty() {
                return Ok(s);
            }
        }
        Ok(DEFAULT_BRANCH.to_string())
    }

    pub fn set_default_branch(&self, name: &str) -> Result<()> {
        check_ref_name(name, "branch")?;
        if !self.branch_path(name).is_file() {
            return Err(MaskctlError::not_found(format!(
                "branch {name:?} does not exist"
            )));
        }
        fs::write(self.root.join("refs/HEAD"), format!("{name}\n"))?;
        Ok(())
    }

    pub fn resolve_branch(&self, requested: Option<&str>) -> Result<String> {
        let b = match requested {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => self.default_branch()?,
        };
        check_ref_name(&b, "branch")?;
        if !self.branch_path(&b).is_file() {
            return Err(MaskctlError::not_found(format!(
                "branch {b:?} does not exist (run `maskctl branch create {b}` first)"
            )));
        }
        Ok(b)
    }

    pub fn branch_ref(&self, name: &str) -> Result<BranchRef> {
        let p = self.branch_path(name);
        if !p.is_file() {
            return Err(MaskctlError::not_found(format!(
                "branch {name:?} does not exist"
            )));
        }
        Ok(serde_json::from_str(&fs::read_to_string(p)?)?)
    }

    pub fn save_branch_ref(&self, bref: &BranchRef) -> Result<()> {
        write_json_atomic(&self.branch_path(&bref.name), bref)
    }

    pub fn list_branch_refs(&self) -> Result<Vec<BranchRef>> {
        let dir = self.root.join("refs/branches");
        let mut out = Vec::new();
        if dir.is_dir() {
            for entry in fs::read_dir(dir)? {
                let path = entry?.path();
                if path.extension().and_then(|s| s.to_str()) == Some("json") {
                    let b: BranchRef = serde_json::from_str(&fs::read_to_string(&path)?)?;
                    out.push(b);
                }
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    // ------------------------------------------------------------------ labels

    pub fn label_names_map(&self) -> Result<BTreeMap<u16, String>> {
        let cfg = self.config()?;
        Ok(cfg.labels.into_iter().map(|(k, v)| (k, v.name)).collect())
    }

    pub fn label_name(&self, id: u16) -> String {
        if id == 0 {
            return "background".to_string();
        }
        self.config()
            .ok()
            .and_then(|c| c.labels.get(&id).map(|l| l.name.clone()))
            .unwrap_or_else(|| format!("label_{id}"))
    }

    pub fn label_color(&self, id: u16) -> [u8; 3] {
        self.config()
            .ok()
            .and_then(|c| c.labels.get(&id).map(|l| l.color))
            .unwrap_or_else(|| default_label_color(id))
    }

    /// Resolve a label specifier: integer ID (`"3"`), `"bg"`/`"background"`/`"0"`, or label name.
    pub fn resolve_label(&self, spec: &str) -> Result<u16> {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("bg") || trimmed.eq_ignore_ascii_case("background") {
            return Ok(0);
        }
        if let Ok(id) = trimmed.parse::<u16>() {
            return Ok(id);
        }
        let cfg = self.config()?;
        for (id, info) in &cfg.labels {
            if info.name.eq_ignore_ascii_case(trimmed) {
                return Ok(*id);
            }
        }
        Err(MaskctlError::not_found(format!(
            "unknown label {spec:?}; available labels: {:?}",
            cfg.labels
                .values()
                .map(|l| format!("{}:{}", l.id, l.name))
                .collect::<Vec<_>>()
        )))
    }

    /// Parse comma-separated label IDs/names or ranges (e.g. `"2,7"`, `"core,shell"`, `"1-3"`).
    pub fn resolve_label_list(&self, spec: &str) -> Result<Vec<u16>> {
        let mut out = Vec::new();
        for part in spec.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if let Some((a, b)) = p.split_once('-')
                && let (Ok(lo), Ok(hi)) = (a.trim().parse::<u16>(), b.trim().parse::<u16>())
                && lo <= hi
            {
                for id in lo..=hi {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
                continue;
            }
            let id = self.resolve_label(p)?;
            if !out.contains(&id) {
                out.push(id);
            }
        }
        if out.is_empty() {
            return Err(MaskctlError::usage("label list must not be empty"));
        }
        Ok(out)
    }

    // ------------------------------------------------------------------ revisions & DAG

    pub fn resolve_rev(&self, branch: &str, rev: Option<u64>) -> Result<u64> {
        match rev {
            Some(r) => {
                if !self.rev_dir(r).join("meta.json").is_file() {
                    return Err(MaskctlError::not_found(format!(
                        "revision {r} does not exist"
                    )));
                }
                Ok(r)
            }
            None => Ok(self.branch_ref(branch)?.head),
        }
    }

    pub fn meta(&self, rev: u64) -> Result<RevisionMeta> {
        let p = self.rev_dir(rev).join("meta.json");
        if !p.is_file() {
            return Err(MaskctlError::not_found(format!(
                "revision {rev} does not exist"
            )));
        }
        Ok(serde_json::from_str(&fs::read_to_string(p)?)?)
    }

    pub fn manifest(&self, rev: u64) -> Result<RevisionManifest> {
        let p = self.rev_dir(rev).join("manifest.bin");
        if !p.is_file() {
            return Err(MaskctlError::not_found(format!(
                "manifest for revision {rev} does not exist"
            )));
        }
        RevisionManifest::read_from_file(&p)
    }

    pub fn all_revisions(&self) -> Result<Vec<RevisionMeta>> {
        let mut ids: Vec<u64> = Vec::new();
        for entry in fs::read_dir(self.revs_dir())? {
            let name = entry?.file_name();
            if let Some(s) = name.to_str()
                && let Ok(id) = s.parse::<u64>()
            {
                ids.push(id);
            }
        }
        ids.sort_unstable();
        ids.into_iter().map(|id| self.meta(id)).collect()
    }

    /// Return primary-parent lineage `[rev, parent, grandparent, ..., 0]`.
    pub fn primary_ancestors(&self, rev: u64) -> Result<Vec<u64>> {
        let mut out = vec![rev];
        let mut cur = rev;
        while let Some(&p) = self.meta(cur)?.parents.first() {
            out.push(p);
            cur = p;
        }
        Ok(out)
    }

    /// Return all DAG ancestors of `rev` (following all merge parents), with shortest distance from `rev`.
    pub fn dag_ancestors(&self, rev: u64) -> Result<BTreeMap<u64, u32>> {
        let mut dist = BTreeMap::new();
        let mut queue = std::collections::VecDeque::new();
        dist.insert(rev, 0u32);
        queue.push_back(rev);
        while let Some(r) = queue.pop_front() {
            let d = dist[&r];
            for p in self.meta(r)?.parents {
                if let std::collections::btree_map::Entry::Vacant(e) = dist.entry(p) {
                    e.insert(d + 1);
                    queue.push_back(p);
                }
            }
        }
        Ok(dist)
    }

    /// Lowest common ancestor of `a` and `b` in the revision DAG.
    pub fn lca(&self, a: u64, b: u64) -> Result<u64> {
        let anc_a = self.dag_ancestors(a)?;
        let anc_b = self.dag_ancestors(b)?;
        anc_a
            .iter()
            .filter_map(|(&r, &da)| anc_b.get(&r).map(|&db| (da + db, r)))
            .min_by_key(|&(sum, r)| (sum, std::cmp::Reverse(r)))
            .map(|(_, r)| r)
            .ok_or_else(|| MaskctlError::Internal(format!("no common ancestor for {a} and {b}")))
    }

    /// Find any existing revision matching a given `tree_hash` hex string.
    pub fn find_rev_by_tree_hash(&self, tree_hash_hex: &str) -> Result<Option<u64>> {
        for m in self.all_revisions()? {
            if m.tree_hash == tree_hash_hex {
                return Ok(Some(m.rev));
            }
        }
        Ok(None)
    }

    // ------------------------------------------------------------------ stats cache

    pub fn stats(&self, rev: u64) -> Result<serde_json::Map<String, Value>> {
        let p = self.rev_dir(rev).join("stats.json");
        if !p.is_file() {
            return Ok(serde_json::Map::new());
        }
        let v: Value = serde_json::from_str(&fs::read_to_string(p)?)?;
        Ok(v.as_object().cloned().unwrap_or_default())
    }

    pub fn update_stats(&self, rev: u64, key: &str, value: Value) -> Result<()> {
        let mut map = self.stats(rev)?;
        map.insert(key.to_string(), value);
        write_json_atomic(&self.rev_dir(rev).join("stats.json"), &Value::Object(map))
    }

    // ------------------------------------------------------------------ atomic commit

    /// Atomically commit a new manifest onto `branch`, checking optimistic parent concurrency.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_manifest(
        &self,
        branch: &str,
        expected_parent: u64,
        extra_parents: &[u64],
        manifest: &RevisionManifest,
        stats: &ChangeStats,
        command: &str,
        args: Value,
        summary: String,
        result: Value,
    ) -> Result<RevisionMeta> {
        self.with_lock(|| {
            let mut bref = self.branch_ref(branch)?;
            if bref.head != expected_parent {
                return Err(MaskctlError::branch_head_moved(
                    format!(
                        "branch {branch:?} moved from revision {expected_parent} to {} while computing edit; retry on the updated head",
                        bref.head
                    ),
                    json!({
                        "branch": branch,
                        "expected_parent": expected_parent,
                        "actual_head": bref.head,
                    }),
                ));
            }

            let mut st = self.state()?;
            let rev = st.next_rev;
            st.next_rev += 1;

            let mut parents = vec![expected_parent];
            parents.extend_from_slice(extra_parents);

            let meta = RevisionMeta {
                rev,
                tree_hash: hash_to_hex(&manifest.tree_hash),
                parents,
                branch: branch.to_string(),
                owner: bref.owner.clone(),
                command: command.to_string(),
                args,
                timestamp: now_iso(),
                changed_chunks: stats.changed_chunks,
                changed_voxels: stats.changed_voxels,
                added: stats.added,
                removed: stats.removed,
                relabeled: stats.relabeled,
                changed_bbox: stats.changed_bbox,
                label_deltas: stats.label_deltas.clone(),
                summary,
                message: self.message.clone(),
                result,
            };

            let rdir = self.rev_dir(rev);
            fs::create_dir_all(&rdir)?;
            manifest.write_to_file(&rdir.join("manifest.bin"))?;
            write_json_atomic(&rdir.join("meta.json"), &meta)?;

            bref.head = rev;
            bref.redo.clear();
            bref.updated = now_iso();
            self.save_branch_ref(&bref)?;
            self.save_state(&st)?;
            Ok(meta)
        })
    }

    // ------------------------------------------------------------------ history navigation

    pub fn undo(&self, branch: &str) -> Result<(u64, u64)> {
        self.with_lock(|| {
            let mut bref = self.branch_ref(branch)?;
            let meta = self.meta(bref.head)?;
            let parent = meta.parents.first().copied().ok_or_else(|| {
                MaskctlError::usage("nothing to undo: branch head is the initial revision")
            })?;
            let old = bref.head;
            bref.redo.push(old);
            bref.head = parent;
            bref.updated = now_iso();
            self.save_branch_ref(&bref)?;
            Ok((old, parent))
        })
    }

    pub fn redo(&self, branch: &str) -> Result<(u64, u64)> {
        self.with_lock(|| {
            let mut bref = self.branch_ref(branch)?;
            let target = bref
                .redo
                .pop()
                .ok_or_else(|| MaskctlError::usage("nothing to redo on this branch"))?;
            let old = bref.head;
            bref.head = target;
            bref.updated = now_iso();
            self.save_branch_ref(&bref)?;
            Ok((old, target))
        })
    }

    pub fn checkout(&self, branch: &str, rev: u64) -> Result<(u64, u64)> {
        self.with_lock(|| {
            let _ = self.meta(rev)?;
            let mut bref = self.branch_ref(branch)?;
            let old = bref.head;
            bref.head = rev;
            bref.redo.clear();
            bref.updated = now_iso();
            self.save_branch_ref(&bref)?;
            Ok((old, rev))
        })
    }

    // ------------------------------------------------------------------ previews

    pub fn save_preview(&self, record: &PreviewRecord, manifest: &RevisionManifest) -> Result<()> {
        let pdir = self.previews_dir().join(&record.id);
        fs::create_dir_all(&pdir)?;
        manifest.write_to_file(&pdir.join("manifest.bin"))?;
        write_json_atomic(&pdir.join("record.json"), record)?;
        Ok(())
    }

    pub fn load_preview(&self, id: &str) -> Result<(PreviewRecord, RevisionManifest)> {
        check_ref_name(id, "preview")?;
        let pdir = self.previews_dir().join(id);
        let rpath = pdir.join("record.json");
        let mpath = pdir.join("manifest.bin");
        if !rpath.is_file() || !mpath.is_file() {
            return Err(MaskctlError::not_found(format!(
                "preview candidate {id:?} does not exist"
            )));
        }
        let rec: PreviewRecord = serde_json::from_str(&fs::read_to_string(rpath)?)?;
        let man = RevisionManifest::read_from_file(&mpath)?;
        Ok((rec, man))
    }

    pub fn next_render_path(&self, stem: &str) -> PathBuf {
        let dir = self.renders_dir();
        for idx in 1..100_000u32 {
            let p = dir.join(format!("{stem}-{idx:03}.png"));
            if !p.exists() {
                return p;
            }
        }
        dir.join(format!("{stem}.png"))
    }
}

/// Ensure a file exists and flush it safely.
#[allow(dead_code)]
fn _touch(p: &Path) -> Result<File> {
    Ok(OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(p)?)
}
