use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use maskctl::codecs::{DecodedVolume, StorageDtype, VolumeFormat, VoxelBuffer};
use maskctl::geometry::{VolumeGeometry, VoxelBox};
use maskctl::store::{RoiVolume, Workspace};
use maskctl::swarm::{
    MergeStrategy, apply_patch, create_branch, export_patch, merge_branch, set_claim, swarm_status,
    verify_claim,
};
use serde_json::json;

fn make_workspace(dir: &std::path::Path) -> Workspace {
    let dims = [48, 48, 48];
    let geom = VolumeGeometry::from_origin_spacing(dims, [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]).unwrap();
    let n = (dims[0] * dims[1] * dims[2]) as usize;
    let mut data = vec![0u8; n];
    for z in 10..38 {
        for y in 10..38 {
            for x in 10..38 {
                let idx = x + 48 * (y + 48 * z);
                data[idx] = if z < 20 { 2 } else { 3 };
            }
        }
    }
    let mut names = BTreeMap::new();
    names.insert(2, "teeth".to_string());
    names.insert(3, "skull".to_string());
    let decoded = DecodedVolume {
        format: VolumeFormat::NiftiGz,
        geometry: geom,
        voxels: VoxelBuffer::U8(data),
        label_names: names,
        source_dtype: StorageDtype::U8,
    };
    let (ws, _, _) = Workspace::create(
        &dir.join(".maskwork"),
        &decoded,
        dir,
        &BTreeMap::new(),
        true,
    )
    .unwrap();
    ws
}

#[test]
fn swarm_claims_parallel_branches_and_3way_merge() {
    let dir = tempfile::tempdir().unwrap();
    let ws = Arc::new(make_workspace(dir.path()));

    // Non-overlapping claims: vault (z=24..47, label 3) vs teeth (z=0..23, label 2)
    set_claim(
        &ws,
        "vault",
        "worker-vault".into(),
        Some(VoxelBox::new([0, 0, 24], [47, 47, 47]).unwrap()),
        vec![3],
        false,
    )
    .unwrap();
    set_claim(
        &ws,
        "teeth",
        "worker-teeth".into(),
        Some(VoxelBox::new([0, 0, 0], [47, 47, 23]).unwrap()),
        vec![2],
        false,
    )
    .unwrap();

    // Overlapping claim should be rejected.
    let err = set_claim(
        &ws,
        "overlap",
        "worker-bad".into(),
        Some(VoxelBox::new([0, 0, 20], [47, 47, 30]).unwrap()),
        vec![3],
        false,
    )
    .unwrap_err();
    assert_eq!(err.code(), "claim_overlap");

    create_branch(
        &ws,
        "vault",
        None,
        Some("worker-vault".into()),
        Some("vault".into()),
    )
    .unwrap();
    create_branch(
        &ws,
        "teeth",
        None,
        Some("worker-teeth".into()),
        Some("teeth".into()),
    )
    .unwrap();

    // Concurrent edits from two threads on separate branches!
    let ws1 = Arc::clone(&ws);
    let ws2 = Arc::clone(&ws);
    let t1 = thread::spawn(move || {
        let head = ws1.resolve_rev("vault", None).unwrap();
        let man = ws1.manifest(head).unwrap();
        let bb = VoxelBox::new([12, 12, 34], [18, 18, 36]).unwrap();
        let mut roi = man.load_roi(&ws1.objects_dir(), bb).unwrap();
        roi.data.fill(0);
        let (next, stats) = man.apply_roi(&ws1.objects_dir(), &roi).unwrap();
        verify_claim(&ws1, "vault", &stats).unwrap();
        ws1.commit_manifest(
            "vault",
            head,
            &[],
            &next,
            &stats,
            "test",
            json!({}),
            "vault edit".into(),
            json!({}),
        )
        .unwrap();
    });
    let t2 = thread::spawn(move || {
        let head = ws2.resolve_rev("teeth", None).unwrap();
        let man = ws2.manifest(head).unwrap();
        let bb = VoxelBox::new([12, 12, 12], [18, 18, 14]).unwrap();
        let mut roi = man.load_roi(&ws2.objects_dir(), bb).unwrap();
        roi.data.fill(0);
        let (next, stats) = man.apply_roi(&ws2.objects_dir(), &roi).unwrap();
        verify_claim(&ws2, "teeth", &stats).unwrap();
        ws2.commit_manifest(
            "teeth",
            head,
            &[],
            &next,
            &stats,
            "test",
            json!({}),
            "teeth edit".into(),
            json!({}),
        )
        .unwrap();
    });
    t1.join().unwrap();
    t2.join().unwrap();

    // Claim violation check: vault worker editing z=12..14 must be rejected!
    {
        let head = ws.resolve_rev("vault", None).unwrap();
        let man = ws.manifest(head).unwrap();
        let bb = VoxelBox::new([12, 12, 12], [14, 14, 14]).unwrap();
        let mut roi = RoiVolume::empty(bb);
        roi.data.fill(3);
        let (_, stats) = man.apply_roi(&ws.objects_dir(), &roi).unwrap();
        let err = verify_claim(&ws, "vault", &stats).unwrap_err();
        assert_eq!(err.code(), "claim_violation");
    }

    let st = swarm_status(&ws, "main").unwrap();
    assert_eq!(st.branches.len(), 3);
    assert!(st.dirty_chunk_overlaps.is_empty());

    // Merge both branches cleanly into main!
    let m1 = merge_branch(&ws, "vault", "main", MergeStrategy::Fail, false).unwrap();
    assert!(m1.merged && m1.conflict_voxels == 0 && m1.new_rev.is_some());
    let m2 = merge_branch(&ws, "teeth", "main", MergeStrategy::Fail, false).unwrap();
    assert!(m2.merged && m2.conflict_voxels == 0 && m2.new_rev.is_some());

    // Verify both edits exist on main head.
    let final_man = ws.manifest(ws.resolve_rev("main", None).unwrap()).unwrap();
    let v_check = final_man
        .load_roi(
            &ws.objects_dir(),
            VoxelBox::new([15, 15, 35], [15, 15, 35]).unwrap(),
        )
        .unwrap();
    let t_check = final_man
        .load_roi(
            &ws.objects_dir(),
            VoxelBox::new([15, 15, 13], [15, 15, 13]).unwrap(),
        )
        .unwrap();
    assert_eq!(v_check.data[0], 0);
    assert_eq!(t_check.data[0], 0);
}

#[test]
fn voxel_conflict_detection_and_patch_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let ws = make_workspace(dir.path());
    create_branch(&ws, "b1", None, None, None).unwrap();
    create_branch(&ws, "b2", None, None, None).unwrap();

    // Both b1 and b2 edit the exact same voxel (20,20,25) to different values -> conflict!
    let bb = VoxelBox::new([20, 20, 25], [22, 22, 27]).unwrap();
    for (br, val) in [("b1", 0u16), ("b2", 5u16)] {
        let head = ws.resolve_rev(br, None).unwrap();
        let man = ws.manifest(head).unwrap();
        let mut roi = man.load_roi(&ws.objects_dir(), bb).unwrap();
        roi.data.fill(val);
        let (next, stats) = man.apply_roi(&ws.objects_dir(), &roi).unwrap();
        ws.commit_manifest(
            br,
            head,
            &[],
            &next,
            &stats,
            "test",
            json!({}),
            br.into(),
            json!({}),
        )
        .unwrap();
    }

    merge_branch(&ws, "b1", "main", MergeStrategy::Fail, false).unwrap();
    let conflict = merge_branch(&ws, "b2", "main", MergeStrategy::Fail, false).unwrap();
    assert!(!conflict.merged);
    assert_eq!(conflict.conflict_voxels, 27);
    assert_eq!(conflict.conflict_bbox, Some(bb));

    // Resolve with Theirs succeeds.
    let resolved = merge_branch(&ws, "b2", "main", MergeStrategy::Theirs, false).unwrap();
    assert!(resolved.merged && resolved.new_rev.is_some());

    // Portable .maskpatch round-trip into an isolated second workspace!
    let patch_path = dir.path().join("b1.maskpatch");
    let b1_head = ws.resolve_rev("b1", None).unwrap();
    let exp = export_patch(&ws, "b1", 0, b1_head, &patch_path).unwrap();
    assert_eq!(exp.changed_voxels, 27);

    let dir2 = tempfile::tempdir().unwrap();
    let ws2 = make_workspace(dir2.path());
    let app = apply_patch(&ws2, "main", &patch_path, MergeStrategy::Fail, false).unwrap();
    assert!(app.applied && app.changed_voxels == 27 && app.conflict_voxels == 0);
}
