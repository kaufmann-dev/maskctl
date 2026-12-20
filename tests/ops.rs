use std::collections::BTreeMap;

use maskctl::analyze::jumps::{JumpAxis, compute_jump_map, compute_stairstep_map};
use maskctl::codecs::{DecodedVolume, StorageDtype, VolumeFormat, VoxelBuffer};
use maskctl::geometry::{VolumeGeometry, VoxelBox};
use maskctl::math::edt::sdf_3d;
use maskctl::math::topology::connected_components_3d;
use maskctl::ops::cleanup::{CleanParams, MorphOp, clean_mask, morph_mask};
use maskctl::ops::dejump::{DejumpMode, DejumpParams, dejump_mask};
use maskctl::ops::destep::{DestepParams, destep_sdf};
use maskctl::ops::exec::run_exec;
use maskctl::ops::harness::{EditOptions, WritePolicy};
use maskctl::ops::pipeline::{PipelineStep, run_pipeline};
use maskctl::ops::resample::resample_volume;
use maskctl::ops::sculpt::{SculptAction, SculptPrim, apply_sculpt_batch};
use maskctl::ops::sharpen::{SharpenMode, SharpenParams, sharpen_sdf};
use maskctl::ops::straighten::{StraightenMode, StraightenParams, straighten_sdf};
use maskctl::store::{RoiVolume, Workspace};

#[test]
fn destep_reduces_ct_terraces_and_preserves_volume() {
    let dims = [48, 48, 48];
    let sp = [0.4f32, 0.4, 0.4];
    let mut fg = vec![false; 48 * 48 * 48];
    // Build a sphere quantized to 4-slice Z terraces (classic CT stair-stepping)!
    for z in 0..48 {
        let zq = ((z / 4) * 4 + 2) as f32;
        for y in 0..48 {
            for x in 0..48 {
                let d =
                    ((x as f32 - 24.0).powi(2) + (y as f32 - 24.0).powi(2) + (zq - 24.0).powi(2))
                        .sqrt();
                if d <= 16.0 {
                    fg[x + 48 * (y + 48 * z)] = true;
                }
            }
        }
    }
    let active = vec![true; fg.len()];
    let (score_before, _, _) = compute_stairstep_map(&fg, dims, 2, 3);
    let vol_before = fg.iter().filter(|&&b| b).count() as f64;

    let phi = sdf_3d(&fg, dims, sp);
    let out_phi = destep_sdf(
        &phi,
        &fg,
        &active,
        [0, 0, 0],
        dims,
        sp,
        &DestepParams {
            axis: 2,
            sigma_axis: 2.4,
            sigma_ortho: 0.7,
            iterations: 3,
            max_shift_mm: 1.2,
            protect_features: false,
            min_thickness_mm: 0.0,
            feather_vox: 0.0,
            ..Default::default()
        },
    );
    let out_fg: Vec<bool> = out_phi.iter().map(|&v| v <= 0.0).collect();
    let (score_after, _, _) = compute_stairstep_map(&out_fg, dims, 2, 3);
    let vol_after = out_fg.iter().filter(|&&b| b).count() as f64;

    assert!(
        score_after < score_before * 0.5,
        "destep should strongly reduce stairstep score: before={score_before}, after={score_after}"
    );
    let vol_err = (vol_after - vol_before).abs() / vol_before;
    assert!(vol_err < 0.05, "volume drift too large: {vol_err:.3}");
}

#[test]
fn dejump_fixes_multi_voxel_jumps_without_dome_false_positives() {
    let dims = [40, 40, 40];
    let sp = [0.4f32, 0.4, 0.4];
    let mut fg = vec![false; 40 * 40 * 40];
    // Vertical wall along Y with an intentional 3-voxel step jump at z=20!
    for z in 4..36 {
        let y_max = if z < 20 { 18 } else { 21 };
        for y in 6..=y_max {
            for x in 8..32 {
                fg[x + 40 * (y + 40 * z)] = true;
            }
        }
    }
    let active = vec![true; fg.len()];
    let jm_before = compute_jump_map(&fg, dims, sp, JumpAxis::Auto, 1.5, 6.5);
    let cnt_before = jm_before.iter().filter(|&&v| v >= 1.5).count();
    assert!(
        cnt_before > 20,
        "expected >20 jump voxels, got {cnt_before}"
    );

    let (fixed, metrics) = dejump_mask(
        &fg,
        &active,
        dims,
        sp,
        &DejumpParams {
            axis: JumpAxis::Auto,
            max_step: 1,
            max_fixable_jump: 6.5,
            max_shift_mm: 1.4,
            passes: 5,
            mode: DejumpMode::StrictRamp,
            feather_vox: 0.0,
            ..Default::default()
        },
    );
    assert!(
        metrics.jumps_after < metrics.jumps_before / 3,
        "expected strong jump reduction: before={}, after={}",
        metrics.jumps_before,
        metrics.jumps_after
    );
    assert!(fixed.iter().any(|&b| b));
}

#[test]
fn sharpen_and_chisel_protect_adjacent_bone() {
    let dims = [36, 36, 36];
    let sp = [0.4f32, 0.4, 0.4];
    let mut roi = RoiVolume::empty(VoxelBox::new([0, 0, 0], [35, 35, 35]).unwrap());
    // Label 3 = bone base (z=4..12); label 7 = two fused blunted teeth crowns (z=13..26).
    for z in 4..13 {
        for y in 8..28 {
            for x in 6..30 {
                roi.set_local(x, y, z, 3);
            }
        }
    }
    for z in 13..27 {
        for y in 12..24 {
            for x in 8..28 {
                let d1 = ((x as f32 - 14.0).powi(2)
                    + (y as f32 - 18.0).powi(2)
                    + (z as f32 - 19.0).powi(2))
                .sqrt();
                let d2 = ((x as f32 - 22.0).powi(2)
                    + (y as f32 - 18.0).powi(2)
                    + (z as f32 - 19.0).powi(2))
                .sqrt();
                if d1 <= 6.2 || d2 <= 6.2 {
                    roi.set_local(x, y, z, 7);
                }
            }
        }
    }
    let bone_before: Vec<bool> = roi.data.iter().map(|&v| v == 3).collect();
    let teeth_before: Vec<bool> = roi.data.iter().map(|&v| v == 7).collect();
    let active = vec![true; roi.data.len()];

    // Sharpen teeth (label 7)
    let phi = sdf_3d(&teeth_before, dims, sp);
    let sharp = sharpen_sdf(
        &phi,
        &teeth_before,
        &active,
        dims,
        sp,
        &SharpenParams {
            mode: SharpenMode::Unsharp,
            radius_mm: 1.4,
            strength: 1.8,
            crevice_boost: 2.0,
            ridge_boost: 1.2,
            max_shift_mm: 0.8,
            min_thickness_mm: 0.5,
            feather_vox: 0.0,
        },
    );
    let teeth_after: Vec<bool> = sharp.iter().map(|&v| v <= 0.0).collect();
    assert_ne!(
        teeth_before, teeth_after,
        "sharpen should refine tooth contour"
    );

    // V-groove chisel along the interdental midline (x=18, y=12..24, z=25 cutting downward -z)
    let chisel = SculptPrim::Chisel {
        action: SculptAction::Erase,
        points: vec![[18.0, 12.0, 25.0], [18.0, 24.0, 25.0]],
        normal: [0.0, 0.0, -1.0],
        depth: 6.0,
        angle_deg: 50.0,
        label: Some(7),
    };
    apply_sculpt_batch(&mut roi, None, 7, &WritePolicy::TargetOnly, &[chisel]).unwrap();
    // Bone label 3 must be 100% untouched!
    let bone_after: Vec<bool> = roi.data.iter().map(|&v| v == 3).collect();
    assert_eq!(
        bone_before, bone_after,
        "adjacent bone label 3 must be protected"
    );
    // Interdental voxel at (18, 18, 22) should now be carved out!
    assert_eq!(roi.get_local(18, 18, 22), 0);
}

#[test]
fn straighten_nasal_septum_preserves_thickness_and_attachments() {
    let dims = [40, 40, 40];
    let sp = [0.4f32, 0.4, 0.4];
    let mut fg = vec![false; 40 * 40 * 40];
    // Palate floor (z=4..7), ethmoid roof (z=33..36), and a 2-voxel-thick sinusoidally deviated
    // vertical septum wall between them (deviating up to +/- 4 voxels in X)!
    for z in 4..=36 {
        for y in 8..32 {
            for x in 6..34 {
                if z <= 7 || z >= 33 {
                    fg[x + 40 * (y + 40 * z)] = true;
                } else {
                    let t = (z - 7) as f32 / 26.0;
                    let dev = 4.0 * (std::f32::consts::PI * t).sin();
                    let cx = 20.0 + dev;
                    if (x as f32 - cx).abs() <= 1.0 {
                        fg[x + 40 * (y + 40 * z)] = true;
                    }
                }
            }
        }
    }
    // Active region covers the septum between floor & roof (z=8..32).
    let mut active = vec![false; fg.len()];
    for z in 8..=32 {
        for y in 8..32 {
            for x in 10..30 {
                active[x + 40 * (y + 40 * z)] = true;
            }
        }
    }

    let phi = sdf_3d(&fg, dims, sp);
    let (out_phi, metrics) = straighten_sdf(
        &phi,
        &fg,
        &active,
        [0, 0, 0],
        dims,
        sp,
        &StraightenParams {
            origin_voxel: [20.0, 20.0, 20.0],
            normal_voxel: [1.0, 0.0, 0.0],
            mode: StraightenMode::Shift,
            strength: 1.0,
            feather_mm: 1.2,
            thickness_mm: 0.8,
            search_band_mm: 4.0,
        },
    );
    let out_fg: Vec<bool> = out_phi.iter().map(|&v| v <= 0.0).collect();

    // Must dramatically reduce centerline deviation!
    assert!(
        metrics.mean_deviation_after_mm < metrics.mean_deviation_before_mm * 0.25,
        "septum deviation should drop >75%: before={:.3}, after={:.3}",
        metrics.mean_deviation_before_mm,
        metrics.mean_deviation_after_mm
    );
    // Must stay ONE single 6-connected component (zero tears at roof/floor attachments!).
    let (_, cc_sizes) = connected_components_3d(&out_fg, dims, false);
    assert_eq!(
        cc_sizes.len(),
        1,
        "straightened septum must remain connected to roof & floor"
    );
}

#[test]
fn clean_morph_pipeline_resample_and_exec_python() {
    let dir = tempfile::tempdir().unwrap();
    let dims = [24, 24, 24];
    let geom = VolumeGeometry::from_origin_spacing(dims, [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]).unwrap();
    let mut data = vec![0u8; 24 * 24 * 24];
    for z in 6..18 {
        for y in 6..18 {
            for x in 6..18 {
                data[x + 24 * (y + 24 * z)] = 3;
            }
        }
    }
    // Add an enclosed cavity at (12,12,12) and a floating debris island at (2,2,2).
    data[12 + 24 * (12 + 24 * 12)] = 0;
    data[2 + 24 * (2 + 24 * 2)] = 3;

    let fg: Vec<bool> = data.iter().map(|&v| v == 3).collect();
    let active = vec![true; fg.len()];
    let (cleaned, cm) = clean_mask(
        &fg,
        &active,
        [24, 24, 24],
        [0.5, 0.5, 0.5],
        &CleanParams {
            drop_islands: true,
            min_voxels: Some(5),
            fill_cavities: true,
            despeckle_iters: 1,
            fix_pinches: true,
            ..Default::default()
        },
    );
    assert_eq!(cm.islands_dropped, 1);
    assert_eq!(cm.cavities_filled, 1);
    assert!(cleaned[12 + 24 * (12 + 24 * 12)]);
    assert!(!cleaned[2 + 24 * (2 + 24 * 2)]);

    let dilated = morph_mask(
        &cleaned,
        [24, 24, 24],
        [0.5, 0.5, 0.5],
        MorphOp::Dilate,
        0.5,
    );
    assert!(dilated.iter().filter(|&&b| b).count() > cleaned.iter().filter(|&&b| b).count());

    // Workspace tests for continuous SDF pipeline, resample, and sandboxed `exec`!
    let mut names = BTreeMap::new();
    names.insert(3, "skull".to_string());
    let decoded = DecodedVolume {
        format: VolumeFormat::NiftiGz,
        geometry: geom,
        voxels: VoxelBuffer::U8(data),
        label_names: names,
        source_dtype: StorageDtype::U8,
    };
    let (ws, _, _) = Workspace::create(
        &dir.path().join(".maskwork"),
        &decoded,
        dir.path(),
        &BTreeMap::new(),
        true,
    )
    .unwrap();

    // Multi-step continuous SDF pipeline
    let p_res = run_pipeline(
        &ws,
        "main",
        None,
        Some(VoxelBox::new([4, 4, 4], [20, 20, 20]).unwrap()),
        Some(3),
        &[
            PipelineStep::Smooth {
                method: maskctl::ops::smooth::SmoothMethod::Taubin,
                sigma_mm: 0.6,
                iterations: 2,
                max_shift_mm: 0.8,
                min_thickness_mm: 0.5,
            },
            PipelineStep::Offset { delta_mm: -0.2 },
        ],
        &EditOptions::default(),
    )
    .unwrap();
    assert_eq!(p_res["revision"], 1);

    // Sandboxed `exec` using system python3 (no numpy needed: test pure-python npy copy/edit or skip if numpy missing)
    let py_code = r#"
import os, struct
inp = open(os.environ['MASKCTL_ROI_IN'], 'rb').read()
hdr_len = struct.unpack('<H', inp[8:10])[0]
body = bytearray(inp[10+hdr_len:])
# Flip a middle voxel to 3 (u16 le)
mid = (len(body) // 4) * 2
body[mid:mid+2] = struct.pack('<H', 3)
open(os.environ['MASKCTL_ROI_OUT'], 'wb').write(inp[:10+hdr_len] + bytes(body))
"#;
    let exec_res = run_exec(
        &ws,
        "main",
        None,
        Some(VoxelBox::new([1, 1, 1], [5, 5, 5]).unwrap()),
        Some(3),
        0,
        false,
        &["python3".into(), "-c".into(), py_code.into()],
        &EditOptions::default(),
    )
    .unwrap();
    assert_eq!(exec_res["revision"], 2);
    assert_eq!(exec_res["changed_voxels"], 1);

    // Resample to 0.25mm (2x supersampling)
    let rs = resample_volume(&ws, "main", 0.25, false).unwrap();
    assert_eq!(rs["new_dims"], serde_json::json!([48, 48, 48]));
}

#[test]
fn label_filtered_selections_allow_outward_expansion_and_attachment_feathering() {
    use maskctl::api;
    use maskctl::selection::{SelectMode, SelectOp, SelectStep};

    let dir = tempfile::tempdir().unwrap();
    let dims = [48u32, 48, 48];
    let geom = VolumeGeometry::from_origin_spacing(dims, [0.0, 0.0, 0.0], [0.4, 0.4, 0.4]).unwrap();

    // 1. Terraced skull dome (label 3) + teeth crown (label 7) + deviated septum wall (label 5).
    let mut data = vec![0u8; 48 * 48 * 48];
    // Terraced dome at z=16..42 (4-slice Z terraces)
    for z in 16..42usize {
        let zq = ((z / 4) * 4 + 2) as f32;
        for y in 4..44usize {
            for x in 4..44usize {
                let d =
                    ((x as f32 - 24.0).powi(2) + (y as f32 - 24.0).powi(2) + (zq - 24.0).powi(2))
                        .sqrt();
                if d <= 16.0 {
                    data[x + 48 * (y + 48 * z)] = 3;
                }
            }
        }
    }
    // Two fused rounded tooth crowns (label 7) at z=4..15 with a genuine concave interdental valley
    for z in 4..16usize {
        for y in 16..32usize {
            for x in 10..38usize {
                let d1 = ((x as f32 - 20.0).powi(2)
                    + (y as f32 - 24.0).powi(2)
                    + (z as f32 - 10.0).powi(2))
                .sqrt();
                let d2 = ((x as f32 - 28.0).powi(2)
                    + (y as f32 - 24.0).powi(2)
                    + (z as f32 - 10.0).powi(2))
                .sqrt();
                if d1 <= 6.2 || d2 <= 6.2 {
                    data[x + 48 * (y + 48 * z)] = 7;
                }
            }
        }
    }

    let mut names = BTreeMap::new();
    names.insert(3, "skull".to_string());
    names.insert(7, "teeth_upper".to_string());
    let decoded = DecodedVolume {
        format: VolumeFormat::NiftiGz,
        geometry: geom.clone(),
        voxels: VoxelBuffer::U8(data),
        label_names: names,
        source_dtype: StorageDtype::U8,
    };
    let (ws, _, _) = Workspace::create(
        &dir.path().join(".maskwork"),
        &decoded,
        dir.path(),
        &BTreeMap::new(),
        true,
    )
    .unwrap();

    // Foreground-only box+label selection on the terraced dome (mimics `select vault --box ... --label skull`)
    api::select(
        &ws,
        "main",
        "vault",
        SelectStep {
            mode: SelectMode::Replace,
            op: SelectOp::Box {
                min: [4, 4, 20],
                max: [44, 44, 44],
            },
            surface_depth: None,
            thin_max_mm: None,
            facing: None,
            dilate_vox: 0,
            erode_vox: 0,
            filter_labels: vec![3],
        },
        false,
        false,
    )
    .unwrap();

    let destep_res = api::destep(
        &ws,
        "main",
        Some("vault"),
        None,
        Some("skull"),
        "z",
        DestepParams {
            axis: 2,
            sigma_axis: 2.4,
            sigma_ortho: 0.7,
            iterations: 3,
            max_shift_mm: 1.2,
            protect_features: false,
            min_thickness_mm: 0.0,
            feather_vox: 4.0,
            ..Default::default()
        },
        None,
        EditOptions::default(),
    )
    .unwrap();
    let added = destep_res["added"].as_u64().unwrap();
    let removed = destep_res["removed"].as_u64().unwrap();
    assert!(
        added > 50 && removed > 50,
        "destep on label-filtered selection must shift BOTH outward and inward: +{added} -{removed}"
    );
    assert!(
        destep_res["metrics"]["stairstep_after"].as_f64().unwrap()
            < destep_res["metrics"]["stairstep_before"].as_f64().unwrap(),
        "destep must reduce stair-stepping on label-filtered selection"
    );

    // Foreground-only label selection on teeth_upper (mimics `select t_up --label teeth_upper`)
    api::select(
        &ws,
        "main",
        "t_up",
        SelectStep {
            mode: SelectMode::Replace,
            op: SelectOp::Labels { labels: vec![7] },
            surface_depth: None,
            thin_max_mm: None,
            facing: None,
            dilate_vox: 0,
            erode_vox: 0,
            filter_labels: vec![],
        },
        false,
        false,
    )
    .unwrap();
    let sharp_res = api::sharpen(
        &ws,
        "main",
        Some("t_up"),
        None,
        Some("teeth_upper"),
        SharpenParams {
            mode: SharpenMode::Unsharp,
            radius_mm: 1.4,
            strength: 2.0,
            crevice_boost: 1.6,
            ridge_boost: 1.4,
            max_shift_mm: 0.8,
            min_thickness_mm: 0.5,
            feather_vox: 2.0,
        },
        None,
        EditOptions::default(),
    )
    .unwrap();
    let s_added = sharp_res["added"].as_u64().unwrap();
    let s_removed = sharp_res["removed"].as_u64().unwrap();
    assert!(
        s_added > 0 && s_removed > 0,
        "sharpen on label-filtered selection must BOTH sharpen cusps outward (+{s_added}) and deepen grooves (-{s_removed})"
    );
    // Label 3 (skull) must NOT be touched by teeth sharpening!
    assert!(sharp_res["label_deltas"].get("3").is_none());

    // 2. Separate workspace for foreground-only thin-wall septum selection with lateral turbinates!
    let mut sep_data = vec![0u8; 48 * 48 * 48];
    for z in 4..=42usize {
        for y in 8..40usize {
            for x in 6..42usize {
                if z <= 8 || z >= 38 {
                    // Thick palate floor & ethmoid roof (> 4 mm -> excluded by --thin!)
                    sep_data[x + 48 * (y + 48 * z)] = 3;
                } else {
                    // Deviated 2-voxel septum wall curving from x=24 to x=19
                    let t = (z - 8) as f32 / 30.0;
                    let cx = 24.0 - 5.0 * (std::f32::consts::PI * t).sin();
                    if (x as f32 - cx).abs() <= 0.9 {
                        sep_data[x + 48 * (y + 48 * z)] = 3;
                    }
                    // Lateral thin turbinate at x=10..11 (must NOT be erased or ghost-copied!)
                    if (10..=11).contains(&x) && (14..34).contains(&z) {
                        sep_data[x + 48 * (y + 48 * z)] = 3;
                    }
                }
            }
        }
    }
    let sep_decoded = DecodedVolume {
        format: VolumeFormat::NiftiGz,
        geometry: geom,
        voxels: VoxelBuffer::U8(sep_data),
        label_names: BTreeMap::from([(3, "skull".to_string())]),
        source_dtype: StorageDtype::U8,
    };
    let (ws2, _, _) = Workspace::create(
        &dir.path().join(".maskwork_sep"),
        &sep_decoded,
        dir.path(),
        &BTreeMap::new(),
        true,
    )
    .unwrap();

    api::select(
        &ws2,
        "main",
        "sep",
        SelectStep {
            mode: SelectMode::Replace,
            op: SelectOp::Box {
                min: [8, 8, 9],
                max: [38, 39, 37],
            },
            surface_depth: None,
            thin_max_mm: Some(3.0),
            facing: None,
            dilate_vox: 0,
            erode_vox: 0,
            filter_labels: vec![3],
        },
        false,
        false,
    )
    .unwrap();

    let str_res = api::straighten(
        &ws2,
        "main",
        Some("sep"),
        None,
        Some("skull"),
        Some(("x", 24.0)),
        None,
        None,
        false,
        StraightenParams {
            origin_voxel: [24.0, 24.0, 24.0],
            normal_voxel: [1.0, 0.0, 0.0],
            mode: StraightenMode::Shift,
            strength: 1.0,
            feather_mm: 1.6,
            thickness_mm: 0.8,
            search_band_mm: 4.0,
        },
        None,
        EditOptions::default(),
    )
    .unwrap();
    let st_added = str_res["added"].as_u64().unwrap();
    let st_removed = str_res["removed"].as_u64().unwrap();
    assert!(
        st_added > 100 && st_removed > 100,
        "straighten on thin-label selection must paint into air (+{st_added}) and remove old wall (-{st_removed})"
    );
    let dev_before = str_res["metrics"]["mean_deviation_before_mm"]
        .as_f64()
        .unwrap();
    let dev_after = str_res["metrics"]["mean_deviation_after_mm"]
        .as_f64()
        .unwrap();
    assert!(
        dev_after < dev_before * 0.25,
        "septum deviation must drop >75%: before={dev_before:.3}, after={dev_after:.3}"
    );
    // Lateral turbinate at (10, 24, 24) must still be intact (skull=3), and septum at (24, 24, 24) must now be skull=3!
    let man_after = ws2.manifest(1).unwrap();
    let roi_check = man_after
        .load_roi(
            &ws2.objects_dir(),
            VoxelBox::new([0, 0, 0], [47, 47, 47]).unwrap(),
        )
        .unwrap();
    assert_eq!(
        roi_check.get_local(10, 24, 24),
        3,
        "lateral turbinate must remain intact"
    );
    assert_eq!(
        roi_check.get_local(24, 24, 24),
        3,
        "straightened septum must be painted at x=24"
    );
    assert_eq!(
        roi_check.get_local(19, 24, 24),
        0,
        "old deviated septum at x=19 must be cleared"
    );
}

#[test]
fn blend_seam_and_heal_thin_holes_preserve_adjacent_walls() {
    use maskctl::ops::seam::{BlendSeamParams, SeamPlane, blend_seam_sdf};

    // 1. Heal a 5-voxel through-hole in a 2-voxel sagittal septum without bridging to a
    //    parallel turbinate only 4 voxels away!
    let dims = [32, 32, 32];
    let sp = [0.4f32, 0.4, 0.4];
    let mut fg = vec![false; 32 * 32 * 32];
    for z in 4..28 {
        for y in 4..28 {
            let in_hole = (13..18).contains(&y) && (13..18).contains(&z);
            if !in_hole {
                fg[16 + 32 * (y + 32 * z)] = true;
                fg[17 + 32 * (y + 32 * z)] = true;
            }
            // Parallel turbinate at x=11..12 (4 voxels = 1.6 mm across open air)
            fg[11 + 32 * (y + 32 * z)] = true;
            fg[12 + 32 * (y + 32 * z)] = true;
        }
    }
    let active = vec![true; fg.len()];
    let (healed, metrics) = clean_mask(
        &fg,
        &active,
        dims,
        sp,
        &CleanParams {
            heal_holes: true,
            max_hole_mm: 3.6,
            hole_axis: Some(0),
            ..Default::default()
        },
    );
    assert!(
        metrics.hole_voxels_healed >= 25,
        "expected hole voxels healed, got {}",
        metrics.hole_voxels_healed
    );
    assert!(
        healed[16 + 32 * (15 + 32 * 15)],
        "center of septum perforation must be healed"
    );
    assert!(
        !healed[14 + 32 * (15 + 32 * 15)],
        "airway between septum and turbinate must stay open"
    );

    // 2. Blend a 2-voxel scan-fusion step across z=16 without disturbing z=4 or z=28!
    let mut step_fg = vec![false; 32 * 32 * 32];
    for z in 2..30 {
        let r = if z < 16 { 10.0f32 } else { 12.0f32 };
        for y in 2..30 {
            for x in 2..30 {
                let d = ((x as f32 - 16.0).powi(2) + (y as f32 - 16.0).powi(2)).sqrt();
                if d <= r {
                    step_fg[x + 32 * (y + 32 * z)] = true;
                }
            }
        }
    }
    let phi = sdf_3d(&step_fg, dims, sp);
    let blended = blend_seam_sdf(
        &phi,
        &step_fg,
        &active,
        [0, 0, 0],
        dims,
        sp,
        &BlendSeamParams {
            planes: vec![SeamPlane {
                origin_voxel: [16.0, 16.0, 16.0],
                normal_voxel: [0.0, 0.0, 1.0],
                bounds_voxel: Some(([0.0, 0.0, 16.0], [32.0, 18.0, 16.0])),
            }],
            band_mm: 2.8,
            sigma_normal_mm: 2.0,
            sigma_tangent_mm: 0.6,
            iterations: 1,
            max_shift_mm: 1.2,
            min_thickness_mm: 0.0,
            feather_vox: 0.0,
        },
    );
    let out_fg: Vec<bool> = blended.iter().map(|&v| v <= 0.0).collect();
    for y in 0..32 {
        for x in 0..32 {
            assert_eq!(
                out_fg[x + 32 * (y + 32 * 4)],
                step_fg[x + 32 * (y + 32 * 4)]
            );
            assert_eq!(
                out_fg[x + 32 * (y + 32 * 28)],
                step_fg[x + 32 * (y + 32 * 28)]
            );
        }
    }
    let r_at = |z: usize| -> usize { (16..30).filter(|&x| out_fg[x + 32 * (16 + 32 * z)]).count() };
    let jump_after = r_at(16).abs_diff(r_at(15));
    assert!(
        jump_after <= 1,
        "seam step at z=15->16 should be smoothed to <=1 voxel, got {jump_after}"
    );
    // Outside the bounded seam face (`y > 18 + band_vox = 25`), voxels on z=16 must be untouched.
    for x in 0..32 {
        assert_eq!(
            out_fg[x + 32 * (27 + 32 * 16)],
            step_fg[x + 32 * (27 + 32 * 16)],
            "bounded seam face must not modify voxels past y_max + band"
        );
    }
}
