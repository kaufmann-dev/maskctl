use std::collections::BTreeMap;

use glam::DVec3;
use maskctl::codecs::{DecodedVolume, StorageDtype, VolumeFormat, VoxelBuffer};
use maskctl::geometry::{VolumeGeometry, VoxelBox};
use maskctl::render::camera::{direction_from_angles, look_at, overview_cameras};
use maskctl::render::compose::{
    RenderSidecar, Tile3D, compose_3d_sheet, compose_slice_sheet, save_with_sidecar,
};
use maskctl::render::raycast::{RayScene, RenderMode, VisibilityFilter};
use maskctl::render::slice::{
    SliceRenderOptions, pick_slice_tile, render_slice_ascii, render_slice_tile,
};
use maskctl::store::Workspace;

#[test]
fn raycast_and_slice_pick_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let dims = [32, 32, 32];
    let geom = VolumeGeometry::from_origin_spacing(dims, [0.0, 0.0, 0.0], [0.5, 0.5, 0.5]).unwrap();
    let mut data = vec![0u8; 32 * 32 * 32];
    for z in 10..22 {
        for y in 10..22 {
            for x in 10..22 {
                data[x + 32 * (y + 32 * z)] = if x < 16 { 1 } else { 7 };
            }
        }
    }
    let mut names = BTreeMap::new();
    names.insert(1, "base".to_string());
    names.insert(7, "core".to_string());
    let decoded = DecodedVolume {
        format: VolumeFormat::NiftiGz,
        geometry: geom,
        voxels: VoxelBuffer::U8(data),
        label_names: names,
        source_dtype: StorageDtype::U8,
    };
    let (ws, _, man) = Workspace::create(
        &dir.path().join(".maskwork"),
        &decoded,
        dir.path(),
        &BTreeMap::new(),
        true,
    )
    .unwrap();

    // 1. 3D raycast + center-pixel pick
    let scene = RayScene::build(
        &ws,
        man.clone(),
        VisibilityFilter::default(),
        RenderMode::Labels,
        None,
        None,
    )
    .unwrap();
    let (wmin, wmax) = man
        .geometry
        .voxel_box_to_world_bounds(man.foreground_bbox().unwrap());
    let cams = overview_cameras(DVec3::from_array(wmin), DVec3::from_array(wmax), 128);
    let tiles: Vec<Tile3D> = cams
        .into_iter()
        .map(|(name, label, cam)| {
            let img = scene.render_tile(&cam, RenderMode::Labels);
            Tile3D {
                name,
                label,
                camera: cam,
                image: img,
                subtitle: None,
                clip_box: None,
            }
        })
        .collect();
    let (sheet, sc) = compose_3d_sheet(&tiles, &[0; 6], 3, "test", "mm", true, &[]);
    let png_path = dir.path().join("overview.png");
    let sidecar = RenderSidecar::Render3D {
        revision: 0,
        branch: "main".into(),
        mode: "labels".into(),
        image: png_path.to_string_lossy().into(),
        width: sheet.width,
        height: sheet.height,
        filter: VisibilityFilter::default(),
        tiles: sc.clone(),
    };
    save_with_sidecar(&sheet, &png_path, &sidecar).unwrap();
    assert!(png_path.is_file());

    // Pick center of anterior tile (tile 0): should hit cube face y=21!
    let t0 = &sc[0];
    let (ro, rd) = t0.camera.pixel_to_ray(64.0, 64.0);
    let hit = scene.trace_ray(ro, rd).expect("center ray should hit cube");
    assert_eq!(hit.voxel[1], 21);
    assert!(hit.label == 1 || hit.label == 7);

    // Label-isolated raycast (only label 7 -> x in 16..22).
    let filt7 = VisibilityFilter {
        only_labels: Some(vec![7]),
        ..Default::default()
    };
    let scene7 = RayScene::build(&ws, man.clone(), filt7, RenderMode::Raking, None, None).unwrap();
    let (to_cam, up) = direction_from_angles(0.0, 0.0);
    let cam7 = look_at(
        DVec3::new(9.25, 7.75, 7.75),
        to_cam,
        up,
        6.0,
        64,
        64,
        30.0,
        true,
    );
    let (ro7, rd7) = cam7.pixel_to_ray(32.0, 32.0);
    let hit7 = scene7.trace_ray(ro7, rd7).expect("should hit label 7");
    assert_eq!(hit7.label, 7);

    // 2. 2D slice + pick roundtrip + ASCII
    let opts = SliceRenderOptions {
        tile_size: 256,
        u_range: Some([8, 24]),
        v_range: Some([8, 24]),
        only_labels: None,
        hide_labels: Vec::new(),
        grid: true,
        ghost_adjacent: true,
        overlay_jumps: false,
        crosshair: Some([16, 16]),
        rev: 0,
        rev_in_label: false,
        underlay: None,
    };
    let st = render_slice_tile(&ws, &man, None, 2, 15, &opts, &BTreeMap::new()).unwrap();
    let (simg, smetas) = compose_slice_sheet(&[st], 1, "slice z=15", &[]);
    simg.save_png(&dir.path().join("slice.png")).unwrap();
    let [x0, y0, dw, dh] = smetas[0].data_viewport;
    let picked = pick_slice_tile(
        &smetas[0],
        f64::from(x0) + f64::from(dw) * 0.5,
        f64::from(y0) + f64::from(dh) * 0.5,
    )
    .expect("center slice pixel should pick");
    assert_eq!(picked, [16, 16, 15]);

    let ascii = render_slice_ascii(&ws, &man, 2, 15, [8, 24], [8, 24], &opts).unwrap();
    assert!(ascii.contains('1') && ascii.contains('7') && ascii.contains('.'));
    let _ = VoxelBox::full(dims);
}
