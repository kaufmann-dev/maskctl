use std::collections::BTreeMap;

use maskctl::codecs::npy::{NpyArray3, read_npy, write_npy_f32, write_npy_u16};
use maskctl::codecs::{ExportDtype, VoxelBuffer, load_volume, save_volume};
use maskctl::geometry::VolumeGeometry;

#[test]
fn roundtrip_nifti_nrrd_mha_and_labels() {
    let dir = tempfile::tempdir().unwrap();
    let dims = [16, 12, 10];
    let affine = [
        [-0.4, 0.0, 0.0, 100.0],
        [0.0, -0.4, 0.0, 200.0],
        [0.0, 0.0, 0.4, -300.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let geom = VolumeGeometry::new(dims, affine, "mm").unwrap();
    let n = (dims[0] * dims[1] * dims[2]) as usize;
    let mut data = vec![0u8; n];
    for z in 2..8 {
        for y in 2..10 {
            for x in 3..13 {
                let idx = x + 16 * (y + 12 * z);
                data[idx] = if x < 8 { 1 } else { 7 };
            }
        }
    }
    let buf = VoxelBuffer::U8(data.clone());
    let mut names = BTreeMap::new();
    names.insert(1, "mandible".to_string());
    names.insert(7, "teeth_upper".to_string());

    for ext in ["test.nii", "test.nii.gz", "test.nrrd", "test.mha"] {
        let p = dir.path().join(ext);
        save_volume(&p, &geom, &buf, &names, ExportDtype::Auto, false).unwrap();
        if ext == "test.nii" {
            let raw = std::fs::read(&p).unwrap();
            let dim: Vec<i16> = (0..8)
                .map(|i| i16::from_le_bytes([raw[40 + i * 2], raw[41 + i * 2]]))
                .collect();
            assert_eq!(dim, vec![3, 16, 12, 10, 1, 1, 1, 1]);
        }
        let loaded = load_volume(&p).unwrap();
        assert_eq!(loaded.geometry.dimensions, dims, "dims mismatch on {ext}");
        assert_eq!(
            loaded.geometry.orientation_string(),
            "LPS",
            "orientation mismatch on {ext}"
        );
        for (r, row) in affine.iter().enumerate().take(3) {
            for (c, &expected) in row.iter().enumerate() {
                assert!(
                    (loaded.geometry.index_to_world[r][c] - expected).abs() < 1e-4,
                    "affine[{r}][{c}] mismatch on {ext}: got {}, want {expected}",
                    loaded.geometry.index_to_world[r][c],
                );
            }
        }
        assert_eq!(loaded.label_names, names, "labels mismatch on {ext}");
        match loaded.voxels {
            VoxelBuffer::U8(v) => assert_eq!(v, data, "voxel mismatch on {ext}"),
            _ => panic!("expected u8 on {ext}"),
        }
    }
}

#[test]
fn roundtrip_u16_and_npy() {
    let dir = tempfile::tempdir().unwrap();
    let dims = [6, 5, 4];
    let geom = VolumeGeometry::from_origin_spacing(dims, [1.0, 2.0, 3.0], [0.5, 0.5, 0.5]).unwrap();
    let n = 6 * 5 * 4;
    let mut data = vec![0u16; n];
    data[0] = 300;
    data[n - 1] = 1024;
    let buf = VoxelBuffer::U16(data.clone());
    let p = dir.path().join("u16.nii.gz");
    save_volume(&p, &geom, &buf, &BTreeMap::new(), ExportDtype::Auto, true).unwrap();
    let loaded = load_volume(&p).unwrap();
    match loaded.voxels {
        VoxelBuffer::U16(v) => assert_eq!(v, data),
        _ => panic!("expected u16"),
    }

    let npy_u16 = dir.path().join("arr.npy");
    write_npy_u16(&npy_u16, [6, 5, 4], &data).unwrap();
    match read_npy(&npy_u16).unwrap() {
        NpyArray3::U16 { shape, data: out } => {
            assert_eq!(shape, [6, 5, 4]);
            assert_eq!(out, data);
        }
        _ => panic!("expected u16 npy"),
    }

    let fdata: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 5.0).collect();
    let npy_f32 = dir.path().join("sdf.npy");
    write_npy_f32(&npy_f32, [6, 5, 4], &fdata).unwrap();
    match read_npy(&npy_f32).unwrap() {
        NpyArray3::F32 { shape, data: out } => {
            assert_eq!(shape, [6, 5, 4]);
            assert_eq!(out, fdata);
        }
        _ => panic!("expected f32 npy"),
    }
}
