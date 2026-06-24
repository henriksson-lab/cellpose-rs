//! End-to-end inference integration tests.
//!
//! These tests load the pretrained CP-SAM model and run full segmentation
//! on real demo images. Requires model weights at ~/.cellpose/models/.

use std::path::{Path, PathBuf};

use cellpose::core::Device;
use cellpose::io;
use cellpose::models::{CellposeModel, EvalParams};

fn model_path() -> PathBuf {
    cellpose::network::default_model_path()
}

fn demo_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("demodata/demo_images")
}

fn has_model() -> bool {
    model_path().exists()
}

#[test]
fn test_load_model() {
    if !has_model() {
        eprintln!("Skipping: model not found at {:?}", model_path());
        return;
    }
    let model = CellposeModel::new(&model_path(), Device::Cpu, None);
    assert!(model.is_ok(), "Failed to load model: {:?}", model.err());
    let model = model.unwrap();
    assert!(
        model.diam_mean > 0.0,
        "diam_mean should be positive, got {}",
        model.diam_mean
    );
    eprintln!("Model loaded. diam_mean = {}", model.diam_mean);
}

#[test]
fn test_inference_single_image() {
    if !has_model() {
        eprintln!("Skipping: model not found at {:?}", model_path());
        return;
    }
    let model = CellposeModel::new(&model_path(), Device::Cpu, None).unwrap();

    let img_path = demo_dir().join("img00.png");
    let img = io::imread(&img_path).unwrap();
    eprintln!("Image shape: {:?}", img.shape());

    let params = EvalParams {
        diameter: Some(30.0),
        batch_size: 1,
        ..Default::default()
    };

    let output = model.eval(&img, &params);
    assert!(output.is_ok(), "Inference failed: {:?}", output.err());
    let output = output.unwrap();

    // Check output shapes
    let mask_shape = output.masks.shape();
    eprintln!("Mask shape: {:?}", mask_shape);
    assert_eq!(
        mask_shape.len(),
        2,
        "Expected 2D mask, got shape {:?}",
        mask_shape
    );
    assert_eq!(mask_shape[0], 512);
    assert_eq!(mask_shape[1], 512);

    // Should find some cells
    let max_label = output.masks.iter().copied().max().unwrap_or(0);
    eprintln!("Found {} cells", max_label);
    assert!(
        max_label > 0,
        "Expected to find at least one cell in img00.png"
    );

    // Flow field should be (2, H, W)
    let flow_shape = output.flows.shape();
    assert_eq!(
        flow_shape[0], 2,
        "Expected 2 flow channels, got {:?}",
        flow_shape
    );

    // Cell probability should be (H, W)
    let cp_shape = output.cellprob.shape();
    assert_eq!(
        cp_shape.len(),
        2,
        "Expected 2D cellprob, got {:?}",
        cp_shape
    );

    // Values should be finite
    assert!(
        output.flows.iter().all(|v| v.is_finite()),
        "Flow field contains NaN/Inf"
    );
    assert!(
        output.cellprob.iter().all(|v| v.is_finite()),
        "Cellprob contains NaN/Inf"
    );
}

#[test]
fn test_inference_multiple_images() {
    if !has_model() {
        eprintln!("Skipping: model not found at {:?}", model_path());
        return;
    }
    let model = CellposeModel::new(&model_path(), Device::Cpu, None).unwrap();

    let files = io::get_image_files(&demo_dir(), "_masks", None, false).unwrap();
    let params = EvalParams {
        diameter: Some(30.0),
        batch_size: 1,
        ..Default::default()
    };

    // Test on first 2 images to keep runtime reasonable
    for path in files.iter().take(2) {
        let img = io::imread(path).unwrap();
        eprintln!("Processing {} (shape {:?})...", path.display(), img.shape());

        let output = model.eval(&img, &params);
        assert!(
            output.is_ok(),
            "{}: inference failed: {:?}",
            path.display(),
            output.err()
        );
        let output = output.unwrap();

        let max_label = output.masks.iter().copied().max().unwrap_or(0);
        eprintln!("  → {} cells found", max_label);

        // Basic sanity: masks should be non-negative
        assert!(
            output.masks.iter().all(|&v| v >= 0),
            "{}: negative mask labels found",
            path.display()
        );
    }
}

#[test]
fn test_inference_flows_only() {
    if !has_model() {
        eprintln!("Skipping: model not found at {:?}", model_path());
        return;
    }
    let model = CellposeModel::new(&model_path(), Device::Cpu, None).unwrap();

    let img = io::imread(&demo_dir().join("img00.png")).unwrap();
    let params = EvalParams {
        diameter: Some(30.0),
        compute_masks: false,
        batch_size: 1,
        ..Default::default()
    };

    let output = model.eval(&img, &params).unwrap();

    // Masks should be all zeros when compute_masks=false
    assert!(
        output.masks.iter().all(|&v| v == 0),
        "Expected all-zero masks when compute_masks=false"
    );

    // But flows and cellprob should still be computed
    let flow_max = output
        .flows
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let flow_min = output.flows.iter().copied().fold(f32::INFINITY, f32::min);
    eprintln!("Flow range: [{}, {}]", flow_min, flow_max);
    assert!(
        (flow_max - flow_min).abs() > 1e-6,
        "Flow field appears to be constant — network may not be producing real outputs"
    );
}

#[test]
fn test_save_mask_output() {
    if !has_model() {
        eprintln!("Skipping: model not found at {:?}", model_path());
        return;
    }
    let model = CellposeModel::new(&model_path(), Device::Cpu, None).unwrap();

    let img_path = demo_dir().join("img00.png");
    let img = io::imread(&img_path).unwrap();
    let params = EvalParams {
        batch_size: 1,
        ..Default::default()
    };

    let output = model.eval(&img, &params).unwrap();

    // Save masks to temp dir
    let dir = std::env::temp_dir().join("cellpose_inference_test");
    std::fs::create_dir_all(&dir).unwrap();

    let masks_f32 = output.masks.mapv(|v| v as f32);
    let options = io::SaveMasksOptions {
        png: true,
        tif: false,
        suffix: "_cp_masks",
        savedir: Some(&dir),
        ..Default::default()
    };
    io::save_masks(None, &masks_f32, &[], &img_path, &options).unwrap();

    let saved = dir.join("img00_cp_masks.png");
    assert!(saved.exists(), "Mask PNG was not saved");

    // Reload and verify
    let reloaded = io::imread(&saved).unwrap();
    assert_eq!(reloaded.shape()[0], 512);
    assert_eq!(reloaded.shape()[1], 512);

    std::fs::remove_dir_all(&dir).ok();
}
