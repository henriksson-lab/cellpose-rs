//! Optional CUDA integration tests.
//!
//! These tests are skipped unless `CELLPOSE_RS_CUDA_TESTS=1` is set. They are
//! intended for local GPU validation and are safe to compile in CPU-only CI.

use std::path::{Path, PathBuf};

use cellpose::core::Device;
use cellpose::io;
use cellpose::models::{CellposeModel, EvalParams, EvalTiming};

fn cuda_tests_enabled() -> bool {
    std::env::var("CELLPOSE_RS_CUDA_TESTS").as_deref() == Ok("1")
}

fn model_path() -> PathBuf {
    cellpose::network::default_model_path()
}

fn demo_image(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("demodata/demo_images")
        .join(name)
}

fn skip_reason() -> Option<String> {
    if !cuda_tests_enabled() {
        return Some("set CELLPOSE_RS_CUDA_TESTS=1 to run CUDA integration tests".to_string());
    }
    if !model_path().exists() {
        return Some(format!("model not found at {}", model_path().display()));
    }
    if !demo_image("img00.png").exists() {
        return Some(format!(
            "demo image not found at {}",
            demo_image("img00.png").display()
        ));
    }
    None
}

#[test]
fn cuda_img00_matches_python_cell_count_and_dtype_policy() {
    if let Some(reason) = skip_reason() {
        eprintln!("Skipping CUDA integration test: {reason}");
        return;
    }

    let requested = Device::Cuda(0);
    let model = CellposeModel::new_with_dtype(&model_path(), requested.clone(), None, true)
        .expect("CUDA model should load when CELLPOSE_RS_CUDA_TESTS=1");

    assert!(
        model.net.device().is_cuda(),
        "model should remain on CUDA, got {:?}",
        model.net.device()
    );
    if let Some(cap) = Device::cuda_compute_capability(0) {
        if cap < 80 {
            assert_eq!(
                model.execution_dtype(),
                candle_core::DType::F32,
                "CUDA devices below sm80 should not use BF16"
            );
        }
    }

    let img = io::imread(&demo_image("img00.png")).expect("read img00.png");
    let params = EvalParams {
        diameter: Some(30.0),
        batch_size: 8,
        ..Default::default()
    };

    let mut timing = EvalTiming::default();
    let output = model
        .eval_with_timing(&img, &params, Some(&mut timing))
        .expect("CUDA inference on img00");
    let cells = output.masks.iter().copied().max().unwrap_or(0);
    assert_eq!(
        cells, 222,
        "img00 CUDA cell count should match Python baseline"
    );
    assert_eq!(
        timing.run_net.network.samples, 9,
        "img00 should process the expected 3x3 tile set"
    );
    assert_eq!(
        timing.run_net.tile_batches, 2,
        "batch_size=8 should process 9 tiles in two batches"
    );
    assert_eq!(
        timing.run_net.network.concat_s, 0.0,
        "batched Candle forward should not concatenate per-sample predictions"
    );
}

#[test]
fn cuda_masks_only_matches_full_eval() {
    if let Some(reason) = skip_reason() {
        eprintln!("Skipping CUDA integration test: {reason}");
        return;
    }

    let model = CellposeModel::new_with_dtype(&model_path(), Device::Cuda(0), None, true)
        .expect("CUDA model should load when CELLPOSE_RS_CUDA_TESTS=1");
    let img = io::imread(&demo_image("img00.png")).expect("read img00.png");
    let params = EvalParams {
        diameter: Some(30.0),
        batch_size: 8,
        ..Default::default()
    };

    let full = model.eval(&img, &params).expect("full CUDA evaluation");
    let masks = model
        .eval_masks(&img, &params)
        .expect("masks-only CUDA evaluation");
    assert_eq!(masks, full.masks);
}
