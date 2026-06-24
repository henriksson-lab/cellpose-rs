//! Integration tests using real demo images from demodata/demo_images/.
//!
//! These tests exercise the I/O and transforms pipeline on actual cell images
//! rather than synthetic data.

use std::path::{Path, PathBuf};

use cellpose::io;
use cellpose::transforms;

fn demo_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("demodata/demo_images")
}

fn demo_image(name: &str) -> PathBuf {
    demo_dir().join(name)
}

#[test]
fn test_get_image_files_finds_demo_images() {
    let files = io::get_image_files(&demo_dir(), "_masks", None, false).unwrap();
    assert!(
        files.len() >= 20,
        "Expected at least 20 demo images, found {}",
        files.len()
    );
    // Should be sorted
    for w in files.windows(2) {
        let a = w[0].to_string_lossy();
        let b = w[1].to_string_lossy();
        assert!(a <= b, "Files not sorted: {} > {}", a, b);
    }
}

#[test]
fn test_imread_all_demo_images() {
    let files = io::get_image_files(&demo_dir(), "_masks", None, false).unwrap();
    for path in &files {
        let img =
            io::imread(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
        let shape = img.shape();
        assert!(
            shape.len() == 2 || shape.len() == 3,
            "{}: unexpected ndim {} (shape {:?})",
            path.display(),
            shape.len(),
            shape
        );
        // Dimensions should be reasonable for cell images
        let h = shape[0];
        let w = shape[1];
        assert!(
            h >= 32 && w >= 32,
            "{}: image too small: {}x{}",
            path.display(),
            h,
            w
        );
        // No NaN or Inf
        assert!(
            img.iter().all(|v| v.is_finite()),
            "{}: contains NaN or Inf values",
            path.display()
        );
    }
}

#[test]
fn test_imread_2d_demo_image() {
    let img = io::imread_2d(&demo_image("img00.png")).unwrap();
    let shape = img.shape();
    // imread_2d should produce [H, W, C] with C in {1, 2, 3}
    assert_eq!(
        shape.len(),
        3,
        "Expected 3D array from imread_2d, got shape {:?}",
        shape
    );
    let h = shape[0];
    let w = shape[1];
    let c = shape[2];
    assert_eq!(h, 512);
    assert_eq!(w, 512);
    assert!(c <= 3, "Expected <= 3 channels, got {}", c);
}

#[test]
fn test_normalize99_on_real_image() {
    let img = io::imread(&demo_image("img00.png")).unwrap();
    let normalized = transforms::normalize99(&img, 1.0, 99.0);
    assert_eq!(normalized.shape(), img.shape());
    // After normalize99, most values should be in [0, 1]
    let in_range = normalized
        .iter()
        .filter(|&&v| v >= -0.1 && v <= 1.1)
        .count();
    let total = normalized.len();
    let fraction = in_range as f64 / total as f64;
    assert!(
        fraction > 0.95,
        "Expected >95% of values in [-0.1, 1.1] after normalize99, got {:.1}%",
        fraction * 100.0
    );
}

#[test]
fn test_normalize_img_on_real_image() {
    let img = io::imread(&demo_image("img00.png")).unwrap();
    let params = transforms::NormalizeParams::default();
    let normalized = transforms::normalize_img(&img, &params).unwrap();
    assert_eq!(normalized.shape(), img.shape());
    assert!(
        normalized.iter().all(|v| v.is_finite()),
        "normalize_img produced NaN/Inf"
    );
}

#[test]
fn test_convert_image_on_real_image() {
    let raw = io::imread(&demo_image("img00.png")).unwrap();
    let converted = transforms::convert_image(&raw, None, None, false).unwrap();
    let shape = converted.shape();
    // Should be [H, W, C]
    assert_eq!(shape.len(), 3, "Expected 3D output, got {:?}", shape);
    assert!(
        converted.iter().all(|v| v.is_finite()),
        "convert_image produced NaN/Inf"
    );
}

#[test]
fn test_make_tiles_on_real_image() {
    let raw = io::imread(&demo_image("img00.png")).unwrap();
    let converted = transforms::convert_image(&raw, None, None, false).unwrap();
    let shape = converted.shape();
    let (h, w, c) = (shape[0], shape[1], shape[2]);

    // make_tiles expects [nchan, H, W] — transpose from [H, W, C]
    let mut chan_first = ndarray::Array3::<f32>::zeros((c, h, w));
    for y in 0..h {
        for x in 0..w {
            for ch in 0..c {
                chan_first[[ch, y, x]] = converted[ndarray::IxDyn(&[y, x, ch])];
            }
        }
    }

    let tiles = transforms::make_tiles(&chan_first, 224, false, 0.1);
    assert!(tiles.ysub.len() > 0, "No tiles produced");
    assert_eq!(tiles.ysub.len(), tiles.xsub.len());
    // Tile image dimensions should match bsize
    let tile_shape = tiles.img.shape();
    assert_eq!(tile_shape[3], 224, "Tile height should be bsize=224");
    assert_eq!(tile_shape[4], 224, "Tile width should be bsize=224");
}

#[test]
fn test_resize_real_image() {
    let raw = io::imread(&demo_image("img00.png")).unwrap();
    // Extract first channel as Array2 for resize
    let shape = raw.shape();
    let (h, w) = (shape[0], shape[1]);
    let channel = if shape.len() == 3 {
        let mut ch = ndarray::Array2::<f32>::zeros((h, w));
        for y in 0..h {
            for x in 0..w {
                ch[[y, x]] = raw[ndarray::IxDyn(&[y, x, 0])];
            }
        }
        ch
    } else {
        let mut ch = ndarray::Array2::<f32>::zeros((h, w));
        for y in 0..h {
            for x in 0..w {
                ch[[y, x]] = raw[ndarray::IxDyn(&[y, x])];
            }
        }
        ch
    };

    let resized = transforms::resize_image_2d(&channel, 256, 256);
    assert_eq!(resized.shape(), &[256, 256]);
    assert!(
        resized.iter().all(|v| v.is_finite()),
        "resize produced NaN/Inf"
    );
}

#[test]
fn test_roundtrip_save_load_real_image() {
    let raw = io::imread(&demo_image("img00.png")).unwrap();
    let dir = std::env::temp_dir().join("cellpose_integration_test");
    std::fs::create_dir_all(&dir).unwrap();

    // Save as PNG and reload
    let png_path = dir.join("roundtrip.png");
    io::imsave(&png_path, &raw).unwrap();
    let reloaded = io::imread(&png_path).unwrap();
    assert_eq!(
        reloaded.shape(),
        raw.shape(),
        "Shape mismatch after PNG roundtrip"
    );

    // Save as TIFF and reload
    let tiff_path = dir.join("roundtrip.tif");
    io::imsave(&tiff_path, &raw).unwrap();
    let reloaded_tiff = io::imread(&tiff_path).unwrap();
    // TIFF might come back as [H,W,3] depending on encoding
    assert_eq!(
        reloaded_tiff.shape()[0],
        raw.shape()[0],
        "Height mismatch after TIFF roundtrip"
    );
    assert_eq!(
        reloaded_tiff.shape()[1],
        raw.shape()[1],
        "Width mismatch after TIFF roundtrip"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn test_full_preprocess_pipeline_all_images() {
    // Run the full preprocessing pipeline (as would happen before inference) on every demo image
    let files = io::get_image_files(&demo_dir(), "_masks", None, false).unwrap();
    let params = transforms::NormalizeParams::default();

    for path in &files {
        // 1. Read
        let raw =
            io::imread(path).unwrap_or_else(|e| panic!("{}: imread failed: {}", path.display(), e));

        // 2. Convert to standard format
        let converted = transforms::convert_image(&raw, None, None, false)
            .unwrap_or_else(|e| panic!("{}: convert_image failed: {}", path.display(), e));
        let shape = converted.shape();
        assert_eq!(
            shape.len(),
            3,
            "{}: expected 3D after convert, got {:?}",
            path.display(),
            shape
        );

        // 3. Normalize
        let normalized = transforms::normalize_img(&converted, &params)
            .unwrap_or_else(|e| panic!("{}: normalize_img failed: {}", path.display(), e));
        assert!(
            normalized.iter().all(|v| v.is_finite()),
            "{}: normalize produced NaN/Inf",
            path.display()
        );

        // 4. Transpose to channel-first and tile
        let (h, w, c) = (shape[0], shape[1], shape[2]);
        let mut chan_first = ndarray::Array3::<f32>::zeros((c, h, w));
        for y in 0..h {
            for x in 0..w {
                for ch in 0..c {
                    chan_first[[ch, y, x]] = normalized[ndarray::IxDyn(&[y, x, ch])];
                }
            }
        }

        let tiles = transforms::make_tiles(&chan_first, 224, false, 0.1);
        assert!(
            tiles.ysub.len() > 0,
            "{}: make_tiles produced no tiles",
            path.display()
        );
    }
}
