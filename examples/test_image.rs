//! Test the cellpose-rs pipeline on a real image.
//!
//! Usage: cargo run --example test_image -- <image_path>
//!
//! Without pretrained weights, this tests: I/O → conversion → normalization → tiling.
//! With --synthetic-masks, it also benchmarks the dynamics pipeline on the image dimensions.

use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let image_path = args
        .get(1)
        .map(|s| s.as_str())
        .unwrap_or("demodata/demo_images/img00.png");

    println!("=== cellpose-rs integration test ===");
    println!("Image: {}", image_path);
    println!();

    // --- Phase 1: I/O ---
    let t0 = Instant::now();
    let img = cellpose::io::imread(Path::new(image_path)).expect("Failed to read image");
    let io_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[I/O] imread: shape {:?}, dtype f32, {:.1} ms",
        img.shape(),
        io_ms
    );

    // --- Phase 1: Convert image ---
    let t0 = Instant::now();
    let img_conv = cellpose::transforms::convert_image(&img, None, None, false)
        .expect("Failed to convert image");
    let conv_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[transforms] convert_image: {:?} → {:?}, {:.1} ms",
        img.shape(),
        img_conv.shape(),
        conv_ms
    );

    // --- Phase 1: Normalize ---
    let params = cellpose::transforms::NormalizeParams::default();
    // Need (C, H, W) for normalize - transpose from (H, W, 3)
    let shape = img_conv.shape();
    let (h, w) = (shape[0], shape[1]);
    let mut img_chw = ndarray::Array3::<f32>::zeros((3, h, w));
    for yi in 0..h {
        for xi in 0..w {
            for c in 0..3 {
                img_chw[[c, yi, xi]] = img_conv[ndarray::IxDyn(&[yi, xi, c])];
            }
        }
    }
    let img_dyn = img_chw.into_dyn();

    let t0 = Instant::now();
    let img_norm =
        cellpose::transforms::normalize_img(&img_dyn, &params).expect("Failed to normalize");
    let norm_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let norm_arr = img_norm.as_slice().unwrap();
    let (min_v, max_v) = norm_arr
        .iter()
        .fold((f32::MAX, f32::MIN), |(mn, mx), &v| (mn.min(v), mx.max(v)));
    println!(
        "[transforms] normalize_img: range [{:.3}, {:.3}], {:.1} ms",
        min_v, max_v, norm_ms
    );

    // --- Phase 1: Tiling ---
    let img_3d = img_norm.into_dimensionality::<ndarray::Ix3>().unwrap();
    let t0 = Instant::now();
    let tiles = cellpose::transforms::make_tiles(&img_3d, 224, false, 0.1);
    let tile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (ny, nx, nc, th, tw) = tiles.img.dim();
    println!(
        "[transforms] make_tiles: {}x{} tiles of {}x{}x{}, {:.1} ms",
        ny, nx, nc, th, tw, tile_ms
    );

    // --- Phase 2: Dynamics on synthetic data (same image dimensions) ---
    println!();
    println!("--- dynamics benchmark (synthetic data, {}x{}) ---", h, w);

    // Create synthetic masks: circular cells
    let n_cells = 50;
    let masks = make_synthetic_masks(h, w, n_cells);
    let max_label = *masks.iter().max().unwrap_or(&0);
    println!(
        "[setup] Created {} synthetic cells in {}x{}",
        max_label, h, w
    );

    // masks_to_flows
    let t0 = Instant::now();
    let flows = cellpose::dynamics::masks_to_flows(&masks).expect("Failed: masks_to_flows");
    let m2f_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("[dynamics] masks_to_flows: {:.1} ms", m2f_ms);

    // Create cellprob from masks
    let mut cellprob = ndarray::Array2::<f32>::zeros((h, w));
    for yi in 0..h {
        for xi in 0..w {
            if masks[[yi, xi]] > 0 {
                cellprob[[yi, xi]] = 1.0;
            }
        }
    }

    // follow_flows
    let inds: Vec<(usize, usize)> = {
        let mut v = Vec::new();
        for yi in 0..h {
            for xi in 0..w {
                if cellprob[[yi, xi]] > 0.0 {
                    v.push((yi, xi));
                }
            }
        }
        v
    };
    let n_pixels = inds.len();

    let t0 = Instant::now();
    let _p = cellpose::dynamics::follow_flows(&flows, &inds, 200);
    let ff_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[dynamics] follow_flows: {} pixels, 200 iters, {:.1} ms",
        n_pixels, ff_ms
    );

    // compute_masks (full pipeline)
    let t0 = Instant::now();
    let masks_out = cellpose::dynamics::compute_masks(&flows, &cellprob, 200, 0.0, 0.4, 15, 0.4)
        .expect("Failed: compute_masks");
    let cm_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_detected = *masks_out.iter().max().unwrap_or(&0);
    println!(
        "[dynamics] compute_masks: detected {} cells, {:.1} ms",
        n_detected, cm_ms
    );

    // flow_error
    let t0 = Instant::now();
    let (errors, _) =
        cellpose::dynamics::flow_error(&masks_out, &flows).expect("Failed: flow_error");
    let fe_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mean_err: f32 = if errors.is_empty() {
        0.0
    } else {
        errors.iter().sum::<f32>() / errors.len() as f32
    };
    println!(
        "[dynamics] flow_error: mean={:.4}, {:.1} ms",
        mean_err, fe_ms
    );

    // --- Phase 2: Utils ---
    println!();
    let t0 = Instant::now();
    let masks_clean = cellpose::utils::fill_holes_and_remove_small_masks(&masks_out, 15);
    let fh_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_after = *masks_clean.iter().max().unwrap_or(&0);
    println!(
        "[utils] fill_holes_remove_small: {} → {} cells, {:.1} ms",
        n_detected, n_after, fh_ms
    );

    let t0 = Instant::now();
    let diam = cellpose::utils::diameters(&masks_clean);
    let d_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("[utils] diameters: {:.1} px, {:.1} ms", diam, d_ms);

    // Summary
    println!();
    println!("=== Summary ===");
    let total = io_ms + conv_ms + norm_ms + tile_ms + m2f_ms + ff_ms + cm_ms + fe_ms + fh_ms + d_ms;
    println!("Total pipeline time: {:.1} ms", total);
    println!(
        "  I/O + transforms: {:.1} ms",
        io_ms + conv_ms + norm_ms + tile_ms
    );
    println!(
        "  Dynamics:         {:.1} ms",
        m2f_ms + ff_ms + cm_ms + fe_ms
    );
    println!("  Post-processing:  {:.1} ms", fh_ms + d_ms);
}

fn make_synthetic_masks(h: usize, w: usize, n_cells: usize) -> ndarray::Array2<i32> {
    let mut masks = ndarray::Array2::<i32>::zeros((h, w));
    let radius = ((h.min(w) as f64) / (n_cells as f64).sqrt() / 3.0) as i32;
    let cols = (n_cells as f64).sqrt().ceil() as usize;
    let rows = (n_cells + cols - 1) / cols;
    let step_y = h / (rows + 1);
    let step_x = w / (cols + 1);

    let mut label = 1;
    for r in 0..rows {
        for c in 0..cols {
            if label > n_cells as i32 {
                break;
            }
            let cy = ((r + 1) * step_y) as i32;
            let cx = ((c + 1) * step_x) as i32;
            for yi in 0..h {
                for xi in 0..w {
                    let dy = yi as i32 - cy;
                    let dx = xi as i32 - cx;
                    if dy * dy + dx * dx <= radius * radius {
                        masks[[yi, xi]] = label;
                    }
                }
            }
            label += 1;
        }
    }
    masks
}
