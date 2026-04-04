use clap::Parser;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use indicatif::{ProgressBar, ProgressStyle};
use ndarray::{Array2, Array3, IxDyn};

#[derive(Parser, Debug)]
#[command(name = "cellpose", version, about = "Cell and nucleus segmentation")]
struct Cli {
    // ── Hardware ──────────────────────────────────────────────────────

    /// Use GPU if available
    #[arg(long)]
    use_gpu: bool,

    /// Which GPU device to use (integer for CUDA, "mps" for Apple Metal)
    #[arg(long, default_value = "0")]
    gpu_device: String,

    // ── Input ────────────────────────────────────────────────────────

    /// Folder containing images to segment
    #[arg(long)]
    dir: Option<String>,

    /// Single image path (alternative to --dir)
    #[arg(long)]
    image_path: Option<String>,

    /// Also search one level of subdirectories in --dir
    #[arg(long)]
    look_one_level_down: bool,

    /// Only process images whose name ends with this string
    #[arg(long)]
    img_filter: Option<String>,

    /// Axis of image corresponding to channels
    #[arg(long)]
    channel_axis: Option<usize>,

    /// Axis of image corresponding to Z dimension
    #[arg(long)]
    z_axis: Option<usize>,

    // ── Model ────────────────────────────────────────────────────────

    /// Path to pretrained model file (default: ~/.cellpose/models/cpsam_global.safetensors)
    #[arg(long)]
    pretrained_model: Option<String>,

    /// Download the pretrained CP-SAM model
    #[arg(long)]
    download_model: bool,

    // ── Algorithm ────────────────────────────────────────────────────

    /// Cell diameter in pixels (default 30). Cells are rescaled to the training diameter.
    #[arg(long)]
    diameter: Option<f32>,

    /// Disable image normalization
    #[arg(long)]
    no_norm: bool,

    /// Normalization percentile range (two values, e.g. --norm_percentile 1 99)
    #[arg(long, num_args = 2, value_names = &["LOW", "HIGH"])]
    norm_percentile: Option<Vec<f64>>,

    /// Process images as 3D stacks
    #[arg(long)]
    do_3d: bool,

    /// Stitch 2D masks across Z slices using this IoU threshold (0 = disabled)
    #[arg(long, default_value_t = 0.0)]
    stitch_threshold: f32,

    /// Flow error threshold (0 disables flow QC). Default: 0.4
    #[arg(long, default_value_t = 0.4)]
    flow_threshold: f32,

    /// Cell probability threshold. Default: 0.0
    #[arg(long, default_value_t = 0.0)]
    cellprob_threshold: f32,

    /// Minimum mask size in pixels (-1 to disable). Default: 15
    #[arg(long, default_value_t = 15)]
    min_size: i32,

    /// Number of Euler-integration iterations (0 = auto-scale with diameter)
    #[arg(long, default_value_t = 0)]
    niter: usize,

    /// Use test-time augmentation (flip tiles)
    #[arg(long)]
    augment: bool,

    /// Inference batch size. Default: 1
    #[arg(long, default_value_t = 1)]
    batch_size: usize,

    /// Tile size in pixels. Default: 256
    #[arg(long, default_value_t = 256)]
    bsize: usize,

    /// Tile overlap fraction. Default: 0.1
    #[arg(long, default_value_t = 0.1)]
    tile_overlap: f64,

    /// Discard masks touching image edges
    #[arg(long)]
    exclude_on_edges: bool,

    // ── Output ───────────────────────────────────────────────────────

    /// Save masks as PNG (colored)
    #[arg(long)]
    save_png: bool,

    /// Save masks as 16-bit TIFF (label image)
    #[arg(long)]
    save_tif: bool,

    /// Save flow field visualisation as PNG
    #[arg(long)]
    save_flows: bool,

    /// Save cell outlines as PNG
    #[arg(long)]
    save_outlines: bool,

    /// Save outline coordinates as TXT (ImageJ compatible)
    #[arg(long)]
    save_txt: bool,

    /// Suffix for saved mask files (default: _cp_masks)
    #[arg(long, default_value = "_cp_masks")]
    output_name: String,

    /// Output directory (defaults to input image directory)
    #[arg(long)]
    savedir: Option<String>,

    // ── Training ──────────────────────────────────────────────────────

    /// Enable training mode (fine-tune on images in --dir)
    #[arg(long)]
    train: bool,

    /// Test data directory (for validation during training)
    #[arg(long)]
    test_dir: Option<String>,

    /// Suffix for mask files (default: _masks)
    #[arg(long, default_value = "_masks")]
    mask_filter: String,

    /// Learning rate (default: 1e-5)
    #[arg(long, default_value_t = 1e-5)]
    learning_rate: f64,

    /// Number of training epochs (default: 100)
    #[arg(long, default_value_t = 100)]
    n_epochs: usize,

    /// Weight decay (default: 0.1)
    #[arg(long, default_value_t = 0.1)]
    weight_decay: f64,

    /// Save checkpoint every N epochs (default: 100)
    #[arg(long, default_value_t = 100)]
    save_every: usize,

    /// Name for saved model
    #[arg(long)]
    model_name_out: Option<String>,

    // ── Misc ─────────────────────────────────────────────────────────

    /// Show verbose output
    #[arg(long)]
    verbose: bool,
}

fn main() {
    let cli = Cli::parse();

    if cli.verbose {
        std::env::set_var("RUST_LOG", "info");
    }
    env_logger::init();

    eprintln!("cellpose-rs v{}", env!("CARGO_PKG_VERSION"));

    // ── Model download ───────────────────────────────────────────────
    if cli.download_model {
        match cellpose::network::download_model(true) {
            Ok(path) => {
                eprintln!("Model ready at: {}", path.display());
                if cli.dir.is_none() && cli.image_path.is_none() {
                    return;
                }
            }
            Err(e) => {
                eprintln!("Error downloading model: {}", e);
                std::process::exit(1);
            }
        }
    }

    // ── Input validation ─────────────────────────────────────────────
    if cli.dir.is_none() && cli.image_path.is_none() {
        eprintln!("Error: provide --dir or --image_path (or --download_model)");
        std::process::exit(1);
    }

    if !cli.save_png && !cli.save_tif && !cli.save_flows && !cli.save_outlines && !cli.save_txt {
        eprintln!("Warning: no output format selected. Use --save_png, --save_tif, --save_flows, --save_outlines, or --save_txt.");
    }

    // ── Resolve model path ───────────────────────────────────────────
    let model_path = if let Some(ref p) = cli.pretrained_model {
        PathBuf::from(p)
    } else {
        let default = cellpose::network::default_model_path();
        if !default.exists() {
            eprintln!(
                "No model found at {}.\nRun with --download_model first, or specify --pretrained_model.",
                default.display()
            );
            std::process::exit(1);
        }
        default
    };

    // ── Select device ────────────────────────────────────────────────
    let device = if cli.use_gpu {
        if cli.gpu_device == "mps" {
            cellpose::core::Device::Metal
        } else {
            let ordinal: usize = cli.gpu_device.parse().unwrap_or(0);
            cellpose::core::Device::Cuda(ordinal)
        }
    } else {
        cellpose::core::Device::Cpu
    };

    // Warn if GPU requested but not available
    if cli.use_gpu {
        let candle_dev = device.to_candle();
        if candle_dev.is_cpu() {
            eprintln!("Warning: GPU requested but not available. Falling back to CPU.");
            eprintln!("  CUDA compiled: {}", cellpose::core::Device::cuda_is_available());
            eprintln!("  Metal compiled: {}", cellpose::core::Device::metal_is_available());
            eprintln!("  Build with: cargo build --release --features cuda");
        }
    }
    eprintln!("Device: {}", device);

    // ── Load model ───────────────────────────────────────────────────
    eprintln!("Loading model from {} ...", model_path.display());
    let t0 = Instant::now();
    let model = match cellpose::CellposeModel::new(&model_path, device, None) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading model: {}", e);
            std::process::exit(1);
        }
    };
    eprintln!("Model loaded in {:.1}s (diam_mean={:.1})", t0.elapsed().as_secs_f64(), model.diam_mean);

    // ── Training mode ────────────────────────────────────────────────
    if cli.train {
        let train_dir = cli.dir.as_ref().unwrap_or_else(|| {
            eprintln!("Error: --dir is required for training");
            std::process::exit(1);
        });

        eprintln!("Loading training data from {} ...", train_dir);
        let (train_imgs, train_lbls, train_flows, train_diams) =
            match cellpose::train::load_train_data(
                Path::new(train_dir),
                &cli.mask_filter,
                5,
            ) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("Error loading training data: {}", e);
                    std::process::exit(1);
                }
            };
        eprintln!("Loaded {} training images", train_imgs.len());

        // Load test data if provided
        let test_data = cli.test_dir.as_ref().map(|td| {
            cellpose::train::load_train_data(Path::new(td), &cli.mask_filter, 1)
                .unwrap_or_else(|e| {
                    eprintln!("Warning: failed to load test data: {}", e);
                    (vec![], vec![], vec![], vec![])
                })
        });
        let (test_imgs, test_lbls, test_flows, _test_diams) = match &test_data {
            Some((i, l, f, d)) => (Some(i.as_slice()), Some(l.as_slice()), Some(f.as_slice()), Some(d.as_slice())),
            None => (None, None, None, None),
        };

        let save_dir = cli.savedir.as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(train_dir).join("models"));

        let train_config = cellpose::TrainConfig {
            learning_rate: cli.learning_rate,
            weight_decay: cli.weight_decay,
            n_epochs: cli.n_epochs,
            save_every: cli.save_every,
            model_name: cli.model_name_out.clone(),
            mask_filter: cli.mask_filter.clone(),
            ..Default::default()
        };

        let device = if cli.use_gpu {
            if cli.gpu_device == "mps" {
                cellpose::core::Device::Metal
            } else {
                let ordinal: usize = cli.gpu_device.parse().unwrap_or(0);
                cellpose::core::Device::Cuda(ordinal)
            }
        } else {
            cellpose::core::Device::Cpu
        };

        match cellpose::train::train_seg(
            &model_path,
            &train_imgs,
            &train_lbls,
            &train_flows,
            &train_diams,
            test_imgs,
            test_lbls.map(|_| test_lbls.unwrap()),
            test_flows,
            &train_config,
            &device,
            &save_dir,
        ) {
            Ok(path) => {
                eprintln!("Training complete. Model saved to: {}", path.display());
            }
            Err(e) => {
                eprintln!("Training error: {}", e);
                std::process::exit(1);
            }
        }
        return;
    }

    // ── Build eval params ────────────────────────────────────────────
    let normalize_params = if cli.no_norm {
        Some(cellpose::transforms::NormalizeParams {
            normalize: false,
            ..Default::default()
        })
    } else if let Some(ref pct) = cli.norm_percentile {
        Some(cellpose::transforms::NormalizeParams {
            percentile: Some((pct[0], pct[1])),
            ..Default::default()
        })
    } else {
        None
    };

    let niter = if cli.niter == 0 { None } else { Some(cli.niter) };

    let params = cellpose::EvalParams {
        diameter: cli.diameter,
        flow_threshold: cli.flow_threshold,
        cellprob_threshold: cli.cellprob_threshold,
        min_size: cli.min_size,
        niter,
        augment: cli.augment,
        batch_size: cli.batch_size,
        bsize: cli.bsize,
        tile_overlap: cli.tile_overlap,
        normalize_params,
        channel_axis: cli.channel_axis,
        z_axis: cli.z_axis,
        stitch_threshold: cli.stitch_threshold,
        ..Default::default()
    };

    // ── Collect image files ──────────────────────────────────────────
    let image_files: Vec<PathBuf> = if let Some(ref dir) = cli.dir {
        match cellpose::io::get_image_files(
            Path::new(dir),
            "_masks",
            cli.img_filter.as_deref(),
            cli.look_one_level_down,
        ) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("Error finding images in {}: {}", dir, e);
                std::process::exit(1);
            }
        }
    } else if let Some(ref path) = cli.image_path {
        let p = PathBuf::from(path);
        if !p.exists() {
            eprintln!("Error: image not found: {}", path);
            std::process::exit(1);
        }
        vec![p]
    } else {
        vec![]
    };

    if image_files.is_empty() {
        eprintln!("No image files found.");
        std::process::exit(1);
    }

    eprintln!("Processing {} image(s)...\n", image_files.len());

    // ── Process images ───────────────────────────────────────────────
    let mut total_cells = 0u64;

    for (idx, path) in image_files.iter().enumerate() {
        let fname = path.file_name().unwrap_or_default().to_string_lossy();
        eprintln!("[{}/{}] {}", idx + 1, image_files.len(), fname);

        // Read image
        let img = match cellpose::io::imread(path) {
            Ok(img) => img,
            Err(e) => {
                eprintln!("  read error: {}", e);
                continue;
            }
        };

        let img_shape = img.shape().to_vec();

        // Set up progress bar for tile-level progress
        let pb = ProgressBar::new(0);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("  {spinner:.green} [{bar:30.cyan/dim}] {pos}/{len} tiles ({eta})")
                .unwrap_or_else(|_| ProgressStyle::default_bar())
                .progress_chars("=>-"),
        );
        let pb_clone = pb.clone();
        let progress_fn: cellpose::ProgressFn = Arc::new(move |done, total| {
            pb_clone.set_length(total as u64);
            pb_clone.set_position(done as u64);
        });

        let mut params_with_progress = params.clone();
        params_with_progress.progress = Some(progress_fn);

        // Run segmentation
        let t0 = Instant::now();
        let result = if cli.do_3d {
            model.eval_3d(&img, &params_with_progress)
        } else {
            model.eval(&img, &params_with_progress)
        };

        pb.finish_and_clear();

        let output = match result {
            Ok(o) => o,
            Err(e) => {
                eprintln!("  segmentation error: {}", e);
                continue;
            }
        };

        let elapsed = t0.elapsed().as_secs_f64();
        let n_cells = output.masks.iter().copied().max().unwrap_or(0);
        total_cells += n_cells as u64;
        eprintln!("  {} cells ({:.1}s)", n_cells, elapsed);

        // ── Determine output directory ───────────────────────────────
        let save_dir = cli.savedir.as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(|| path.parent().unwrap_or(Path::new(".")).to_path_buf());
        std::fs::create_dir_all(&save_dir).ok();

        let stem = path.file_stem().unwrap_or_default().to_string_lossy();

        // ── Get 2D masks for output ──────────────────────────────────
        let is_3d = output.masks.ndim() == 3;
        let masks_2d: Array2<i32> = if is_3d {
            // For 3D, we save the full stack as TIFF; for 2D outputs take max-projection
            let m3 = output.masks.clone()
                .into_dimensionality::<ndarray::Ix3>()
                .expect("3D mask should have 3 dimensions");
            max_project_labels(&m3)
        } else {
            output.masks.clone()
                .into_dimensionality::<ndarray::Ix2>()
                .expect("2D mask should have 2 dimensions")
        };

        // Optionally exclude masks on edges
        let masks_2d = if cli.exclude_on_edges {
            exclude_edge_masks(&masks_2d)
        } else {
            masks_2d
        };

        // ── Save mask PNG (colored) ──────────────────────────────────
        if cli.save_png {
            let out = save_dir.join(format!("{}{}.png", stem, cli.output_name));
            match save_mask_png(&masks_2d, &out) {
                Ok(()) => if cli.verbose { eprintln!("    saved {}", out.display()); },
                Err(e) => eprintln!("    error saving PNG: {}", e),
            }
        }

        // ── Save mask TIFF (label image) ─────────────────────────────
        if cli.save_tif {
            let out = save_dir.join(format!("{}{}.tif", stem, cli.output_name));
            if is_3d {
                let m3 = output.masks.clone()
                    .into_dimensionality::<ndarray::Ix3>()
                    .expect("3D mask");
                match save_mask_tif_3d(&m3, &out) {
                    Ok(()) => if cli.verbose { eprintln!("    saved {}", out.display()); },
                    Err(e) => eprintln!("    error saving 3D TIF: {}", e),
                }
            } else {
                match save_mask_tif(&masks_2d, &out) {
                    Ok(()) => if cli.verbose { eprintln!("    saved {}", out.display()); },
                    Err(e) => eprintln!("    error saving TIF: {}", e),
                }
            }
        }

        // ── Save flow visualisation ──────────────────────────────────
        if cli.save_flows {
            let out = save_dir.join(format!("{}_cp_flows.png", stem));
            let flow_shape = output.flows.shape();
            // flows are (2, H, W) for 2D
            if flow_shape.len() == 3 && flow_shape[0] == 2 {
                let flows = output.flows.clone()
                    .into_dimensionality::<ndarray::Ix3>()
                    .expect("flow shape");
                match save_flows_png(&flows, &output.cellprob, &out) {
                    Ok(()) => if cli.verbose { eprintln!("    saved {}", out.display()); },
                    Err(e) => eprintln!("    error saving flows: {}", e),
                }
            }
        }

        // ── Save outlines ────────────────────────────────────────────
        if cli.save_outlines {
            let outlines = cellpose::utils::masks_to_outlines(&masks_2d);
            let out = save_dir.join(format!("{}_cp_outlines.png", stem));

            // Overlay outlines on the original image if it's 2D RGB
            match save_outlines_png(&outlines, &masks_2d, &img_shape, &out) {
                Ok(()) => if cli.verbose { eprintln!("    saved {}", out.display()); },
                Err(e) => eprintln!("    error saving outlines: {}", e),
            }
        }

        // ── Save outline coordinates as TXT ──────────────────────────
        if cli.save_txt {
            let outlines = cellpose::utils::masks_to_outlines(&masks_2d);
            let out = save_dir.join(format!("{}_cp_outlines.txt", stem));
            match save_outlines_txt(&outlines, &masks_2d, &out) {
                Ok(()) => if cli.verbose { eprintln!("    saved {}", out.display()); },
                Err(e) => eprintln!("    error saving outlines TXT: {}", e),
            }
        }
    }

    eprintln!("\nDone. {} images, {} total cells.", image_files.len(), total_cells);
}

// ═════════════════════════════════════════════════════════════════════════════
// Output helpers
// ═════════════════════════════════════════════════════════════════════════════

/// Generate a distinct RGB color for a label index.
fn label_color(label: usize) -> [u8; 3] {
    if label == 0 {
        return [0, 0, 0];
    }
    // Use golden-ratio-based hue spacing for perceptually distinct colors
    let hue = ((label as f64) * 0.618033988749895) % 1.0;
    let (r, g, b) = hsv_to_rgb(hue, 0.8, 0.9);
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

fn hsv_to_rgb(h: f64, s: f64, v: f64) -> (f64, f64, f64) {
    let i = (h * 6.0).floor() as usize;
    let f = h * 6.0 - i as f64;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// Save colored mask PNG.
fn save_mask_png(masks: &Array2<i32>, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let (h, w) = masks.dim();
    let max_label = *masks.iter().max().unwrap_or(&0) as usize;
    let colors: Vec<[u8; 3]> = (0..=max_label).map(label_color).collect();

    let mut buf = vec![0u8; h * w * 3];
    for y in 0..h {
        for x in 0..w {
            let label = masks[[y, x]] as usize;
            let c = colors.get(label).copied().unwrap_or([0, 0, 0]);
            let idx = (y * w + x) * 3;
            buf[idx] = c[0];
            buf[idx + 1] = c[1];
            buf[idx + 2] = c[2];
        }
    }
    let img = image::RgbImage::from_raw(w as u32, h as u32, buf)
        .ok_or("failed to create image buffer")?;
    img.save(path)?;
    Ok(())
}

/// Save 16-bit label TIFF.
fn save_mask_tif(masks: &Array2<i32>, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let (h, w) = masks.dim();
    let data: Vec<u16> = masks.iter().map(|&v| v.max(0) as u16).collect();
    let img = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(w as u32, h as u32, data)
        .ok_or("failed to create image buffer")?;
    img.save(path)?;
    Ok(())
}

/// Save 3D label TIFF stack.
fn save_mask_tif_3d(masks: &Array3<i32>, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use std::fs::File;
    use std::io::BufWriter;
    use tiff::encoder::TiffEncoder;

    let (nz, h, w) = masks.dim();
    let file = File::create(path)?;
    let mut encoder = TiffEncoder::new(BufWriter::new(file))
        .map_err(|e| format!("TIFF encode error: {}", e))?;

    for z in 0..nz {
        let data: Vec<u16> = masks.slice(ndarray::s![z, .., ..])
            .iter()
            .map(|&v| v.max(0) as u16)
            .collect();
        encoder.write_image::<tiff::encoder::colortype::Gray16>(w as u32, h as u32, &data)
            .map_err(|e| format!("TIFF write error: {}", e))?;
    }
    Ok(())
}

/// Save flow-field visualisation as HSV-encoded PNG.
/// Channel 0 = dY, channel 1 = dX → hue = angle, saturation = magnitude, value = cellprob.
fn save_flows_png(
    flows: &Array3<f32>,
    cellprob: &ndarray::ArrayD<f32>,
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let (_, h, w) = flows.dim();
    let mut buf = vec![0u8; h * w * 3];

    // Find max magnitude for normalization
    let mut max_mag: f32 = 0.0;
    for y in 0..h {
        for x in 0..w {
            let dy = flows[[0, y, x]];
            let dx = flows[[1, y, x]];
            let mag = (dy * dy + dx * dx).sqrt();
            if mag > max_mag { max_mag = mag; }
        }
    }
    if max_mag < 1e-6 { max_mag = 1.0; }

    for y in 0..h {
        for x in 0..w {
            let dy = flows[[0, y, x]];
            let dx = flows[[1, y, x]];
            let mag = (dy * dy + dx * dx).sqrt();
            let angle = dy.atan2(dx); // -pi..pi
            let hue = ((angle + std::f32::consts::PI) / (2.0 * std::f32::consts::PI)) as f64;
            let sat = (mag / max_mag).min(1.0) as f64;

            // Use cellprob as value channel (sigmoid-scaled)
            let cp = cellprob[IxDyn(&[y, x])];
            let val = (1.0 / (1.0 + (-cp).exp())) as f64;

            let (r, g, b) = hsv_to_rgb(hue, sat, val);
            let idx = (y * w + x) * 3;
            buf[idx] = (r * 255.0) as u8;
            buf[idx + 1] = (g * 255.0) as u8;
            buf[idx + 2] = (b * 255.0) as u8;
        }
    }
    let img = image::RgbImage::from_raw(w as u32, h as u32, buf)
        .ok_or("failed to create image buffer")?;
    img.save(path)?;
    Ok(())
}

/// Save outlines as white-on-black PNG (or overlay on image if available).
fn save_outlines_png(
    outlines: &Array2<bool>,
    masks: &Array2<i32>,
    _img_shape: &[usize],
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let (h, w) = outlines.dim();
    let mut buf = vec![0u8; h * w * 3];

    // Draw colored outlines on black background
    for y in 0..h {
        for x in 0..w {
            if outlines[[y, x]] {
                let label = masks[[y, x]] as usize;
                let c = label_color(label);
                let idx = (y * w + x) * 3;
                buf[idx] = c[0];
                buf[idx + 1] = c[1];
                buf[idx + 2] = c[2];
            }
        }
    }

    let img = image::RgbImage::from_raw(w as u32, h as u32, buf)
        .ok_or("failed to create image buffer")?;
    img.save(path)?;
    Ok(())
}

/// Save outline coordinates as TXT (ImageJ compatible).
/// One line per mask: comma-separated x,y pairs.
fn save_outlines_txt(
    outlines: &Array2<bool>,
    masks: &Array2<i32>,
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::collections::HashMap;
    use std::io::Write;

    let (h, w) = outlines.dim();
    let max_label = *masks.iter().max().unwrap_or(&0) as usize;

    // Collect outline pixels per label
    let mut label_pixels: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for y in 0..h {
        for x in 0..w {
            if outlines[[y, x]] {
                let label = masks[[y, x]] as usize;
                if label > 0 {
                    label_pixels.entry(label).or_default().push((x, y));
                }
            }
        }
    }

    let mut f = std::fs::File::create(path)?;
    for label in 1..=max_label {
        if let Some(pixels) = label_pixels.get(&label) {
            let coords: Vec<String> = pixels.iter()
                .map(|(x, y)| format!("{},{}", x, y))
                .collect();
            writeln!(f, "{}", coords.join(","))?;
        }
    }
    Ok(())
}

/// Max-projection of 3D label mask to 2D (takes the label with the largest area at each pixel).
fn max_project_labels(masks: &Array3<i32>) -> Array2<i32> {
    let (nz, h, w) = masks.dim();
    let mut out = Array2::<i32>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            // Take the first non-zero label found (top-most z-slice)
            for z in 0..nz {
                let v = masks[[z, y, x]];
                if v > 0 {
                    out[[y, x]] = v;
                    break;
                }
            }
        }
    }
    out
}

/// Remove masks that touch any edge of the image.
fn exclude_edge_masks(masks: &Array2<i32>) -> Array2<i32> {
    use std::collections::HashSet;
    let (h, w) = masks.dim();
    let mut edge_labels = HashSet::new();

    // Top and bottom rows
    for x in 0..w {
        let top = masks[[0, x]];
        let bot = masks[[h - 1, x]];
        if top > 0 { edge_labels.insert(top); }
        if bot > 0 { edge_labels.insert(bot); }
    }
    // Left and right columns
    for y in 0..h {
        let left = masks[[y, 0]];
        let right = masks[[y, w - 1]];
        if left > 0 { edge_labels.insert(left); }
        if right > 0 { edge_labels.insert(right); }
    }

    if edge_labels.is_empty() {
        return masks.clone();
    }

    masks.mapv(|v| if edge_labels.contains(&v) { 0 } else { v })
}
