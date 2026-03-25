use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "cellpose", version, about = "Cell and nucleus segmentation")]
struct Cli {
    /// Use GPU if available
    #[arg(long)]
    use_gpu: bool,

    /// Which GPU device to use
    #[arg(long, default_value_t = 0)]
    gpu_device: usize,

    /// Folder containing data to run or train on
    #[arg(long)]
    dir: Option<String>,

    /// Single image path
    #[arg(long)]
    image_path: Option<String>,

    /// Pretrained model path (default: ~/.cellpose/models/cpsam.pth)
    #[arg(long)]
    pretrained_model: Option<String>,

    /// Cell diameter (pixels). 0 = auto-estimate
    #[arg(long)]
    diameter: Option<f32>,

    /// Disable image normalization
    #[arg(long)]
    no_norm: bool,

    /// Process as 3D stack
    #[arg(long)]
    do_3d: bool,

    /// Flow error threshold (default 0.4)
    #[arg(long, default_value_t = 0.4)]
    flow_threshold: f32,

    /// Cell probability threshold (default 0.0)
    #[arg(long, default_value_t = 0.0)]
    cellprob_threshold: f32,

    /// Minimum mask size in pixels
    #[arg(long, default_value_t = 15)]
    min_size: i32,

    /// Save masks as PNG
    #[arg(long)]
    save_png: bool,

    /// Save masks as TIF
    #[arg(long)]
    save_tif: bool,

    /// Output directory
    #[arg(long)]
    savedir: Option<String>,

    /// Train mode
    #[arg(long)]
    train: bool,

    /// Show verbose output
    #[arg(long)]
    verbose: bool,

    /// Download the pretrained CP-SAM model from Google Drive
    #[arg(long)]
    download_model: bool,
}

fn main() {
    let cli = Cli::parse();
    env_logger::init();
    log::info!("cellpose-rs v{}", env!("CARGO_PKG_VERSION"));

    // Handle model download
    if cli.download_model {
        match cellpose::network::download_model(true) {
            Ok(path) => {
                println!("Model ready at: {}", path.display());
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

    if cli.dir.is_none() && cli.image_path.is_none() {
        eprintln!("Error: provide --dir or --image_path (or --download-model)");
        std::process::exit(1);
    }

    // Resolve model path
    let model_path = if let Some(ref p) = cli.pretrained_model {
        PathBuf::from(p)
    } else {
        let default = cellpose::network::default_model_path();
        if !default.exists() {
            eprintln!(
                "No model found at {}. Run with --download-model first, or specify --pretrained-model.",
                default.display()
            );
            std::process::exit(1);
        }
        default
    };

    // Select device
    let device = if cli.use_gpu {
        cellpose::core::Device::Cuda(cli.gpu_device)
    } else {
        cellpose::core::Device::Cpu
    };

    // Load model
    eprintln!("Loading model from {} ...", model_path.display());
    let model = match cellpose::CellposeModel::new(&model_path, device, None) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading model: {}", e);
            std::process::exit(1);
        }
    };
    eprintln!("Model loaded (diam_mean={:.1})", model.diam_mean);

    // Build eval params
    let normalize_params = if cli.no_norm {
        Some(cellpose::transforms::NormalizeParams {
            normalize: false,
            ..Default::default()
        })
    } else {
        None
    };

    let params = cellpose::EvalParams {
        diameter: cli.diameter,
        flow_threshold: cli.flow_threshold,
        cellprob_threshold: cli.cellprob_threshold,
        min_size: cli.min_size,
        normalize_params,
        ..Default::default()
    };

    // Collect image files
    let image_files: Vec<PathBuf> = if let Some(ref dir) = cli.dir {
        cellpose::io::get_image_files(std::path::Path::new(dir), "_masks", None, false)
            .unwrap_or_default()
    } else if let Some(ref path) = cli.image_path {
        vec![PathBuf::from(path)]
    } else {
        vec![]
    };

    if image_files.is_empty() {
        eprintln!("No image files found");
        std::process::exit(1);
    }

    eprintln!("Processing {} image(s)...", image_files.len());

    for path in image_files.iter() {
        let path: &std::path::Path = path.as_ref();
        eprintln!("  {}", path.display());

        // Read image
        let img = match cellpose::io::imread(path) {
            Ok(img) => img,
            Err(e) => {
                eprintln!("    Error reading: {}", e);
                continue;
            }
        };

        // Run segmentation
        let result = if cli.do_3d {
            model.eval_3d(&img, &params)
        } else {
            model.eval(&img, &params)
        };

        match result {
            Ok(output) => {
                let n_cells = output.masks.iter().copied().max().unwrap_or(0);
                eprintln!("    Detected {} cells", n_cells);

                // Save outputs
                let save_dir = cli.savedir.as_ref().map(PathBuf::from)
                    .unwrap_or_else(|| path.parent().unwrap_or(std::path::Path::new(".")).to_path_buf());

                let stem = path.file_stem().unwrap_or_default().to_string_lossy();

                if cli.save_png {
                    let mask_path = save_dir.join(format!("{}_cp_masks.png", stem));
                    let masks_2d = output.masks.clone()
                        .into_dimensionality::<ndarray::Ix2>()
                        .unwrap_or_else(|_| {
                            // For 3D, save first slice
                            let s = output.masks.shape();
                            ndarray::Array2::from_shape_fn((s[s.len()-2], s[s.len()-1]), |_| 0)
                        });
                    if let Err(e) = save_mask_png(&masks_2d, &mask_path) {
                        eprintln!("    Error saving PNG: {}", e);
                    } else {
                        eprintln!("    Saved {}", mask_path.display());
                    }
                }

                if cli.save_tif {
                    let mask_path = save_dir.join(format!("{}_cp_masks.tif", stem));
                    let masks_2d = output.masks.clone()
                        .into_dimensionality::<ndarray::Ix2>()
                        .unwrap_or_else(|_| {
                            let s = output.masks.shape();
                            ndarray::Array2::from_shape_fn((s[s.len()-2], s[s.len()-1]), |_| 0)
                        });
                    if let Err(e) = save_mask_tif(&masks_2d, &mask_path) {
                        eprintln!("    Error saving TIF: {}", e);
                    } else {
                        eprintln!("    Saved {}", mask_path.display());
                    }
                }
            }
            Err(e) => {
                eprintln!("    Error: {}", e);
            }
        }
    }

    eprintln!("Done.");
}

fn save_mask_png(masks: &ndarray::Array2<i32>, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let (h, w) = masks.dim();
    let mut imgbuf = image::RgbImage::new(w as u32, h as u32);

    // Generate colors for each label
    let max_label = *masks.iter().max().unwrap_or(&0) as usize;
    let colors: Vec<[u8; 3]> = (0..=max_label)
        .map(|i| {
            if i == 0 {
                [0, 0, 0]
            } else {
                // Simple hash-based coloring
                let r = ((i * 67 + 37) % 205 + 50) as u8;
                let g = ((i * 131 + 89) % 205 + 50) as u8;
                let b = ((i * 199 + 53) % 205 + 50) as u8;
                [r, g, b]
            }
        })
        .collect();

    for y in 0..h {
        for x in 0..w {
            let label = masks[[y, x]] as usize;
            let c = colors.get(label).copied().unwrap_or([0, 0, 0]);
            imgbuf.put_pixel(x as u32, y as u32, image::Rgb(c));
        }
    }

    imgbuf.save(path)?;
    Ok(())
}

fn save_mask_tif(masks: &ndarray::Array2<i32>, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let (h, w) = masks.dim();
    let data: Vec<u16> = masks.iter().map(|&v| v as u16).collect();
    let img = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(w as u32, h as u32, data)
        .ok_or("Failed to create image buffer")?;
    img.save(path)?;
    Ok(())
}
