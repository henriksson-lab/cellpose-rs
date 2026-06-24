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
    #[arg(long = "use_gpu", alias = "use-gpu")]
    use_gpu: bool,

    /// Which GPU device to use (integer for CUDA, "mps" for Apple Metal)
    #[arg(long = "gpu_device", alias = "gpu-device", default_value = "0")]
    gpu_device: String,

    // ── Input ────────────────────────────────────────────────────────
    /// Folder containing images to segment
    #[arg(long)]
    dir: Option<String>,

    /// Single image path (alternative to --dir)
    #[arg(long = "image_path", alias = "image-path")]
    image_path: Option<String>,

    /// Also search one level of subdirectories in --dir
    #[arg(long = "look_one_level_down", alias = "look-one-level-down")]
    look_one_level_down: bool,

    /// Only process images whose name ends with this string
    #[arg(long = "img_filter", alias = "img-filter")]
    img_filter: Option<String>,

    /// Axis of image corresponding to channels
    #[arg(long = "channel_axis", alias = "channel-axis")]
    channel_axis: Option<usize>,

    /// Axis of image corresponding to Z dimension
    #[arg(long = "z_axis", alias = "z-axis")]
    z_axis: Option<usize>,

    // ── Model ────────────────────────────────────────────────────────
    /// Path to pretrained model file (default: ~/.cellpose/models/cpsam)
    #[arg(long = "pretrained_model", alias = "pretrained-model")]
    pretrained_model: Option<String>,

    /// Download the pretrained CP-SAM model
    #[arg(long = "download_model", alias = "download-model")]
    download_model: bool,

    /// Disable Python-compatible bfloat16 model inference
    #[arg(long = "no_bfloat16", alias = "no-bfloat16")]
    no_bfloat16: bool,

    // ── Algorithm ────────────────────────────────────────────────────
    /// Cell diameter in pixels (default 30). Cells are rescaled to the training diameter.
    #[arg(long)]
    diameter: Option<f32>,

    /// Disable image normalization
    #[arg(long = "no_norm", alias = "no-norm")]
    no_norm: bool,

    /// Invert image intensities during normalization
    #[arg(long)]
    invert: bool,

    /// Normalization percentile range (two values, e.g. --norm_percentile 1 99)
    #[arg(long = "norm_percentile", alias = "norm-percentile", num_args = 2, value_names = &["LOW", "HIGH"])]
    norm_percentile: Option<Vec<f64>>,

    /// Process images as 3D stacks
    #[arg(long = "do_3D", aliases = ["do_3d", "do-3d"])]
    do_3d: bool,

    /// Stitch 2D masks across Z slices using this IoU threshold (0 = disabled)
    #[arg(
        long = "stitch_threshold",
        alias = "stitch-threshold",
        default_value_t = 0.0
    )]
    stitch_threshold: f32,

    /// Stddev for smoothing 3D flows in Z/Y/X order
    #[arg(long = "flow3D_smooth", aliases = ["flow3d_smooth", "flow3d-smooth"], num_args = 1..=3)]
    flow3d_smooth: Vec<f32>,

    /// Flow error threshold (0 disables flow QC). Default: 0.4
    #[arg(
        long = "flow_threshold",
        alias = "flow-threshold",
        default_value_t = 0.4
    )]
    flow_threshold: f32,

    /// Cell probability threshold. Default: 0.0
    #[arg(
        long = "cellprob_threshold",
        alias = "cellprob-threshold",
        default_value_t = 0.0
    )]
    cellprob_threshold: f32,

    /// Minimum mask size in pixels (-1 to disable). Default: 15
    #[arg(long = "min_size", alias = "min-size", default_value_t = 15)]
    min_size: i32,

    /// Number of Euler-integration iterations (0 = auto-scale with diameter)
    #[arg(long, default_value_t = 0)]
    niter: usize,

    /// Anisotropy of volume in 3D
    #[arg(long, default_value_t = 1.0)]
    anisotropy: f32,

    /// Use test-time augmentation (flip tiles)
    #[arg(long)]
    augment: bool,

    /// Inference batch size. Default: 8
    #[arg(long = "batch_size", alias = "batch-size", default_value_t = 8)]
    batch_size: usize,

    /// Tile size in pixels. Default: 256
    #[arg(long, default_value_t = 256)]
    bsize: usize,

    /// Tile overlap fraction. Default: 0.1
    #[arg(long = "tile_overlap", alias = "tile-overlap", default_value_t = 0.1)]
    tile_overlap: f64,

    /// Discard masks touching image edges
    #[arg(long = "exclude_on_edges", alias = "exclude-on-edges")]
    exclude_on_edges: bool,

    /// Disable resampling flows/cellprob to original image size before masks
    #[arg(long = "no_resample", alias = "no-resample")]
    no_resample: bool,

    /// Accepted for Python CLI compatibility; interpolation is always used where available
    #[arg(long = "no_interp", alias = "no-interp")]
    no_interp: bool,

    // ── Output ───────────────────────────────────────────────────────
    /// Save masks as PNG (colored)
    #[arg(long = "save_png", alias = "save-png")]
    save_png: bool,

    /// Save masks as 16-bit TIFF (label image)
    #[arg(long = "save_tif", alias = "save-tif")]
    save_tif: bool,

    /// Save flow field visualisation as PNG
    #[arg(long = "save_flows", alias = "save-flows")]
    save_flows: bool,

    /// Save cell outlines as PNG
    #[arg(long = "save_outlines", alias = "save-outlines")]
    save_outlines: bool,

    /// Save outline coordinates as TXT (ImageJ compatible)
    #[arg(long = "save_txt", alias = "save-txt")]
    save_txt: bool,

    /// Suffix for saved mask files (default: _cp_masks)
    #[arg(
        long = "output_name",
        alias = "output-name",
        default_value = "_cp_masks"
    )]
    output_name: String,

    /// Output directory (defaults to input image directory)
    #[arg(long)]
    savedir: Option<String>,

    // ── Training ──────────────────────────────────────────────────────
    /// Enable training mode (fine-tune on images in --dir)
    #[arg(long)]
    train: bool,

    /// Test data directory (for validation during training)
    #[arg(long = "test_dir", alias = "test-dir")]
    test_dir: Option<String>,

    /// Python-style file list for training/testing paths and probabilities.
    ///
    /// Text files may contain rows like `train,path,prob` or `test,path,prob`.
    /// Python pickled `.npy` dictionaries are recognized but not yet decoded.
    #[arg(long = "file_list", alias = "file-list")]
    file_list: Option<String>,

    /// Suffix for mask files (default: _masks)
    #[arg(long = "mask_filter", alias = "mask-filter", default_value = "_masks")]
    mask_filter: String,

    /// Learning rate (default: 1e-5)
    #[arg(
        long = "learning_rate",
        alias = "learning-rate",
        default_value_t = 1e-5
    )]
    learning_rate: f64,

    /// Number of training epochs (default: 100)
    #[arg(long = "n_epochs", alias = "n-epochs", default_value_t = 100)]
    n_epochs: usize,

    /// Training batch size. Default: 1
    #[arg(
        long = "train_batch_size",
        alias = "train-batch-size",
        default_value_t = 1
    )]
    train_batch_size: usize,

    /// Weight decay (default: 0.1)
    #[arg(long = "weight_decay", alias = "weight-decay", default_value_t = 0.1)]
    weight_decay: f64,

    /// Number of train images per epoch. Default is to use all train images.
    #[arg(long = "nimg_per_epoch", alias = "nimg-per-epoch")]
    nimg_per_epoch: Option<usize>,

    /// Number of test images per epoch. Default is to use all test images.
    #[arg(long = "nimg_test_per_epoch", alias = "nimg-test-per-epoch")]
    nimg_test_per_epoch: Option<usize>,

    /// Training sampling probabilities, comma/space-separated or a file of numbers.
    #[arg(long = "train_probs", alias = "train-probs")]
    train_probs: Option<String>,

    /// Test sampling probabilities, comma/space-separated or a file of numbers.
    #[arg(long = "test_probs", alias = "test-probs")]
    test_probs: Option<String>,

    /// Minimum number of masks a training image must have to be used. Default: 5
    #[arg(
        long = "min_train_masks",
        alias = "min-train-masks",
        default_value_t = 5
    )]
    min_train_masks: usize,

    /// Read training images and labels from file lists per batch instead of preloading them
    #[arg(long = "no_load_files", alias = "no-load-files")]
    no_load_files: bool,

    /// Save checkpoint every N epochs (default: 100)
    #[arg(long = "save_every", alias = "save-every", default_value_t = 100)]
    save_every: usize,

    /// Save separate epoch checkpoint files. Requires --save_every.
    #[arg(long = "save_each", alias = "save-each")]
    save_each: bool,

    /// Name for saved model
    #[arg(long = "model_name_out", alias = "model-name-out")]
    model_name_out: Option<String>,

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "SGD", default_value_t = 0)]
    sgd: i32,

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "diam_mean", alias = "diam-mean", default_value_t = 30.0)]
    diam_mean: f32,

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "train_size", alias = "train-size")]
    train_size: bool,

    // ── Misc ─────────────────────────────────────────────────────────
    /// Show verbose output
    #[arg(long)]
    verbose: bool,
}

#[derive(Debug, Default)]
struct FileListInputs {
    train_files: Vec<PathBuf>,
    test_files: Option<Vec<PathBuf>>,
    train_probs: Option<Vec<f64>>,
    test_probs: Option<Vec<f64>>,
    compute_flows: bool,
}

fn parse_probability_values(raw: &str, name: &str) -> Result<Vec<f64>, String> {
    let text = if Path::new(raw).exists() {
        std::fs::read_to_string(raw)
            .map_err(|e| format!("failed to read {} from {}: {}", name, raw, e))?
    } else {
        raw.to_string()
    };

    let values: Result<Vec<f64>, String> = text
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<f64>()
                .map_err(|_| format!("{} contains non-numeric value {:?}", name, s))
        })
        .collect();
    let values = values?;
    if values.is_empty() {
        return Err(format!("{} did not contain any probabilities", name));
    }
    Ok(values)
}

fn parse_optional_prob(value: Option<&str>, name: &str) -> Result<Option<Vec<f64>>, String> {
    value
        .map(|raw| parse_probability_values(raw, name).map(Some))
        .unwrap_or(Ok(None))
}

fn parse_file_list(path: &Path) -> Result<FileListInputs, String> {
    if !path.exists() {
        return Err(format!("{} does not exist", path.display()));
    }
    if path.extension().and_then(|s| s.to_str()) == Some("npy") {
        return Err(format!(
            "{} is a Python pickled NumPy file-list dictionary; decoding that format is not implemented yet. Use a text/CSV file with rows `train,path,prob` or `test,path,prob`.",
            path.display()
        ));
    }

    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read file_list {}: {}", path.display(), e))?;
    let base_dir = path.parent().unwrap_or(Path::new("."));
    let mut out = FileListInputs::default();
    let mut section: Option<&'static str> = None;

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower == "[train]" || lower == "train_files:" {
            section = Some("train");
            continue;
        }
        if lower == "[test]" || lower == "test_files:" {
            section = Some("test");
            continue;
        }
        if lower == "compute_flows=true" || lower == "compute_flows: true" {
            out.compute_flows = true;
            continue;
        }

        let fields: Vec<&str> = line
            .split(|c| c == ',' || c == '\t')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if fields.is_empty() {
            continue;
        }

        let (kind, path_field, prob_field) = match fields[0].to_ascii_lowercase().as_str() {
            "train" | "train_files" => ("train", fields.get(1), fields.get(2)),
            "test" | "test_files" => ("test", fields.get(1), fields.get(2)),
            _ => (section.unwrap_or("train"), fields.first(), fields.get(1)),
        };
        let Some(path_field) = path_field else {
            return Err(format!(
                "file_list {} line {} has no image path",
                path.display(),
                line_no + 1
            ));
        };
        let image_path = PathBuf::from(path_field);
        let image_path = if image_path.is_absolute() {
            image_path
        } else {
            base_dir.join(image_path)
        };
        let prob = match prob_field {
            Some(value) => Some(value.parse::<f64>().map_err(|_| {
                format!(
                    "file_list {} line {} has non-numeric probability {:?}",
                    path.display(),
                    line_no + 1,
                    value
                )
            })?),
            None => None,
        };

        if kind == "test" {
            out.test_files.get_or_insert_with(Vec::new).push(image_path);
            if let Some(prob) = prob {
                out.test_probs.get_or_insert_with(Vec::new).push(prob);
            }
        } else {
            out.train_files.push(image_path);
            if let Some(prob) = prob {
                out.train_probs.get_or_insert_with(Vec::new).push(prob);
            }
        }
    }

    if out.train_files.is_empty() {
        return Err(format!("file_list {} has no train files", path.display()));
    }
    if matches!(out.train_probs.as_ref(), Some(probs) if probs.len() != out.train_files.len()) {
        return Err(format!(
            "file_list {} has train probabilities for only some train files",
            path.display()
        ));
    }
    if let (Some(files), Some(probs)) = (&out.test_files, &out.test_probs) {
        if files.len() != probs.len() {
            return Err(format!(
                "file_list {} has test probabilities for only some test files",
                path.display()
            ));
        }
    }
    Ok(out)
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
        match cellpose::models::cache_cpsam_model_path() {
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
        let candidate = PathBuf::from(p);
        if candidate.exists() {
            candidate
        } else {
            let user_models = cellpose::models::get_user_models().unwrap_or_default();
            let is_known_model = cellpose::models::MODEL_NAMES.contains(&p.as_str())
                || user_models.iter().any(|name| name == p);
            if is_known_model {
                let known_path = cellpose::network::default_model_dir().join(p);
                if p == "cpsam" && !known_path.exists() {
                    cellpose::models::model_path("cpsam", 0).unwrap_or_else(|e| {
                        eprintln!("Error downloading default model: {}", e);
                        std::process::exit(1);
                    })
                } else {
                    known_path
                }
            } else {
                eprintln!(
                    "Warning: pretrained model {} not found, using default model",
                    p
                );
                cellpose::models::model_path("cpsam", 0).unwrap_or_else(|e| {
                    eprintln!("Error downloading default model: {}", e);
                    std::process::exit(1);
                })
            }
        }
    } else {
        cellpose::models::model_path("cpsam", 0).unwrap_or_else(|e| {
            eprintln!("Error downloading default model: {}", e);
            std::process::exit(1);
        })
    };

    // ── Select device ────────────────────────────────────────────────
    let (device, gpu_used) = match cellpose::core::assign_device(true, cli.use_gpu, &cli.gpu_device)
    {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("Error selecting device: {}", e);
            std::process::exit(1);
        }
    };

    // Warn if GPU requested but not available
    if cli.use_gpu && !gpu_used {
        eprintln!("Warning: GPU requested but not available. Falling back to CPU.");
        eprintln!(
            "  CUDA compiled: {}",
            cellpose::core::Device::cuda_is_available()
        );
        eprintln!(
            "  Metal compiled: {}",
            cellpose::core::Device::metal_is_available()
        );
        eprintln!("  Build with: cargo build --release --features cuda");
    }
    eprintln!("Device: {}", device);

    // ── Load model ───────────────────────────────────────────────────
    eprintln!("Loading model from {} ...", model_path.display());
    let t0 = Instant::now();
    let model = match cellpose::CellposeModel::new_with_dtype(
        &model_path,
        device.clone(),
        None,
        !cli.no_bfloat16,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error loading model: {}", e);
            std::process::exit(1);
        }
    };
    eprintln!(
        "Model loaded in {:.1}s (diam_mean={:.1})",
        t0.elapsed().as_secs_f64(),
        model.diam_mean
    );

    let normalize_params = if cli.no_norm {
        Some(cellpose::transforms::NormalizeParams {
            normalize: false,
            invert: cli.invert,
            ..Default::default()
        })
    } else if let Some(ref pct) = cli.norm_percentile {
        Some(cellpose::transforms::NormalizeParams {
            percentile: Some((pct[0], pct[1])),
            invert: cli.invert,
            ..Default::default()
        })
    } else if cli.invert {
        Some(cellpose::transforms::NormalizeParams {
            invert: true,
            ..Default::default()
        })
    } else {
        Some(Default::default())
    };

    // ── Training mode ────────────────────────────────────────────────
    if cli.train {
        if cli.save_each && cli.save_every == 0 {
            eprintln!("Error: --save_each requires --save_every greater than 0");
            std::process::exit(1);
        }
        if cli.sgd != 0 {
            eprintln!("Warning: --SGD is deprecated in Cellpose v4.0.1+; AdamW is used.");
        }
        if cli.train_size {
            eprintln!("Warning: --train_size is deprecated in Cellpose v4.0.1+ and is ignored.");
        }
        let _ = cli.diam_mean;

        let train_probs_arg = parse_optional_prob(cli.train_probs.as_deref(), "train_probs")
            .unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
        let test_probs_arg = parse_optional_prob(cli.test_probs.as_deref(), "test_probs")
            .unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });

        let file_list_inputs = cli
            .file_list
            .as_ref()
            .map(|path| parse_file_list(Path::new(path)))
            .transpose()
            .unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });

        let (
            train_files,
            train_labels_files,
            test_files,
            test_labels_files,
            train_probs,
            test_probs,
            load_files,
        ) = if let Some(inputs) = file_list_inputs {
            eprintln!(
                "Using file_list with {} training files",
                inputs.train_files.len()
            );
            if inputs.compute_flows {
                eprintln!(
                    "Warning: file_list compute_flows=true is accepted but explicit flow recomputation is not implemented; existing *_flows.tif files are used."
                );
            }
            let train_probs = train_probs_arg.or(inputs.train_probs);
            let test_probs = test_probs_arg.or(inputs.test_probs);
            (
                inputs.train_files,
                None,
                inputs.test_files,
                None,
                train_probs,
                test_probs,
                false,
            )
        } else {
            let train_dir = cli.dir.as_ref().unwrap_or_else(|| {
                eprintln!("Error: --dir is required for directory training");
                std::process::exit(1);
            });

            eprintln!("Finding training files in {} ...", train_dir);
            let train_files = match cellpose::io::get_image_files(
                Path::new(train_dir),
                &cli.mask_filter,
                cli.img_filter.as_deref(),
                cli.look_one_level_down,
            ) {
                Ok(files) => files,
                Err(e) => {
                    eprintln!("Error finding training files: {}", e);
                    std::process::exit(1);
                }
            };
            let (train_label_names, train_flow_names) = match cellpose::io::get_label_files(
                &train_files,
                &cli.mask_filter,
                cli.img_filter.as_deref(),
            ) {
                Ok(files) => files,
                Err(e) => {
                    eprintln!("Error finding training labels: {}", e);
                    std::process::exit(1);
                }
            };
            let train_labels_files = train_flow_names.or(train_label_names).unwrap_or_default();
            eprintln!("Found {} training files", train_files.len());

            let test_files0 = match cli.test_dir.as_ref() {
                Some(td) => match cellpose::io::get_image_files(
                    Path::new(td),
                    &cli.mask_filter,
                    cli.img_filter.as_deref(),
                    cli.look_one_level_down,
                ) {
                    Ok(files) => Some(files),
                    Err(e) => {
                        eprintln!("Warning: failed to find test files: {}", e);
                        None
                    }
                },
                None => None,
            };
            let (test_files, test_labels_files) = match test_files0 {
                Some(files) => match cellpose::io::get_label_files(
                    &files,
                    &cli.mask_filter,
                    cli.img_filter.as_deref(),
                ) {
                    Ok((label_names, flow_names)) => (
                        Some(files),
                        Some(flow_names.or(label_names).unwrap_or_default()),
                    ),
                    Err(e) => {
                        eprintln!(
                            "Warning: failed to find test labels, not using test set: {}",
                            e
                        );
                        (None, None)
                    }
                },
                None => (None, None),
            };

            (
                train_files,
                Some(train_labels_files),
                test_files,
                test_labels_files,
                train_probs_arg,
                test_probs_arg,
                !cli.no_load_files,
            )
        };

        let save_root = cli
            .savedir
            .as_ref()
            .map(PathBuf::from)
            .or_else(|| cli.dir.as_ref().map(PathBuf::from))
            .or_else(|| {
                cli.file_list
                    .as_ref()
                    .and_then(|path| Path::new(path).parent().map(PathBuf::from))
            })
            .unwrap_or_else(|| PathBuf::from("."));

        let train_config = cellpose::TrainConfig {
            learning_rate: cli.learning_rate,
            weight_decay: cli.weight_decay,
            n_epochs: cli.n_epochs,
            batch_size: cli.train_batch_size,
            save_every: cli.save_every,
            save_each: cli.save_each,
            nimg_per_epoch: cli.nimg_per_epoch,
            nimg_test_per_epoch: cli.nimg_test_per_epoch,
            crop_size: cli.bsize,
            model_name: cli.model_name_out.clone(),
            mask_filter: cli.mask_filter.clone(),
            channel_axis: cli.channel_axis,
            normalize_params: normalize_params.clone(),
            load_files,
            train_probs,
            test_probs,
            ..Default::default()
        };

        match cellpose::train::train_seg_from_files(
            &model_path,
            &train_files,
            train_labels_files.as_deref(),
            test_files.as_deref(),
            test_labels_files.as_deref(),
            &train_config,
            &device,
            &save_root,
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
    let niter = if cli.niter == 0 {
        None
    } else {
        Some(cli.niter)
    };

    let params = cellpose::EvalParams {
        diameter: cli.diameter,
        flow_threshold: cli.flow_threshold,
        cellprob_threshold: cli.cellprob_threshold,
        min_size: cli.min_size,
        niter,
        augment: cli.augment,
        resample: !cli.no_resample,
        batch_size: cli.batch_size,
        bsize: cli.bsize,
        tile_overlap: cli.tile_overlap,
        normalize_params,
        channel_axis: cli.channel_axis,
        z_axis: cli.z_axis,
        anisotropy: Some(cli.anisotropy),
        flow3d_smooth: flow3d_smooth_array(&cli.flow3d_smooth),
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
        } else if cli.stitch_threshold > 0.0 {
            model.eval_stitch_stack(&img, &params_with_progress)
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
        let save_dir = cli
            .savedir
            .as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(|| path.parent().unwrap_or(Path::new(".")).to_path_buf());
        std::fs::create_dir_all(&save_dir).ok();

        let stem = path.file_stem().unwrap_or_default().to_string_lossy();

        // ── Get 2D masks for output ──────────────────────────────────
        let is_3d = output.masks.ndim() == 3;
        let masks_2d: Array2<i32> = if is_3d {
            // For 3D, we save the full stack as TIFF; for 2D outputs take max-projection
            let m3 = output
                .masks
                .clone()
                .into_dimensionality::<ndarray::Ix3>()
                .expect("3D mask should have 3 dimensions");
            max_project_labels(&m3)
        } else {
            output
                .masks
                .clone()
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
                Ok(()) => {
                    if cli.verbose {
                        eprintln!("    saved {}", out.display());
                    }
                }
                Err(e) => eprintln!("    error saving PNG: {}", e),
            }
        }

        // ── Save mask TIFF (label image) ─────────────────────────────
        if cli.save_tif {
            let out = save_dir.join(format!("{}{}.tif", stem, cli.output_name));
            if is_3d {
                let m3 = output
                    .masks
                    .clone()
                    .into_dimensionality::<ndarray::Ix3>()
                    .expect("3D mask");
                match save_mask_tif_3d(&m3, &out) {
                    Ok(()) => {
                        if cli.verbose {
                            eprintln!("    saved {}", out.display());
                        }
                    }
                    Err(e) => eprintln!("    error saving 3D TIF: {}", e),
                }
            } else {
                match save_mask_tif(&masks_2d, &out) {
                    Ok(()) => {
                        if cli.verbose {
                            eprintln!("    saved {}", out.display());
                        }
                    }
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
                let flows = output
                    .flows
                    .clone()
                    .into_dimensionality::<ndarray::Ix3>()
                    .expect("flow shape");
                match save_flows_png(&flows, &output.cellprob, &out) {
                    Ok(()) => {
                        if cli.verbose {
                            eprintln!("    saved {}", out.display());
                        }
                    }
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
                Ok(()) => {
                    if cli.verbose {
                        eprintln!("    saved {}", out.display());
                    }
                }
                Err(e) => eprintln!("    error saving outlines: {}", e),
            }
        }

        // ── Save outline coordinates as TXT ──────────────────────────
        if cli.save_txt {
            let outlines = cellpose::utils::masks_to_outlines(&masks_2d);
            let out = save_dir.join(format!("{}_cp_outlines.txt", stem));
            match save_outlines_txt(&outlines, &masks_2d, &out) {
                Ok(()) => {
                    if cli.verbose {
                        eprintln!("    saved {}", out.display());
                    }
                }
                Err(e) => eprintln!("    error saving outlines TXT: {}", e),
            }
        }
    }

    eprintln!(
        "\nDone. {} images, {} total cells.",
        image_files.len(),
        total_cells
    );
}

// ═════════════════════════════════════════════════════════════════════════════
// Output helpers
// ═════════════════════════════════════════════════════════════════════════════

fn flow3d_smooth_array(values: &[f32]) -> Option<[f32; 3]> {
    match values {
        [] => None,
        [v] => Some([*v, *v, *v]),
        [z, y, x] => Some([*z, *y, *x]),
        _ => None,
    }
}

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
    let mut encoder =
        TiffEncoder::new(BufWriter::new(file)).map_err(|e| format!("TIFF encode error: {}", e))?;

    for z in 0..nz {
        let data: Vec<u16> = masks
            .slice(ndarray::s![z, .., ..])
            .iter()
            .map(|&v| v.max(0) as u16)
            .collect();
        encoder
            .write_image::<tiff::encoder::colortype::Gray16>(w as u32, h as u32, &data)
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
            if mag > max_mag {
                max_mag = mag;
            }
        }
    }
    if max_mag < 1e-6 {
        max_mag = 1.0;
    }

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
            let coords: Vec<String> = pixels.iter().map(|(x, y)| format!("{},{}", x, y)).collect();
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
        if top > 0 {
            edge_labels.insert(top);
        }
        if bot > 0 {
            edge_labels.insert(bot);
        }
    }
    // Left and right columns
    for y in 0..h {
        let left = masks[[y, 0]];
        let right = masks[[y, w - 1]];
        if left > 0 {
            edge_labels.insert(left);
        }
        if right > 0 {
            edge_labels.insert(right);
        }
    }

    if edge_labels.is_empty() {
        return masks.clone();
    }

    masks.mapv(|v| if edge_labels.contains(&v) { 0 } else { v })
}

#[cfg(test)]
mod tests {
    use super::{parse_file_list, parse_probability_values, Cli};
    use clap::Parser;
    use std::path::{Path, PathBuf};

    #[test]
    fn python_style_cli_flags_parse_and_wire_values() {
        let cli = Cli::try_parse_from([
            "cellpose",
            "--image_path",
            "img.tif",
            "--pretrained_model",
            "model.safetensors",
            "--batch_size",
            "11",
            "--cellprob_threshold",
            "0.25",
            "--flow_threshold",
            "0.0",
            "--norm_percentile",
            "2",
            "98",
            "--do_3D",
            "--stitch_threshold",
            "0.9",
            "--flow3D_smooth",
            "2",
            "1",
            "1",
            "--anisotropy",
            "1.5",
            "--no_resample",
            "--no_interp",
            "--file_list",
            "files.csv",
            "--train_probs",
            "0.25,0.75",
            "--test_probs",
            "1.0",
            "--save_each",
            "--save_every",
            "10",
            "--SGD",
            "1",
            "--diam_mean",
            "30",
            "--train_size",
        ])
        .expect("Python-style flags should parse");

        assert_eq!(cli.image_path.as_deref(), Some("img.tif"));
        assert_eq!(cli.pretrained_model.as_deref(), Some("model.safetensors"));
        assert_eq!(cli.batch_size, 11);
        assert_eq!(cli.cellprob_threshold, 0.25);
        assert_eq!(cli.flow_threshold, 0.0);
        assert_eq!(cli.norm_percentile.as_deref(), Some(&[2.0, 98.0][..]));
        assert!(cli.do_3d);
        assert_eq!(cli.stitch_threshold, 0.9);
        assert_eq!(cli.flow3d_smooth, vec![2.0, 1.0, 1.0]);
        assert_eq!(cli.anisotropy, 1.5);
        assert!(cli.no_resample);
        assert!(cli.no_interp);
        assert_eq!(cli.file_list.as_deref(), Some("files.csv"));
        assert_eq!(cli.train_probs.as_deref(), Some("0.25,0.75"));
        assert_eq!(cli.test_probs.as_deref(), Some("1.0"));
        assert!(cli.save_each);
        assert_eq!(cli.save_every, 10);
        assert_eq!(cli.sgd, 1);
        assert!(cli.train_size);
    }

    #[test]
    fn cli_defaults_match_cellpose_inference_defaults() {
        let cli = Cli::try_parse_from(["cellpose", "--image_path", "img.tif"])
            .expect("minimal inference args should parse");

        assert_eq!(cli.batch_size, 8);
        assert_eq!(cli.bsize, 256);
        assert_eq!(cli.tile_overlap, 0.1);
        assert_eq!(cli.flow_threshold, 0.4);
        assert_eq!(cli.cellprob_threshold, 0.0);
        assert_eq!(cli.min_size, 15);
        assert_eq!(cli.niter, 0);
        assert_eq!(cli.diameter, None);
    }

    #[test]
    fn kebab_case_aliases_still_parse() {
        let cli = Cli::try_parse_from([
            "cellpose",
            "--image-path",
            "img.tif",
            "--pretrained-model",
            "model.safetensors",
            "--batch-size",
            "3",
            "--do-3d",
        ])
        .expect("existing kebab-case aliases should parse");

        assert_eq!(cli.image_path.as_deref(), Some("img.tif"));
        assert_eq!(cli.pretrained_model.as_deref(), Some("model.safetensors"));
        assert_eq!(cli.batch_size, 3);
        assert!(cli.do_3d);
    }

    #[test]
    fn probability_values_parse_inline_and_text_file() {
        assert_eq!(
            parse_probability_values("0.1, 0.9", "train_probs").unwrap(),
            vec![0.1, 0.9]
        );

        let path =
            std::env::temp_dir().join(format!("cellpose_rs_probs_{}.txt", std::process::id()));
        std::fs::write(&path, "0.2\n0.3\n0.5\n").unwrap();
        assert_eq!(
            parse_probability_values(path.to_str().unwrap(), "train_probs").unwrap(),
            vec![0.2, 0.3, 0.5]
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn text_file_list_parses_train_test_paths_and_probs() {
        let path =
            std::env::temp_dir().join(format!("cellpose_rs_file_list_{}.csv", std::process::id()));
        std::fs::write(
            &path,
            "compute_flows=true\ntrain,img0.tif,0.2\ntrain,img1.tif,0.8\ntest,img2.tif,1.0\n",
        )
        .unwrap();

        let parsed = parse_file_list(&path).unwrap();
        let base = path.parent().unwrap_or(Path::new("."));
        assert_eq!(
            parsed.train_files,
            vec![base.join("img0.tif"), base.join("img1.tif")]
        );
        assert_eq!(parsed.test_files, Some(vec![base.join("img2.tif")]));
        assert_eq!(parsed.train_probs, Some(vec![0.2, 0.8]));
        assert_eq!(parsed.test_probs, Some(vec![1.0]));
        assert!(parsed.compute_flows);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn npy_file_list_reports_unsupported_python_pickle() {
        let path = PathBuf::from("/tmp/cellpose_rs_file_list.npy");
        std::fs::write(&path, b"\x93NUMPY").unwrap();
        let err = parse_file_list(&path).unwrap_err();
        assert!(err.contains("Python pickled NumPy"));
        let _ = std::fs::remove_file(path);
    }
}
