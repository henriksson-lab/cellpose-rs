use clap::{CommandFactory, Parser, ValueEnum};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use indicatif::{ProgressBar, ProgressStyle};
use ndarray::{Array2, Array3};

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Backend {
    Auto,
    Candle,
    Burn,
}

impl From<Backend> for cellpose::InferenceBackend {
    fn from(value: Backend) -> Self {
        match value {
            Backend::Auto => Self::Auto,
            Backend::Candle => Self::Candle,
            Backend::Burn => Self::Burn,
        }
    }
}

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

    /// Inference backend to use
    #[arg(long, value_enum, default_value_t = Backend::Auto)]
    backend: Backend,

    // ── Input ────────────────────────────────────────────────────────
    /// Folder containing images to segment
    #[arg(long)]
    dir: Option<String>,

    /// Single image path (alternative to --dir)
    #[arg(long = "image_path", alias = "image-path")]
    image_path: Option<String>,

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "chan", default_value_t = 0)]
    chan: i32,

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "chan2", default_value_t = 0)]
    chan2: i32,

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

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "all_channels")]
    all_channels: bool,

    // ── Model ────────────────────────────────────────────────────────
    /// Path to model for segmentation or training, or builtin: cpsam_v2, cpdino, cpdino-vitb, or cpsam
    #[arg(
        long = "pretrained_model",
        alias = "pretrained-model",
        default_value = cellpose::models::DEFAULT_MODEL_NAME
    )]
    pretrained_model: Option<String>,

    /// Model path to copy to the Cellpose model folder.
    #[arg(long = "add_model", alias = "add-model")]
    add_model: Option<String>,

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "pretrained_model_ortho", alias = "pretrained-model-ortho")]
    pretrained_model_ortho: Option<String>,

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "restore_type", alias = "restore-type")]
    restore_type: Option<String>,

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
    #[arg(long = "chan2_restore", alias = "chan2-restore")]
    chan2_restore: bool,

    /// Deprecated transformer flag retained for Python CLI compatibility.
    #[arg(long = "transformer")]
    transformer: bool,

    /// Download the default pretrained model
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

    /// Deprecated in Cellpose v4.0.1+; accepted for Python CLI compatibility.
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
    #[arg(long = "output_name", alias = "output-name")]
    output_name: Option<String>,

    /// Suppress saving of _seg.npy output; accepted for Python CLI compatibility.
    #[arg(long = "no_npy", alias = "no-npy")]
    no_npy: bool,

    /// Output directory (defaults to input image directory)
    #[arg(long)]
    savedir: Option<String>,

    /// Save output folders adjacent to image folder instead of inside it.
    #[arg(long = "dir_above", alias = "dir-above")]
    dir_above: bool,

    /// Save outputs in Python-style subfolders.
    #[arg(long = "in_folders", alias = "in-folders")]
    in_folders: bool,

    /// Save ImageJ-compatible ROI archive.
    #[arg(long = "save_rois", alias = "save-rois")]
    save_rois: bool,

    /// Save four-panel Cellpose summary figure.
    #[arg(long = "save_mpl", alias = "save-mpl")]
    save_mpl: bool,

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
    /// Python pickled `.npy` dictionaries are decoded for the Cellpose file-list keys.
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

/// Rust snake_case equivalent of Python `cellpose.cli.get_arg_parser`.
pub fn get_arg_parser() -> clap::Command {
    Cli::command()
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
        return parse_npy_file_list(path);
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

fn parse_npy_file_list(path: &Path) -> Result<FileListInputs, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read file_list {}: {}", path.display(), e))?;
    let payload = object_npy_pickle_payload(&bytes)
        .ok_or_else(|| format!("{} is not a Python object .npy file", path.display()))?;

    let train_files = extract_pickle_path_list(payload, "train_files")
        .ok_or_else(|| format!("file_list {} has no train_files", path.display()))?;
    let test_files = extract_pickle_path_list(payload, "test_files");
    let train_probs = extract_pickle_float_list(payload, "train_probs");
    let test_probs = extract_pickle_float_list(payload, "test_probs");
    let compute_flows = extract_pickle_bool(payload, "compute_flows").unwrap_or(false);

    let out = FileListInputs {
        train_files: train_files.into_iter().map(PathBuf::from).collect(),
        test_files: test_files.map(|files| files.into_iter().map(PathBuf::from).collect()),
        train_probs,
        test_probs,
        compute_flows,
    };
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

fn object_npy_pickle_payload(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return None;
    }
    let version_major = bytes[6];
    let header_start;
    let header_len;
    if version_major == 1 {
        header_start = 10usize;
        header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    } else {
        if bytes.len() < 12 {
            return None;
        }
        header_start = 12usize;
        header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    }
    let payload_start = header_start.checked_add(header_len)?;
    let header = std::str::from_utf8(bytes.get(header_start..payload_start)?).ok()?;
    if !header.contains("'descr': '|O")
        && !header.contains("\"descr\": \"|O")
        && !header.contains("\"descr\":\"|O")
    {
        return None;
    }
    bytes.get(payload_start..)
}

fn extract_pickle_path_list(payload: &[u8], key: &str) -> Option<Vec<String>> {
    let segment = pickle_value_segment(payload, key)?;
    let strings = pickle_strings(segment);
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < strings.len() {
        if strings[i] == "pathlib"
            && i + 2 < strings.len()
            && (strings[i + 1].ends_with("Path") || strings[i + 1] == "PurePath")
        {
            let mut parts = Vec::new();
            i += 2;
            while i < strings.len() && !is_pickle_metadata_string(&strings[i]) {
                parts.push(strings[i].clone());
                i += 1;
            }
            if !parts.is_empty() {
                out.push(join_pathlib_parts(&parts));
            }
            continue;
        }
        if !is_pickle_metadata_string(&strings[i]) {
            out.push(strings[i].clone());
        }
        i += 1;
    }
    Some(out)
}

fn extract_pickle_float_list(payload: &[u8], key: &str) -> Option<Vec<f64>> {
    let segment = pickle_value_segment(payload, key)?;
    if let Some(bytes) = pickle_first_bytes_after_f8_dtype(segment) {
        if bytes.len() % 8 == 0 {
            let values = bytes
                .chunks_exact(8)
                .map(|chunk| {
                    f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                })
                .collect();
            return Some(values);
        }
    }
    let values = pickle_binfloat_values(segment);
    if values.is_empty() {
        None
    } else {
        Some(values)
    }
}

fn extract_pickle_bool(payload: &[u8], key: &str) -> Option<bool> {
    let segment = pickle_value_segment(payload, key)?;
    segment.iter().copied().find_map(|op| match op {
        0x88 => Some(true),
        0x89 => Some(false),
        _ => None,
    })
}

fn pickle_value_segment<'a>(payload: &'a [u8], key: &str) -> Option<&'a [u8]> {
    let key_pos = find_pickle_unicode(payload, key)?;
    let start = skip_pickle_unicode(payload, key_pos)?;
    let end = [
        "train_files",
        "test_files",
        "train_probs",
        "test_probs",
        "compute_flows",
    ]
    .iter()
    .filter(|&&candidate| candidate != key)
    .filter_map(|candidate| find_pickle_unicode_from(payload, candidate, start))
    .min()
    .unwrap_or(payload.len());
    payload.get(start..end)
}

fn find_pickle_unicode(payload: &[u8], value: &str) -> Option<usize> {
    find_pickle_unicode_from(payload, value, 0)
}

fn find_pickle_unicode_from(payload: &[u8], value: &str, start: usize) -> Option<usize> {
    let bytes = value.as_bytes();
    let mut i = start;
    while i < payload.len() {
        if payload[i] == 0x8c
            && i + 1 < payload.len()
            && payload[i + 1] as usize == bytes.len()
            && payload.get(i + 2..i + 2 + bytes.len()) == Some(bytes)
        {
            return Some(i);
        }
        if payload[i] == 0x58
            && i + 5 < payload.len()
            && u32::from_le_bytes([
                payload[i + 1],
                payload[i + 2],
                payload[i + 3],
                payload[i + 4],
            ]) as usize
                == bytes.len()
            && payload.get(i + 5..i + 5 + bytes.len()) == Some(bytes)
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn skip_pickle_unicode(payload: &[u8], pos: usize) -> Option<usize> {
    match *payload.get(pos)? {
        0x8c => Some(pos + 2 + *payload.get(pos + 1)? as usize),
        0x58 => {
            let len = u32::from_le_bytes([
                *payload.get(pos + 1)?,
                *payload.get(pos + 2)?,
                *payload.get(pos + 3)?,
                *payload.get(pos + 4)?,
            ]) as usize;
            Some(pos + 5 + len)
        }
        _ => None,
    }
}

fn pickle_strings(segment: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < segment.len() {
        match segment[i] {
            0x8c if i + 1 < segment.len() => {
                let len = segment[i + 1] as usize;
                if let Some(bytes) = segment.get(i + 2..i + 2 + len) {
                    if let Ok(s) = std::str::from_utf8(bytes) {
                        out.push(s.to_string());
                    }
                }
                i += 2 + len;
            }
            0x58 if i + 4 < segment.len() => {
                let len = u32::from_le_bytes([
                    segment[i + 1],
                    segment[i + 2],
                    segment[i + 3],
                    segment[i + 4],
                ]) as usize;
                if let Some(bytes) = segment.get(i + 5..i + 5 + len) {
                    if let Ok(s) = std::str::from_utf8(bytes) {
                        out.push(s.to_string());
                    }
                }
                i += 5 + len;
            }
            _ => i += 1,
        }
    }
    out
}

fn pickle_binfloat_values(segment: &[u8]) -> Vec<f64> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 8 < segment.len() {
        if segment[i] == b'G' {
            out.push(f64::from_be_bytes([
                segment[i + 1],
                segment[i + 2],
                segment[i + 3],
                segment[i + 4],
                segment[i + 5],
                segment[i + 6],
                segment[i + 7],
                segment[i + 8],
            ]));
            i += 9;
        } else {
            i += 1;
        }
    }
    out
}

fn pickle_first_bytes_after_f8_dtype(segment: &[u8]) -> Option<&[u8]> {
    let dtype_pos = find_pickle_unicode(segment, "f8")?;
    let mut i = dtype_pos;
    while i < segment.len() {
        if segment[i] == b'C' && i + 1 < segment.len() {
            let len = segment[i + 1] as usize;
            return segment.get(i + 2..i + 2 + len);
        }
        if segment[i] == b'B' && i + 4 < segment.len() {
            let len = u32::from_le_bytes([
                segment[i + 1],
                segment[i + 2],
                segment[i + 3],
                segment[i + 4],
            ]) as usize;
            return segment.get(i + 5..i + 5 + len);
        }
        i += 1;
    }
    None
}

fn is_pickle_metadata_string(value: &str) -> bool {
    matches!(
        value,
        "numpy"
            | "numpy._core.multiarray"
            | "numpy.core.multiarray"
            | "_reconstruct"
            | "ndarray"
            | "dtype"
            | "O8"
            | "f8"
            | "|"
            | "<"
            | "pathlib"
            | "PosixPath"
            | "WindowsPath"
            | "PurePath"
    )
}

fn join_pathlib_parts(parts: &[String]) -> String {
    if parts.first().map(String::as_str) == Some("/") {
        format!("/{}", parts[1..].join("/"))
    } else if parts.len() >= 2 && parts[0].ends_with(':') {
        format!("{}\\{}", parts[0], parts[1..].join("\\"))
    } else {
        parts.join(&std::path::MAIN_SEPARATOR.to_string())
    }
}

fn resolve_pretrained_model_name(pretrained_model: &str) -> &str {
    if matches!(pretrained_model, "None" | "False" | "0") {
        cellpose::models::DEFAULT_MODEL_NAME
    } else {
        pretrained_model
    }
}

fn realpath_like(path: &str) -> PathBuf {
    let path = Path::new(path);
    std::fs::canonicalize(path).unwrap_or_else(|_| {
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join(path)
        }
    })
}

fn validate_cli_mode(cli: &Cli) -> Result<(), &'static str> {
    if cli.image_path.is_some() && cli.train {
        Err("ERROR: cannot train model with single image input")
    } else if cli.train && cli.dir.is_none() {
        Err("ERROR: --dir is required for training")
    } else if cli.save_each && cli.save_every == 0 {
        Err("ERROR: --save_each requires --save_every")
    } else {
        Ok(())
    }
}

fn main() {
    let cli = Cli::parse();

    if cli.verbose {
        std::env::set_var("RUST_LOG", "info");
    }
    env_logger::init();

    eprintln!("cellpose-rs v{}", env!("CARGO_PKG_VERSION"));

    if cli.dir.is_none() && cli.image_path.is_none() {
        if let Some(model_path) = cli.add_model.as_ref() {
            match cellpose::io::add_model(Path::new(model_path)) {
                Ok(()) => return,
                Err(e) => {
                    eprintln!("Error adding model: {}", e);
                    std::process::exit(1);
                }
            }
        }
    }

    if cli.pretrained_model_ortho.is_some() {
        eprintln!(
            "Warning: --pretrained_model_ortho is deprecated in Cellpose v4.0.1+ and is ignored."
        );
    }
    if cli.chan != 0 || cli.chan2 != 0 {
        eprintln!(
            "Warning: --chan and --chan2 are deprecated in Cellpose v4.0.1+ and are ignored."
        );
    }
    if cli.all_channels {
        eprintln!("Warning: --all_channels is deprecated in Cellpose v4.0.1+ and is ignored.");
    }
    if cli.restore_type.is_some() {
        eprintln!("Warning: --restore_type is deprecated in Cellpose v4.0.1+ and is ignored.");
    }
    if cli.transformer {
        eprintln!("Warning: --transformer is deprecated in Cellpose v4.0.1+ and is ignored.");
    }
    if cli.chan2_restore {
        eprintln!("Warning: --chan2_restore is deprecated in Cellpose v4.0.1+ and is ignored.");
    }
    if cli.invert {
        eprintln!("Warning: --invert is deprecated in Cellpose v4.0.1+ and is ignored.");
    }
    if cli.no_npy {
        eprintln!("Warning: --no_npy is accepted for Python CLI compatibility; _seg.npy output will be skipped.");
    }

    // ── Model download ───────────────────────────────────────────────
    if cli.download_model {
        match cellpose::models::cache_default_model_path() {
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
        eprintln!("Error: provide --dir or --image_path (or --download_model or --add_model)");
        std::process::exit(1);
    }

    if let Err(e) = validate_cli_mode(&cli) {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }

    if !cli.train
        && !cli.save_png
        && !cli.save_tif
        && !cli.save_flows
        && !cli.save_outlines
        && !cli.save_txt
        && !cli.save_rois
        && !cli.save_mpl
    {
        eprintln!("Warning: no output format selected. Use --save_png, --save_tif, --save_flows, --save_outlines, --save_txt, --save_rois, or --save_mpl.");
    }

    // ── Resolve model path ───────────────────────────────────────────
    let pretrained_model = cli
        .pretrained_model
        .as_deref()
        .map(resolve_pretrained_model_name)
        .unwrap_or(cellpose::models::DEFAULT_MODEL_NAME);
    let model_path = {
        let p = pretrained_model;
        let candidate = PathBuf::from(p);
        if candidate.exists() {
            candidate
        } else {
            let user_models = cellpose::models::get_user_models().unwrap_or_default();
            if cellpose::models::MODEL_NAMES.contains(&p)
                || cellpose::network::ModelFamily::from_model_name(p).is_some()
            {
                cellpose::models::model_path(p, 0).unwrap_or_else(|e| {
                    eprintln!("Error downloading model: {}", e);
                    std::process::exit(1);
                })
            } else if user_models.iter().any(|name| name == p) {
                cellpose::network::default_model_dir().join(p)
            } else {
                eprintln!(
                    "Warning: pretrained model {} not found, using default model",
                    p
                );
                cellpose::models::model_path(cellpose::models::DEFAULT_MODEL_NAME, 0)
                    .unwrap_or_else(|e| {
                        eprintln!("Error downloading default model: {}", e);
                        std::process::exit(1);
                    })
            }
        }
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

    let backend = match cellpose::InferenceBackend::from(cli.backend).resolve() {
        Ok(backend) => backend,
        Err(e) => {
            eprintln!("Error selecting backend: {}", e);
            std::process::exit(1);
        }
    };
    eprintln!("Backend: {:?}", backend);

    // ── Load model ───────────────────────────────────────────────────
    eprintln!("Loading model from {} ...", model_path.display());
    let t0 = Instant::now();
    let model = match cellpose::CellposeModel::new_with_backend(
        &model_path,
        device.clone(),
        None,
        !cli.no_bfloat16,
        backend,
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
            ..Default::default()
        })
    } else if let Some(ref pct) = cli.norm_percentile {
        Some(cellpose::transforms::NormalizeParams {
            percentile: Some((pct[0], pct[1])),
            ..Default::default()
        })
    } else {
        Some(Default::default())
    };

    // ── Training mode ────────────────────────────────────────────────
    if cli.train {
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
            compute_flows,
        ) = if let Some(inputs) = file_list_inputs {
            eprintln!(
                "Using file_list with {} training files",
                inputs.train_files.len()
            );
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
                inputs.compute_flows,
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
                false,
            )
        };

        let save_root = realpath_like(cli.dir.as_deref().expect("validated training --dir"));

        let train_config = cellpose::TrainConfig {
            learning_rate: cli.learning_rate,
            weight_decay: cli.weight_decay,
            n_epochs: cli.n_epochs,
            batch_size: cli.train_batch_size,
            save_every: cli.save_every,
            save_each: cli.save_each,
            nimg_per_epoch: cli.nimg_per_epoch,
            nimg_test_per_epoch: cli.nimg_test_per_epoch,
            bsize: cli.bsize,
            min_train_masks: cli.min_train_masks,
            model_name: cli.model_name_out.clone(),
            mask_filter: cli.mask_filter.clone(),
            channel_axis: cli.channel_axis,
            normalize_params: normalize_params.clone(),
            load_files,
            compute_flows,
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

        let masks_for_save = if is_3d {
            output.masks.mapv(|v| v as f32)
        } else {
            masks_2d.mapv(|v| v as f32).into_dyn()
        };
        let flows_for_save = vec![
            output.flow_rgb.mapv(|v| v as f32),
            output.flows.clone(),
            output.cellprob.clone(),
        ];

        if !cli.no_npy {
            if let Err(e) =
                cellpose::io::masks_flows_to_seg(&img, &masks_for_save, &flows_for_save, path, None)
            {
                eprintln!("    error saving _seg.npy: {}", e);
            }
        }

        let save_masks_outputs = cli.save_png
            || cli.save_tif
            || cli.save_flows
            || cli.save_outlines
            || cli.save_txt
            || cli.save_mpl;
        if save_masks_outputs {
            let savedir_path = cli.savedir.as_ref().map(PathBuf::from);
            let suffix = output_suffix(&cli, path);
            let options = cellpose::io::SaveMasksOptions {
                png: cli.save_png,
                tif: cli.save_tif,
                suffix: &suffix,
                save_flows: cli.save_flows,
                save_outlines: cli.save_outlines,
                dir_above: cli.dir_above,
                in_folders: cli.in_folders,
                savedir: savedir_path.as_deref(),
                save_txt: cli.save_txt,
                save_mpl: cli.save_mpl,
                ..Default::default()
            };
            match cellpose::io::save_masks(
                Some(&img),
                &masks_for_save,
                &flows_for_save,
                path,
                &options,
            ) {
                Ok(()) => {
                    if cli.verbose {
                        eprintln!("    saved Cellpose outputs");
                    }
                }
                Err(e) => eprintln!("    error saving Cellpose outputs: {}", e),
            }
        }

        if cli.save_rois && !is_3d {
            match cellpose::io::save_rois(&masks_2d, path, None, "cell", true) {
                Ok(out) => {
                    if cli.verbose {
                        eprintln!("    saved {}", out.display());
                    }
                }
                Err(e) => eprintln!("    error saving ROIs: {}", e),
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

fn output_suffix(cli: &Cli, image_path: &Path) -> String {
    let Some(output_name) = cli.output_name.as_deref() else {
        return "_cp_masks".to_string();
    };

    if cli.savedir.is_none() {
        return if output_name.is_empty() {
            "_cp_masks".to_string()
        } else {
            output_name.to_string()
        };
    }

    let savedir = cli.savedir.as_ref().map(PathBuf::from).unwrap();
    let input_dir = cli
        .dir
        .as_ref()
        .map(PathBuf::from)
        .unwrap_or_else(|| image_path.parent().unwrap_or(Path::new(".")).to_path_buf());
    let same_dir = same_path_best_effort(&savedir, &input_dir);
    if same_dir {
        "_cp_masks".to_string()
    } else {
        output_name.to_string()
    }
}

fn same_path_best_effort(a: &Path, b: &Path) -> bool {
    let canon_a = a.canonicalize();
    let canon_b = b.canonicalize();
    match (canon_a, canon_b) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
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
    use super::{
        get_arg_parser, output_suffix, parse_file_list, parse_probability_values, realpath_like,
        resolve_pretrained_model_name, validate_cli_mode, Backend, Cli,
    };
    use clap::Parser;
    use std::path::{Path, PathBuf};

    #[test]
    fn get_arg_parser_exposes_python_cli_mapping() {
        let command = get_arg_parser();
        assert_eq!(command.get_name(), "cellpose");
        assert!(command
            .get_arguments()
            .any(|arg| arg.get_long() == Some("image_path")));
        assert!(command
            .get_arguments()
            .any(|arg| arg.get_long() == Some("save_mpl")));
        assert!(command
            .get_arguments()
            .any(|arg| arg.get_long() == Some("backend")));
    }

    #[test]
    fn python_style_cli_flags_parse_and_wire_values() {
        let cli = Cli::try_parse_from([
            "cellpose",
            "--image_path",
            "img.tif",
            "--chan",
            "1",
            "--chan2",
            "2",
            "--all_channels",
            "--pretrained_model",
            "model.safetensors",
            "--add_model",
            "custom_model",
            "--pretrained_model_ortho",
            "ortho_model",
            "--restore_type",
            "denoise_cyto3",
            "--chan2_restore",
            "--transformer",
            "--batch_size",
            "11",
            "--backend",
            "candle",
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
            "--min_train_masks",
            "17",
            "--save_rois",
            "--save_mpl",
            "--no_npy",
            "--dir_above",
            "--in_folders",
            "--output_name",
            "_custom",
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
        assert_eq!(cli.chan, 1);
        assert_eq!(cli.chan2, 2);
        assert!(cli.all_channels);
        assert_eq!(cli.pretrained_model.as_deref(), Some("model.safetensors"));
        assert_eq!(cli.add_model.as_deref(), Some("custom_model"));
        assert_eq!(cli.pretrained_model_ortho.as_deref(), Some("ortho_model"));
        assert_eq!(cli.restore_type.as_deref(), Some("denoise_cyto3"));
        assert!(cli.chan2_restore);
        assert!(cli.transformer);
        assert_eq!(cli.batch_size, 11);
        assert_eq!(cli.backend, Backend::Candle);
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
        assert_eq!(cli.min_train_masks, 17);
        assert!(cli.save_rois);
        assert!(cli.save_mpl);
        assert!(cli.no_npy);
        assert!(cli.dir_above);
        assert!(cli.in_folders);
        assert_eq!(cli.output_name.as_deref(), Some("_custom"));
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
        assert_eq!(
            cli.pretrained_model.as_deref(),
            Some(cellpose::models::DEFAULT_MODEL_NAME)
        );
        assert_eq!(cli.backend, Backend::Auto);
        assert_eq!(cli.flow_threshold, 0.4);
        assert_eq!(cli.cellprob_threshold, 0.0);
        assert_eq!(cli.min_size, 15);
        assert_eq!(cli.niter, 0);
        assert_eq!(cli.diameter, None);
    }

    #[test]
    fn backend_accepts_burn_for_future_feature_gating() {
        let cli = Cli::try_parse_from(["cellpose", "--image_path", "img.tif", "--backend", "burn"])
            .expect("backend values should parse before runtime support checks");

        assert_eq!(cli.backend, Backend::Burn);
    }

    #[test]
    fn train_rejects_single_image_input_like_python_cli() {
        let cli = Cli::try_parse_from(["cellpose", "--image_path", "img.tif", "--train"])
            .expect("single image training args parse before mode validation");

        assert_eq!(
            validate_cli_mode(&cli),
            Err("ERROR: cannot train model with single image input")
        );
    }

    #[test]
    fn train_requires_dir_for_python_save_path_even_with_file_list() {
        let cli = Cli::try_parse_from(["cellpose", "--train", "--file_list", "files.npy"])
            .expect("file-list training args parse before mode validation");

        assert_eq!(
            validate_cli_mode(&cli),
            Err("ERROR: --dir is required for training")
        );
    }

    #[test]
    fn save_each_requires_save_every_like_python_cli() {
        let cli = Cli::try_parse_from([
            "cellpose",
            "--dir",
            "/tmp",
            "--train",
            "--save_each",
            "--save_every",
            "0",
        ])
        .expect("training args parse before mode validation");

        assert_eq!(
            validate_cli_mode(&cli),
            Err("ERROR: --save_each requires --save_every")
        );
    }

    #[test]
    fn training_save_root_uses_realpath_like_python_cli() {
        let dir =
            std::env::temp_dir().join(format!("cellpose_rs_save_root_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert_eq!(
            realpath_like(dir.to_str().unwrap()),
            std::fs::canonicalize(&dir).unwrap()
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn output_suffix_matches_python_output_name_rules() {
        let cli = Cli::try_parse_from(["cellpose", "--image_path", "/tmp/img.tif"])
            .expect("minimal args should parse");
        assert_eq!(output_suffix(&cli, Path::new("/tmp/img.tif")), "_cp_masks");

        let cli = Cli::try_parse_from([
            "cellpose",
            "--image_path",
            "/tmp/img.tif",
            "--output_name",
            "",
        ])
        .expect("empty output_name should parse");
        assert_eq!(output_suffix(&cli, Path::new("/tmp/img.tif")), "_cp_masks");

        let cli = Cli::try_parse_from([
            "cellpose",
            "--image_path",
            "/tmp/img.tif",
            "--output_name",
            "_custom",
        ])
        .expect("custom output_name should parse");
        assert_eq!(output_suffix(&cli, Path::new("/tmp/img.tif")), "_custom");

        let cli = Cli::try_parse_from([
            "cellpose",
            "--dir",
            "/tmp",
            "--savedir",
            "/tmp",
            "--output_name",
            "_custom",
        ])
        .expect("same-directory savedir should parse");
        assert_eq!(output_suffix(&cli, Path::new("/tmp/img.tif")), "_cp_masks");

        let cli = Cli::try_parse_from([
            "cellpose",
            "--dir",
            "/tmp",
            "--savedir",
            "/tmp/cellpose_rs_other",
            "--output_name",
            "",
        ])
        .expect("different-directory savedir should parse");
        assert_eq!(output_suffix(&cli, Path::new("/tmp/img.tif")), "");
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
    fn npy_file_list_parses_python_saved_object_dict() {
        let path =
            std::env::temp_dir().join(format!("cellpose_rs_file_list_{}.npy", std::process::id()));
        std::fs::write(&path, python_file_list_npy()).unwrap();

        let parsed = parse_file_list(&path).unwrap();
        assert_eq!(
            parsed.train_files,
            vec![PathBuf::from("img0.tif"), PathBuf::from("img1.tif")]
        );
        assert_eq!(parsed.test_files, Some(vec![PathBuf::from("img2.tif")]));
        assert_eq!(parsed.train_probs, Some(vec![0.2, 0.8]));
        assert_eq!(parsed.test_probs, Some(vec![1.0]));
        assert!(parsed.compute_flows);

        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn pretrained_model_sentinels_fall_back_to_default_model() {
        assert_eq!(
            resolve_pretrained_model_name("None"),
            cellpose::models::DEFAULT_MODEL_NAME
        );
        assert_eq!(
            resolve_pretrained_model_name("False"),
            cellpose::models::DEFAULT_MODEL_NAME
        );
        assert_eq!(
            resolve_pretrained_model_name("0"),
            cellpose::models::DEFAULT_MODEL_NAME
        );
        assert_eq!(
            resolve_pretrained_model_name("custom_model"),
            "custom_model"
        );
    }

    fn python_file_list_npy() -> Vec<u8> {
        let mut pickle = vec![0x80, 0x04, b'}', b'('];
        push_pickle_string(&mut pickle, "train_files");
        pickle.push(b']');
        pickle.push(b'(');
        push_pickle_string(&mut pickle, "img0.tif");
        push_pickle_string(&mut pickle, "img1.tif");
        pickle.push(b'e');
        push_pickle_string(&mut pickle, "test_files");
        pickle.push(b']');
        push_pickle_string(&mut pickle, "img2.tif");
        pickle.push(b'a');
        push_pickle_string(&mut pickle, "train_probs");
        pickle.push(b']');
        pickle.push(b'(');
        push_pickle_f64(&mut pickle, 0.2);
        push_pickle_f64(&mut pickle, 0.8);
        pickle.push(b'e');
        push_pickle_string(&mut pickle, "test_probs");
        pickle.push(b']');
        push_pickle_f64(&mut pickle, 1.0);
        pickle.push(b'a');
        push_pickle_string(&mut pickle, "compute_flows");
        pickle.push(0x88);
        pickle.push(b'u');
        pickle.push(b'.');

        let header = "{'descr': '|O', 'fortran_order': False, 'shape': (), }";
        let mut padded_header = header.as_bytes().to_vec();
        let pad_len = (16 - ((10 + padded_header.len() + 1) % 16)) % 16;
        padded_header.extend(std::iter::repeat(b' ').take(pad_len));
        padded_header.push(b'\n');

        let mut npy = b"\x93NUMPY\x01\x00".to_vec();
        npy.extend_from_slice(&(padded_header.len() as u16).to_le_bytes());
        npy.extend_from_slice(&padded_header);
        npy.extend_from_slice(&pickle);
        npy
    }

    fn push_pickle_string(out: &mut Vec<u8>, value: &str) {
        out.push(0x8c);
        out.push(value.len() as u8);
        out.extend_from_slice(value.as_bytes());
    }

    fn push_pickle_f64(out: &mut Vec<u8>, value: f64) {
        out.push(b'G');
        out.extend_from_slice(&value.to_be_bytes());
    }
}
