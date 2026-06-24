//! Training pipeline for fine-tuning Cellpose-SAM models.
//!
//! Port of cellpose/train.py

use std::path::{Path, PathBuf};

use candle_core::{DType, Tensor};
use candle_nn::Optimizer;
use ndarray::{s, Array2, Array3, ArrayD};
use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;

use crate::core;
use crate::dynamics;
use crate::error::{CellposeError, Result};
use crate::io;
use crate::network::{self, TransformerConfig};
use crate::transforms::{self, NormalizeParams};
use crate::utils;

/// Training configuration.
#[derive(Clone, Debug)]
pub struct TrainConfig {
    /// Initial learning rate (default 1e-5).
    pub learning_rate: f64,
    /// Weight decay for AdamW (default 0.1).
    pub weight_decay: f64,
    /// Number of training epochs (default 100).
    pub n_epochs: usize,
    /// Batch size (default 1).
    pub batch_size: usize,
    /// Tile size for training crops (default 256).
    pub crop_size: usize,
    /// Random scaling range (default 0.5, gives scale in [0.75, 1.25]).
    pub scale_range: f64,
    /// Minimum masks per image to include in training (default 5).
    pub min_train_masks: usize,
    /// Save checkpoint every N epochs (default 100).
    pub save_every: usize,
    /// Save separate epoch checkpoint files instead of overwriting the final filename.
    pub save_each: bool,
    /// Number of train images sampled per epoch (None = all train images once).
    pub nimg_per_epoch: Option<usize>,
    /// Number of test images sampled per validation epoch (None = all test images once).
    pub nimg_test_per_epoch: Option<usize>,
    /// Optional sampling probabilities for training images.
    pub train_probs: Option<Vec<f64>>,
    /// Optional sampling probabilities for test images.
    pub test_probs: Option<Vec<f64>>,
    /// Optional class weights for models with class logits before the last 3 seg channels.
    pub class_weights: Option<Vec<f32>>,
    /// Training-time image normalization, matching Python's normalize knob.
    pub normalize_params: Option<NormalizeParams>,
    /// Channel axis for training inputs before conversion to channel-last.
    pub channel_axis: Option<usize>,
    /// Kept for Python API parity. Rust callers pass loaded arrays to `train_seg`.
    pub load_files: bool,
    /// Layer dropout fraction during training (default 0.4).
    pub rdrop: f64,
    /// Rescale objects to the model's mean diameter during training (default false).
    pub rescale: bool,
    /// Suffix for mask files when loading from disk (default "_masks").
    pub mask_filter: String,
    /// Output model name (None = auto-generated).
    pub model_name: Option<String>,
}

/// Return value from `train_seg`, matching Python's `(filename, train_losses, test_losses)`.
#[derive(Clone, Debug)]
pub struct TrainSegResult {
    pub model_path: PathBuf,
    pub train_losses: Vec<f64>,
    pub test_losses: Vec<f64>,
}

/// File-list training inputs matching Python `train_files` / `train_labels_files`.
#[derive(Clone, Debug)]
pub struct TrainFileSet {
    pub train_files: Vec<PathBuf>,
    pub train_labels_files: Option<Vec<PathBuf>>,
    pub test_files: Option<Vec<PathBuf>>,
    pub test_labels_files: Option<Vec<PathBuf>>,
}

impl TrainSegResult {
    /// Convenience for existing path-oriented callers.
    pub fn display(&self) -> std::path::Display<'_> {
        self.model_path.display()
    }

    /// Return the Python-compatible `(filename, train_losses, test_losses)` shape.
    pub fn as_python_tuple(&self) -> (&Path, &[f64], &[f64]) {
        (&self.model_path, &self.train_losses, &self.test_losses)
    }

    /// Consume the result as Python-compatible owned values:
    /// `(filename, train_losses, test_losses)`.
    pub fn into_tuple(self) -> (PathBuf, Vec<f64>, Vec<f64>) {
        (self.model_path, self.train_losses, self.test_losses)
    }
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-5,
            weight_decay: 0.1,
            n_epochs: 100,
            batch_size: 1,
            crop_size: 256,
            scale_range: 0.5,
            min_train_masks: 5,
            save_every: 100,
            save_each: false,
            nimg_per_epoch: None,
            nimg_test_per_epoch: None,
            train_probs: None,
            test_probs: None,
            class_weights: None,
            normalize_params: Some(NormalizeParams::default()),
            channel_axis: None,
            load_files: true,
            rdrop: 0.4,
            rescale: false,
            mask_filter: "_masks".to_string(),
            model_name: None,
        }
    }
}

/// Compute the segmentation loss.
///
/// pred:   [B, C, H, W], last 3 channels = [flowY, flowX, cellprob_logits]
/// target: [B, C, H, W], last 3 channels = [cellprob, flowY, flowX]
///         optional earlier channels carry class targets.
fn loss_fn_seg(pred: &Tensor, target: &Tensor) -> candle_core::Result<Tensor> {
    let pred_channels = pred.dim(1)?;
    let target_channels = target.dim(1)?;
    if pred_channels < 3 || target_channels < 3 {
        candle_core::bail!("segmentation loss expects at least 3 channels")
    }

    // Flow loss: 0.5 * MSE(pred[0:2], target[1:3] * 5.0)
    let pred_flows = pred.narrow(1, pred_channels - 3, 2)?;
    let target_flows = (target.narrow(1, target_channels - 2, 2)? * 5.0)?;
    let loss_flow = (candle_nn::loss::mse(&pred_flows, &target_flows)? * 0.5)?;

    // Cellprob loss: BCE(pred[-1], target[-3] > 0.5)
    let pred_cp = pred.narrow(1, pred_channels - 1, 1)?.squeeze(1)?;
    let target_cp = target
        .narrow(1, target_channels - 3, 1)?
        .squeeze(1)?
        .gt(0.5)?
        .to_dtype(pred_cp.dtype())?;
    let loss_cp = candle_nn::loss::binary_cross_entropy_with_logit(&pred_cp, &target_cp)?;

    loss_flow + loss_cp
}

/// Cross entropy over class logits before the final 3 segmentation channels.
fn loss_fn_class(
    pred: &Tensor,
    target: &Tensor,
    class_weights: Option<&[f32]>,
) -> candle_core::Result<Tensor> {
    let (batch, pred_channels, height, width) = pred.dims4()?;
    if pred_channels <= 3 {
        candle_core::bail!("class loss requires class logits before the final 3 channels")
    }
    let nclasses = pred_channels - 3;
    let logits = pred
        .narrow(1, 0, nclasses)?
        .permute((0, 2, 3, 1))?
        .contiguous()?
        .reshape((batch * height * width, nclasses))?;
    let target = target
        .narrow(1, 0, 1)?
        .squeeze(1)?
        .flatten_all()?
        .to_dtype(DType::U32)?;

    if let Some(weights) = class_weights {
        if weights.len() != nclasses {
            candle_core::bail!(
                "class_weights has {} entries but model produced {} class logits",
                weights.len(),
                nclasses
            );
        }
        let logp = candle_nn::ops::log_softmax(&logits, 1)?;
        let picked = logp.gather(&target.unsqueeze(1)?, 1)?.squeeze(1)?;
        let weights = Tensor::from_vec(weights.to_vec(), (nclasses,), pred.device())?;
        let picked_weights = weights.gather(&target, 0)?;
        let denom = picked_weights.sum_all()?;
        (picked * picked_weights)?
            .sum_all()?
            .neg()?
            .broadcast_div(&denom)
    } else {
        candle_nn::loss::cross_entropy(&logits, &target)
    }
}

/// Convert a 2D mask image to the three-channel target consumed by training.
///
/// `dynamics::labels_to_flows` mirrors Python and returns
/// `[masks, cellprob, flowY, flowX]`; the training loss and augmentation here
/// operate on `[cellprob, flowY, flowX]`.
fn masks_to_train_target(masks: &Array2<i32>) -> Result<Array3<f32>> {
    let (h, w) = masks.dim();
    let mut label = Array3::<i32>::zeros((1, h, w));
    label.slice_mut(s![0, .., ..]).assign(masks);

    let flows = dynamics::labels_to_flows(&[label], false, None)?;
    let flow = flows
        .into_iter()
        .next()
        .ok_or_else(|| CellposeError::Compute("labels_to_flows returned no flows".into()))?;

    if flow.dim().0 < 4 {
        return Err(CellposeError::Shape(format!(
            "labels_to_flows returned {} channels, expected at least 4",
            flow.dim().0
        )));
    }

    Ok(flow.slice(s![1..4, .., ..]).to_owned())
}

/// Build the learning rate schedule.
///
/// Linear warmup from 0 to lr over 10 points, then constant with tail halving.
fn lr_schedule(epoch: usize, n_epochs: usize, base_lr: f64) -> f64 {
    if epoch >= n_epochs {
        return 0.0;
    }

    let lr = if epoch < 10 {
        base_lr * (epoch as f64) / 9.0
    } else {
        base_lr
    };

    // Matches train.py: replace the final 100 epochs (for long runs) or final
    // 50 epochs with ten successive half-rate plateaus.
    if n_epochs > 300 && epoch >= n_epochs - 100 {
        let group = (epoch - (n_epochs - 100)) / 10;
        lr * 0.5f64.powi(group as i32 + 1)
    } else if n_epochs > 99 && epoch >= n_epochs - 50 {
        let group = (epoch - (n_epochs - 50)) / 5;
        lr * 0.5f64.powi(group as i32 + 1)
    } else {
        lr
    }
}

fn normalize_probs(probs: Option<&[f64]>, n: usize, name: &str) -> Result<Vec<f64>> {
    let Some(probs) = probs else {
        return Ok(vec![1.0 / n as f64; n]);
    };
    if probs.len() != n {
        return Err(CellposeError::Shape(format!(
            "{} length {} does not match image count {}",
            name,
            probs.len(),
            n
        )));
    }
    let sum: f64 = probs.iter().sum();
    if !sum.is_finite() || sum <= 0.0 || probs.iter().any(|p| !p.is_finite() || *p < 0.0) {
        return Err(CellposeError::Shape(format!(
            "{} must be finite, non-negative, and have positive sum",
            name
        )));
    }
    Ok(probs.iter().map(|p| p / sum).collect())
}

fn sample_index(probs: &[f64], rng: &mut impl Rng) -> usize {
    let r = rng.random::<f64>();
    let mut acc = 0.0;
    for (i, p) in probs.iter().enumerate() {
        acc += *p;
        if r <= acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

fn epoch_indices(n: usize, n_per_epoch: usize, probs: &[f64], rng: &mut impl Rng) -> Vec<usize> {
    if n == n_per_epoch {
        let mut indices: Vec<usize> = (0..n).collect();
        shuffle_indices(&mut indices, rng);
        indices
    } else {
        (0..n_per_epoch).map(|_| sample_index(probs, rng)).collect()
    }
}

fn filter_probs(
    probs: &Option<Vec<f64>>,
    kept_indices: Option<&[usize]>,
    name: &str,
) -> Result<Option<Vec<f64>>> {
    let Some(kept_indices) = kept_indices else {
        return Ok(probs.clone());
    };
    let Some(probs) = probs else {
        return Ok(None);
    };
    if kept_indices.iter().any(|&idx| idx >= probs.len()) {
        return Err(CellposeError::Shape(format!(
            "{} length {} does not cover original file-list indices",
            name,
            probs.len()
        )));
    }
    Ok(Some(kept_indices.iter().map(|&idx| probs[idx]).collect()))
}

fn image_to_train_channels(img: &ArrayD<f32>, config: &TrainConfig) -> Result<Array3<f32>> {
    let mut conv = transforms::convert_image(img, config.channel_axis, None, false)?;
    if let Some(params) = &config.normalize_params {
        if params.normalize
            || params.lowhigh.is_some()
            || params.percentile.is_some()
            || params.invert
            || params.sharpen_radius > 0.0
            || params.smooth_radius > 0.0
            || params.tile_norm_blocksize > 0
        {
            conv = transforms::normalize_img(&conv, params)?;
        }
    }

    let shape = conv.shape();
    let (h, w, c) = (shape[0], shape[1], shape.get(2).copied().unwrap_or(1));
    let mut out = ndarray::Array3::<f32>::zeros((3, h, w));
    for ch in 0..c.min(3) {
        for y in 0..h {
            for x in 0..w {
                out[[ch, y, x]] = conv[ndarray::IxDyn(&[y, x, ch])];
            }
        }
    }
    Ok(out)
}

fn label_file_for_image(image_file: &Path) -> PathBuf {
    image_file.with_extension("").with_file_name(format!(
        "{}_flows.tif",
        image_file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
    ))
}

fn load_label_stack(label_file: &Path) -> Result<Array3<i32>> {
    let label = io::imread(label_file)?;
    let shape = label.shape();
    match shape.len() {
        2 => {
            let (h, w) = (shape[0], shape[1]);
            let mut out = Array3::<i32>::zeros((1, h, w));
            for y in 0..h {
                for x in 0..w {
                    out[[0, y, x]] = label[ndarray::IxDyn(&[y, x])] as i32;
                }
            }
            Ok(out)
        }
        3 => {
            let (c, h, w) = (shape[0], shape[1], shape[2]);
            let mut out = Array3::<i32>::zeros((c, h, w));
            for ch in 0..c {
                for y in 0..h {
                    for x in 0..w {
                        out[[ch, y, x]] = label[ndarray::IxDyn(&[ch, y, x])] as i32;
                    }
                }
            }
            Ok(out)
        }
        _ => Err(CellposeError::Shape(format!(
            "label file {} has unsupported shape {:?}",
            label_file.display(),
            shape
        ))),
    }
}

fn label_stack_to_mask_and_target(label: Array3<i32>) -> Result<(Array2<i32>, Array3<f32>)> {
    let flow = dynamics::labels_to_flows(&[label], false, None)?
        .into_iter()
        .next()
        .ok_or_else(|| CellposeError::Compute("labels_to_flows returned no flows".into()))?;

    let channels = flow.dim().0;
    if channels < 4 {
        return Err(CellposeError::Shape(format!(
            "training labels have {} channels after flow conversion, expected at least 4",
            channels
        )));
    }

    // Python's _get_batch strips channel 0 before augmentation. For plain
    // flows this leaves [cellprob, dY, dX]; for class-aware labels it also
    // preserves any class channels before the final three segmentation channels.
    let mask = flow.slice(s![0, .., ..]).mapv(|v| v as i32);
    let target = flow.slice(s![1.., .., ..]).to_owned();
    Ok((mask, target))
}

fn load_training_pair(
    image_file: &Path,
    label_file: &Path,
    config: &TrainConfig,
) -> Result<(Array3<f32>, Array2<i32>, Array3<f32>)> {
    let image = io::imread(image_file)?;
    let img = image_to_train_channels(&image, config)?;
    let (mask, target) = label_stack_to_mask_and_target(load_label_stack(label_file)?)?;
    Ok((img, mask, target))
}

enum TrainSource<'a> {
    Loaded {
        images: &'a [ArrayD<f32>],
        labels: &'a [Array2<i32>],
        flows: &'a [Array3<f32>],
        diams: &'a [f64],
    },
    OwnedLoaded {
        images: Vec<ArrayD<f32>>,
        labels: Vec<Array2<i32>>,
        flows: Vec<Array3<f32>>,
        diams: Vec<f64>,
    },
    Files {
        image_files: Vec<PathBuf>,
        label_files: Vec<PathBuf>,
        diams: Vec<f64>,
        source_indices: Vec<usize>,
    },
}

impl TrainSource<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Loaded { images, .. } => images.len(),
            Self::OwnedLoaded { images, .. } => images.len(),
            Self::Files { image_files, .. } => image_files.len(),
        }
    }

    fn diam(&self, idx: usize) -> f64 {
        match self {
            Self::Loaded { diams, .. } => diams[idx],
            Self::OwnedLoaded { diams, .. } => diams[idx],
            Self::Files { diams, .. } => diams[idx],
        }
    }

    fn source_indices(&self) -> Option<&[usize]> {
        match self {
            Self::Files { source_indices, .. } => Some(source_indices),
            _ => None,
        }
    }
}

fn validate_source(source: &TrainSource<'_>, name: &str) -> Result<()> {
    match source {
        TrainSource::Loaded {
            images,
            labels,
            flows,
            diams,
        } => {
            let n = images.len();
            if n == 0 || labels.len() != n || flows.len() != n || diams.len() != n {
                return Err(CellposeError::Shape(format!(
                    "{} images, labels, flows, and diameters must be non-empty and the same length",
                    name
                )));
            }
        }
        TrainSource::OwnedLoaded {
            images,
            labels,
            flows,
            diams,
        } => {
            let n = images.len();
            if n == 0 || labels.len() != n || flows.len() != n || diams.len() != n {
                return Err(CellposeError::Shape(format!(
                    "{} images, labels, flows, and diameters must be non-empty and the same length",
                    name
                )));
            }
        }
        TrainSource::Files {
            image_files,
            label_files,
            diams,
            source_indices,
        } => {
            let n = image_files.len();
            if n == 0 || label_files.len() != n || diams.len() != n || source_indices.len() != n {
                return Err(CellposeError::Shape(format!(
                    "{} files, label files, diameters, and source indices must be non-empty and the same length",
                    name
                )));
            }
        }
    }
    Ok(())
}

fn source_item(
    source: &TrainSource<'_>,
    idx: usize,
    config: &TrainConfig,
    cached_images: Option<&[Array3<f32>]>,
) -> Result<(Array3<f32>, Array3<f32>)> {
    match source {
        TrainSource::Loaded { flows, .. } => {
            let img = cached_images
                .ok_or_else(|| CellposeError::Compute("missing cached training images".into()))?
                [idx]
                .clone();
            Ok((img, flows[idx].clone()))
        }
        TrainSource::OwnedLoaded { flows, .. } => {
            let img = cached_images
                .ok_or_else(|| CellposeError::Compute("missing cached training images".into()))?
                [idx]
                .clone();
            Ok((img, flows[idx].clone()))
        }
        TrainSource::Files {
            image_files,
            label_files,
            ..
        } => {
            let (img, _mask, target) =
                load_training_pair(&image_files[idx], &label_files[idx], config)?;
            Ok((img, target))
        }
    }
}

fn prepare_file_source(
    image_files: &[PathBuf],
    label_files: Option<&[PathBuf]>,
    min_train_masks: usize,
) -> Result<TrainSource<'static>> {
    let label_files = match label_files {
        Some(files) => files.to_vec(),
        None => {
            let mut files: Vec<PathBuf> = image_files
                .iter()
                .map(|f| label_file_for_image(f))
                .collect();
            files.retain(|f| f.exists());
            files
        }
    };

    if label_files.len() != image_files.len() {
        return Err(CellposeError::Shape(
            "train data and labels not same length".into(),
        ));
    }

    let mut kept_images = Vec::new();
    let mut kept_labels = Vec::new();
    let mut kept_source_indices = Vec::new();
    let mut diams = Vec::new();
    for (source_idx, (image_file, label_file)) in
        image_files.iter().zip(label_files.iter()).enumerate()
    {
        let (mask, _target) = label_stack_to_mask_and_target(load_label_stack(label_file)?)?;
        let nmasks = *mask.iter().max().unwrap_or(&0) as usize;
        if nmasks < min_train_masks {
            log::warn!(
                "Skipping {} ({} masks < {})",
                image_file.display(),
                nmasks,
                min_train_masks
            );
            continue;
        }
        kept_images.push(image_file.clone());
        kept_labels.push(label_file.clone());
        diams.push(utils::diameters(&mask).max(5.0));
        kept_source_indices.push(source_idx);
    }

    Ok(TrainSource::Files {
        image_files: kept_images,
        label_files: kept_labels,
        diams,
        source_indices: kept_source_indices,
    })
}

/// Discover and load training data from a directory.
///
/// Looks for image files and their corresponding mask files (e.g., `img00_masks.tif`).
/// Pre-computes flow fields for all masks.
///
/// Returns: (images, labels, flows, diameters)
pub fn load_train_data(
    dir: &Path,
    mask_filter: &str,
    min_train_masks: usize,
) -> Result<(
    Vec<ArrayD<f32>>,
    Vec<Array2<i32>>,
    Vec<Array3<f32>>,
    Vec<f64>,
)> {
    let image_files = io::get_image_files(dir, mask_filter, None, false)?;

    let mut images = Vec::new();
    let mut labels = Vec::new();
    let mut flows = Vec::new();
    let mut diams = Vec::new();

    for img_path in &image_files {
        let stem = img_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let parent = img_path.parent().unwrap_or(Path::new("."));

        // Look for mask file
        let mask_path = find_mask_file(parent, stem, mask_filter);
        let mask_path = match mask_path {
            Some(p) => p,
            None => continue,
        };

        // Load image and mask
        let img = io::imread(img_path)?;
        let mask_raw = io::imread(&mask_path)?;

        // Convert mask to Array2<i32>
        let mask_shape = mask_raw.shape();
        let (mh, mw) = if mask_shape.len() == 2 {
            (mask_shape[0], mask_shape[1])
        } else if mask_shape.len() == 3 {
            (mask_shape[0], mask_shape[1])
        } else {
            continue;
        };
        let mut mask = Array2::<i32>::zeros((mh, mw));
        for y in 0..mh {
            for x in 0..mw {
                mask[[y, x]] = if mask_shape.len() == 2 {
                    mask_raw[ndarray::IxDyn(&[y, x])] as i32
                } else {
                    mask_raw[ndarray::IxDyn(&[y, x, 0])] as i32
                };
            }
        }

        // Count masks, filter by minimum
        let n_masks = *mask.iter().max().unwrap_or(&0) as usize;
        if n_masks < min_train_masks {
            log::info!(
                "Skipping {} ({} masks < {})",
                img_path.display(),
                n_masks,
                min_train_masks
            );
            continue;
        }

        // Compute flows using the faithful dynamics helper, then adapt from
        // Python's [mask, cellprob, dY, dX] stack to the training target.
        let flow = masks_to_train_target(&mask)?;
        let diam = utils::diameters(&mask).max(5.0);

        log::info!(
            "Loaded {} ({} masks, diam={:.1})",
            img_path.display(),
            n_masks,
            diam
        );
        images.push(img);
        labels.push(mask);
        flows.push(flow);
        diams.push(diam);
    }

    if images.is_empty() {
        return Err(CellposeError::Image(
            "No valid training images found (with masks and minimum mask count)".into(),
        ));
    }

    Ok((images, labels, flows, diams))
}

/// Find the mask file corresponding to an image.
fn find_mask_file(dir: &Path, stem: &str, mask_filter: &str) -> Option<PathBuf> {
    let candidates = [
        dir.join(format!("{}{}.tif", stem, mask_filter)),
        dir.join(format!("{}{}.tiff", stem, mask_filter)),
        dir.join(format!("{}{}.png", stem, mask_filter)),
    ];
    candidates.into_iter().find(|p| p.exists())
}

/// Run the training loop.
///
/// Fine-tunes a pretrained model on the provided training data.
/// Returns the path to the saved fine-tuned model.
pub fn train_seg(
    model_path: &Path,
    train_images: &[ArrayD<f32>],
    train_labels: &[Array2<i32>],
    train_flows: &[Array3<f32>],
    train_diams: &[f64],
    test_images: Option<&[ArrayD<f32>]>,
    test_labels: Option<&[Array2<i32>]>,
    test_flows: Option<&[Array3<f32>]>,
    config: &TrainConfig,
    device: &core::Device,
    save_dir: &Path,
) -> Result<TrainSegResult> {
    let train_source = TrainSource::Loaded {
        images: train_images,
        labels: train_labels,
        flows: train_flows,
        diams: train_diams,
    };
    let test_source =
        if let (Some(images), Some(labels), Some(flows)) = (test_images, test_labels, test_flows) {
            let diams: Vec<f64> = labels
                .iter()
                .map(|label| utils::diameters(label).max(5.0))
                .collect();
            Some(TrainSource::OwnedLoaded {
                images: images.to_vec(),
                labels: labels.to_vec(),
                flows: flows.to_vec(),
                diams,
            })
        } else {
            None
        };
    train_seg_inner(
        model_path,
        train_source,
        test_source,
        config,
        device,
        save_dir,
    )
}

/// Run training from Python-style image and label file lists.
pub fn train_seg_from_files(
    model_path: &Path,
    train_files: &[PathBuf],
    train_labels_files: Option<&[PathBuf]>,
    test_files: Option<&[PathBuf]>,
    test_labels_files: Option<&[PathBuf]>,
    config: &TrainConfig,
    device: &core::Device,
    save_dir: &Path,
) -> Result<TrainSegResult> {
    let mut config = config.clone();
    let train_source = if config.load_files {
        let file_source =
            prepare_file_source(train_files, train_labels_files, config.min_train_masks)?;
        config.train_probs = filter_probs(
            &config.train_probs,
            file_source.source_indices(),
            "train_probs",
        )?;
        let TrainSource::Files {
            image_files,
            label_files,
            ..
        } = file_source
        else {
            unreachable!()
        };
        let mut images = Vec::with_capacity(image_files.len());
        let mut labels = Vec::with_capacity(image_files.len());
        let mut flows = Vec::with_capacity(image_files.len());
        let mut diams = Vec::with_capacity(image_files.len());
        for (image_file, label_file) in image_files.iter().zip(label_files.iter()) {
            let image = io::imread(image_file)?;
            let (mask, target) = label_stack_to_mask_and_target(load_label_stack(label_file)?)?;
            diams.push(utils::diameters(&mask).max(5.0));
            images.push(image);
            labels.push(mask);
            flows.push(target);
        }
        TrainSource::OwnedLoaded {
            images,
            labels,
            flows,
            diams,
        }
    } else {
        let file_source =
            prepare_file_source(train_files, train_labels_files, config.min_train_masks)?;
        config.train_probs = filter_probs(
            &config.train_probs,
            file_source.source_indices(),
            "train_probs",
        )?;
        file_source
    };

    let test_source = if let Some(test_files) = test_files {
        if config.load_files {
            let file_source = prepare_file_source(test_files, test_labels_files, 0)?;
            config.test_probs = filter_probs(
                &config.test_probs,
                file_source.source_indices(),
                "test_probs",
            )?;
            let TrainSource::Files {
                image_files,
                label_files,
                ..
            } = file_source
            else {
                unreachable!()
            };
            let mut images = Vec::with_capacity(image_files.len());
            let mut labels = Vec::with_capacity(image_files.len());
            let mut flows = Vec::with_capacity(image_files.len());
            let mut diams = Vec::with_capacity(image_files.len());
            for (image_file, label_file) in image_files.iter().zip(label_files.iter()) {
                let image = io::imread(image_file)?;
                let (mask, target) = label_stack_to_mask_and_target(load_label_stack(label_file)?)?;
                diams.push(utils::diameters(&mask).max(5.0));
                images.push(image);
                labels.push(mask);
                flows.push(target);
            }
            Some(TrainSource::OwnedLoaded {
                images,
                labels,
                flows,
                diams,
            })
        } else {
            let file_source = prepare_file_source(test_files, test_labels_files, 0)?;
            config.test_probs = filter_probs(
                &config.test_probs,
                file_source.source_indices(),
                "test_probs",
            )?;
            Some(file_source)
        }
    } else {
        None
    };

    train_seg_inner(
        model_path,
        train_source,
        test_source,
        &config,
        device,
        save_dir,
    )
}

fn train_seg_inner(
    model_path: &Path,
    train_source: TrainSource<'_>,
    test_source: Option<TrainSource<'_>>,
    config: &TrainConfig,
    device: &core::Device,
    save_dir: &Path,
) -> Result<TrainSegResult> {
    let candle_device = device.to_candle();
    let net_config = TransformerConfig::default();
    let n_train = train_source.len();

    eprintln!("Training on {} images, {} epochs", n_train, config.n_epochs);

    // Load model with trainable parameters
    let (net, var_map) = network::load_model_for_training(model_path, &net_config, &candle_device)
        .map_err(|e| CellposeError::Model(format!("Failed to load model for training: {}", e)))?;

    let diam_mean = net.diam_mean;

    // Set up optimizer
    let vars = var_map.all_vars();
    eprintln!("Trainable parameters: {}", vars.len());

    let adamw_params = candle_nn::ParamsAdamW {
        lr: config.learning_rate,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: config.weight_decay,
    };
    let mut optimizer = candle_nn::AdamW::new(vars, adamw_params)
        .map_err(|e| CellposeError::Model(e.to_string()))?;

    validate_source(&train_source, "train")?;
    if let Some(test_source) = &test_source {
        validate_source(test_source, "test")?;
    }
    if config.batch_size == 0 {
        return Err(CellposeError::Shape(
            "batch_size must be greater than zero".into(),
        ));
    }

    let nimg_per_epoch = config.nimg_per_epoch.unwrap_or(n_train);
    if nimg_per_epoch == 0 {
        return Err(CellposeError::Shape(
            "nimg_per_epoch must be greater than zero".into(),
        ));
    }
    let train_probs = normalize_probs(config.train_probs.as_deref(), n_train, "train_probs")?;

    // Preprocess in-memory images to channel-first [3, H, W]. File-backed
    // sources are loaded lazily to match Python's load_files=False path.
    let train_imgs_3ch = match &train_source {
        TrainSource::Loaded { images, .. } => Some(
            images
                .iter()
                .map(|img| image_to_train_channels(img, config))
                .collect::<Result<Vec<_>>>()?,
        ),
        TrainSource::OwnedLoaded { images, .. } => Some(
            images
                .iter()
                .map(|img| image_to_train_channels(img, config))
                .collect::<Result<Vec<_>>>()?,
        ),
        TrainSource::Files { .. } => None,
    };
    let test_imgs_3ch = match &test_source {
        Some(TrainSource::Loaded { images, .. }) => Some(
            images
                .iter()
                .map(|img| image_to_train_channels(img, config))
                .collect::<Result<Vec<_>>>()?,
        ),
        Some(TrainSource::OwnedLoaded { images, .. }) => Some(
            images
                .iter()
                .map(|img| image_to_train_channels(img, config))
                .collect::<Result<Vec<_>>>()?,
        ),
        Some(TrainSource::Files { .. }) | None => None,
    };

    let model_name = config.model_name.clone().unwrap_or_else(|| {
        let t0 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        format!("cellpose_{}", t0)
    });
    let model_dir = save_dir.join("models");
    let final_path = model_dir.join(&model_name);
    std::fs::create_dir_all(&model_dir)?;

    // Training loop
    let mut best_test_loss = f64::MAX;
    let mut train_losses = vec![0.0; config.n_epochs];
    let mut test_losses = vec![0.0; config.n_epochs];
    for epoch in 0..config.n_epochs {
        // Update learning rate
        let lr = lr_schedule(epoch, config.n_epochs, config.learning_rate);
        optimizer.set_learning_rate(lr);

        let mut epoch_loss = 0.0;

        let mut rng = StdRng::seed_from_u64(epoch as u64);
        let train_epoch_indices = epoch_indices(n_train, nimg_per_epoch, &train_probs, &mut rng);

        for inds in train_epoch_indices.chunks(config.batch_size) {
            let mut img_vec = Vec::new();
            let mut lbl_vec = Vec::new();
            let mut img_shape = None;
            let mut lbl_shape = None;

            for &idx in inds {
                // Python uses diam / diam_mean when rescale is enabled.
                let train_diam = train_source.diam(idx);
                let rescale = if config.rescale && train_diam > 0.0 && diam_mean > 0.0 {
                    train_diam / diam_mean as f64
                } else {
                    1.0
                };

                let (img, target) =
                    source_item(&train_source, idx, config, train_imgs_3ch.as_deref())?;
                let (aug_img, aug_lbl) = transforms::random_rotate_and_resize(
                    &img,
                    &target,
                    config.crop_size,
                    config.scale_range,
                    rescale as f32,
                );

                let (nc, ch, cw) = aug_img.dim();
                let (lc, lh, lw) = aug_lbl.dim();
                img_shape = Some((nc, ch, cw));
                lbl_shape = Some((lc, lh, lw));
                img_vec.extend(aug_img.iter().cloned());
                lbl_vec.extend(aug_lbl.iter().cloned());
            }

            let batch = inds.len();
            let (nc, ch, cw) = img_shape.expect("non-empty batch");
            let (lc, lh, lw) = lbl_shape.expect("non-empty batch");
            let img_tensor = Tensor::from_vec(img_vec, (batch, nc, ch, cw), &candle_device)
                .map_err(|e| CellposeError::Model(e.to_string()))?;
            let lbl_tensor = Tensor::from_vec(lbl_vec, (batch, lc, lh, lw), &candle_device)
                .map_err(|e| CellposeError::Model(e.to_string()))?;

            // Normalize image
            let img_tensor = {
                let img_dyn = img_tensor.clone();
                // Per-channel normalize to [0,1] range
                img_dyn
            };

            // Forward pass
            let (pred, _style) = net
                .forward(&img_tensor)
                .map_err(|e| CellposeError::Inference(e.to_string()))?;

            // Compute loss
            let mut loss = loss_fn_seg(&pred, &lbl_tensor)
                .map_err(|e| CellposeError::Inference(e.to_string()))?;
            if pred
                .dim(1)
                .map_err(|e| CellposeError::Inference(e.to_string()))?
                > 3
            {
                let loss_class = loss_fn_class(&pred, &lbl_tensor, config.class_weights.as_deref())
                    .map_err(|e| CellposeError::Inference(e.to_string()))?;
                loss = (loss + loss_class).map_err(|e| CellposeError::Inference(e.to_string()))?;
            }

            // Backward pass and optimizer step
            optimizer
                .backward_step(&loss)
                .map_err(|e| CellposeError::Model(e.to_string()))?;

            let loss_val: f32 = loss
                .to_scalar()
                .map_err(|e| CellposeError::Model(e.to_string()))?;
            epoch_loss += loss_val as f64 * batch as f64;
        }

        let avg_loss = epoch_loss / nimg_per_epoch as f64;
        train_losses[epoch] = avg_loss;

        // Evaluate on test set periodically
        if epoch == 5 || epoch % 10 == 0 || epoch == config.n_epochs - 1 {
            let test_info = if let Some(test_source) = &test_source {
                let n_test = test_source.len();
                if n_test == 0 {
                    String::new()
                } else {
                    let nimg_test_per_epoch = config.nimg_test_per_epoch.unwrap_or(n_test);
                    if nimg_test_per_epoch == 0 {
                        return Err(CellposeError::Shape(
                            "nimg_test_per_epoch must be greater than zero".into(),
                        ));
                    }
                    let test_probs =
                        normalize_probs(config.test_probs.as_deref(), n_test, "test_probs")?;
                    let mut rng = StdRng::seed_from_u64(42);
                    let test_indices =
                        epoch_indices(n_test, nimg_test_per_epoch, &test_probs, &mut rng);
                    let mut test_loss = 0.0;
                    for &i in &test_indices {
                        let (img3, target) =
                            source_item(test_source, i, config, test_imgs_3ch.as_deref())?;
                        let test_diam = test_source.diam(i);
                        let rescale = if config.rescale && test_diam > 0.0 && diam_mean > 0.0 {
                            test_diam / diam_mean as f64
                        } else {
                            1.0
                        };
                        let (aug_img, aug_lbl) = transforms::random_rotate_and_resize(
                            &img3,
                            &target,
                            config.crop_size,
                            config.scale_range,
                            rescale as f32,
                        );
                        let iv: Vec<f32> = aug_img.iter().cloned().collect();
                        let lv: Vec<f32> = aug_lbl.iter().cloned().collect();
                        let (nc, ch, cw) = aug_img.dim();
                        let it = Tensor::from_vec(iv, (1, nc, ch, cw), &candle_device)
                            .map_err(|e| CellposeError::Model(e.to_string()))?;
                        let (lc, lh, lw) = aug_lbl.dim();
                        let lt = Tensor::from_vec(lv, (1, lc, lh, lw), &candle_device)
                            .map_err(|e| CellposeError::Model(e.to_string()))?;
                        let (pred, _) = net
                            .forward(&it)
                            .map_err(|e| CellposeError::Inference(e.to_string()))?;
                        let mut l = loss_fn_seg(&pred, &lt)
                            .map_err(|e| CellposeError::Inference(e.to_string()))?;
                        if pred
                            .dim(1)
                            .map_err(|e| CellposeError::Inference(e.to_string()))?
                            > 3
                        {
                            let loss_class =
                                loss_fn_class(&pred, &lt, config.class_weights.as_deref())
                                    .map_err(|e| CellposeError::Inference(e.to_string()))?;
                            l = (l + loss_class)
                                .map_err(|e| CellposeError::Inference(e.to_string()))?;
                        }
                        let lv: f32 = l
                            .to_scalar()
                            .map_err(|e| CellposeError::Model(e.to_string()))?;
                        test_loss += lv as f64;
                    }
                    let avg_test = test_loss / test_indices.len() as f64;
                    if avg_test < best_test_loss {
                        best_test_loss = avg_test;
                    }
                    test_losses[epoch] = avg_test;
                    format!(", test_loss={:.4}", avg_test)
                }
            } else {
                String::new()
            };

            eprintln!(
                "Epoch {}/{}: lr={:.2e}, train_loss={:.4}{}",
                epoch + 1,
                config.n_epochs,
                lr,
                avg_loss,
                test_info
            );
        }

        if epoch == config.n_epochs - 1
            || (config.save_every > 0 && epoch % config.save_every == 0 && epoch != 0)
        {
            let checkpoint_path = if config.save_each && epoch != config.n_epochs - 1 {
                model_dir.join(format!("{}_epoch_{:04}", model_name, epoch))
            } else {
                final_path.clone()
            };
            var_map
                .save(&checkpoint_path)
                .map_err(|e| CellposeError::Model(format!("Failed to save model: {}", e)))?;
            eprintln!("Saved checkpoint: {}", checkpoint_path.display());
        }
    }

    // Python saves once at the final epoch and then writes the final filename
    // again before returning.
    var_map
        .save(&final_path)
        .map_err(|e| CellposeError::Model(format!("Failed to save model: {}", e)))?;
    eprintln!("Saved final model: {}", final_path.display());

    Ok(TrainSegResult {
        model_path: final_path,
        train_losses,
        test_losses,
    })
}

fn shuffle_indices(indices: &mut [usize], rng: &mut impl Rng) {
    for i in (1..indices.len()).rev() {
        let j = rng.random_range(0..=i);
        indices.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        filter_probs, label_stack_to_mask_and_target, lr_schedule, shuffle_indices, TrainSegResult,
    };
    use ndarray::Array3;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::path::PathBuf;

    #[test]
    fn lr_schedule_matches_python_warmup_points() {
        let lr = 1e-5;
        assert_eq!(lr_schedule(0, 100, lr), 0.0);
        assert!((lr_schedule(9, 100, lr) - lr).abs() < 1e-12);
        assert!((lr_schedule(10, 100, lr) - lr).abs() < 1e-12);
    }

    #[test]
    fn lr_schedule_matches_python_tail_halving() {
        let lr = 1e-5;
        assert!((lr_schedule(49, 100, lr) - lr).abs() < 1e-12);
        assert!((lr_schedule(50, 100, lr) - lr / 2.0).abs() < 1e-12);
        assert!((lr_schedule(55, 100, lr) - lr / 4.0).abs() < 1e-12);
        assert!((lr_schedule(99, 100, lr) - lr / 1024.0).abs() < 1e-12);
        assert!((lr_schedule(300, 400, lr) - lr / 2.0).abs() < 1e-12);
        assert!((lr_schedule(350, 400, lr) - lr / 64.0).abs() < 1e-12);
    }

    #[test]
    fn epoch_shuffle_is_seeded_by_epoch() {
        let mut first = vec![0, 1, 2, 3, 4, 5];
        let mut second = first.clone();
        let mut rng_first = StdRng::seed_from_u64(7);
        let mut rng_second = StdRng::seed_from_u64(7);
        shuffle_indices(&mut first, &mut rng_first);
        shuffle_indices(&mut second, &mut rng_second);
        assert_eq!(first, second);
    }

    #[test]
    fn label_stack_preserves_class_channels_after_mask_channel() {
        let mut label = Array3::<i32>::zeros((5, 2, 2));
        label[[0, 0, 0]] = 7;
        label[[1, 0, 0]] = 2;
        label[[2, 0, 0]] = 1;
        label[[3, 0, 0]] = -3;
        label[[4, 0, 0]] = 4;

        let (mask, target) = label_stack_to_mask_and_target(label).unwrap();

        assert_eq!(mask[[0, 0]], 7);
        assert_eq!(target.shape(), &[4, 2, 2]);
        assert_eq!(target[[0, 0, 0]], 2.0);
        assert_eq!(target[[1, 0, 0]], 1.0);
        assert_eq!(target[[2, 0, 0]], -3.0);
        assert_eq!(target[[3, 0, 0]], 4.0);
    }

    #[test]
    fn file_list_probability_filter_tracks_kept_source_indices() {
        let probs = Some(vec![0.2, 0.3, 0.5]);
        let filtered = filter_probs(&probs, Some(&[0, 2]), "train_probs").unwrap();

        assert_eq!(filtered, Some(vec![0.2, 0.5]));
    }

    #[test]
    fn train_seg_result_exposes_python_tuple_order() {
        let result = TrainSegResult {
            model_path: PathBuf::from("models/cellpose_test"),
            train_losses: vec![1.0, 0.5],
            test_losses: vec![0.8, 0.4],
        };
        let (filename, train_losses, test_losses) = result.as_python_tuple();
        assert_eq!(filename, std::path::Path::new("models/cellpose_test"));
        assert_eq!(train_losses, &[1.0, 0.5]);
        assert_eq!(test_losses, &[0.8, 0.4]);

        let (filename, train_losses, test_losses) = result.into_tuple();
        assert_eq!(filename, PathBuf::from("models/cellpose_test"));
        assert_eq!(train_losses, vec![1.0, 0.5]);
        assert_eq!(test_losses, vec![0.8, 0.4]);
    }
}
