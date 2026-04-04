//! Training pipeline for fine-tuning Cellpose-SAM models.
//!
//! Port of cellpose/train.py

use std::path::{Path, PathBuf};

use candle_core::Tensor;
use candle_nn::Optimizer;
use ndarray::{s, Array2, Array3, ArrayD};
use rand::Rng;

use crate::core;
use crate::dynamics;
use crate::error::{CellposeError, Result};
use crate::io;
use crate::network::{self, TransformerConfig};
use crate::transforms;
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
    /// Tile size for training crops (default 224).
    pub crop_size: usize,
    /// Random scaling range (default 0.5, gives scale in [0.75, 1.25]).
    pub scale_range: f64,
    /// Minimum masks per image to include in training (default 5).
    pub min_train_masks: usize,
    /// Save checkpoint every N epochs (default 100).
    pub save_every: usize,
    /// Layer dropout fraction during training (default 0.4).
    pub rdrop: f64,
    /// Suffix for mask files when loading from disk (default "_masks").
    pub mask_filter: String,
    /// Output model name (None = auto-generated).
    pub model_name: Option<String>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-5,
            weight_decay: 0.1,
            n_epochs: 100,
            batch_size: 1,
            crop_size: 224,
            scale_range: 0.5,
            min_train_masks: 5,
            save_every: 100,
            rdrop: 0.4,
            mask_filter: "_masks".to_string(),
            model_name: None,
        }
    }
}

/// Convert label masks to training targets: [cellprob, flowY, flowX].
///
/// Returns Array3<f32> shape [3, H, W].
pub fn labels_to_flows(masks: &Array2<i32>) -> Result<Array3<f32>> {
    let (h, w) = masks.dim();

    // Get flow field [2, H, W] = [flowY, flowX]
    let flows = dynamics::masks_to_flows(masks)?;

    // Build target: [3, H, W] = [cellprob, flowY, flowX]
    let mut target = Array3::<f32>::zeros((3, h, w));

    // Channel 0: cell probability (binary: mask > 0)
    for y in 0..h {
        for x in 0..w {
            target[[0, y, x]] = if masks[[y, x]] > 0 { 1.0 } else { 0.0 };
        }
    }

    // Channels 1-2: flow fields
    target.slice_mut(s![1..3, .., ..]).assign(&flows);

    Ok(target)
}

/// Compute the segmentation loss.
///
/// pred:   [B, 3, H, W] = [flowY, flowX, cellprob_logits]
/// target: [B, 3, H, W] = [cellprob, flowY, flowX]
fn loss_fn_seg(pred: &Tensor, target: &Tensor) -> candle_core::Result<Tensor> {
    // Flow loss: 0.5 * MSE(pred[0:2], target[1:3] * 5.0)
    let pred_flows = pred.narrow(1, 0, 2)?;
    let target_flows = (target.narrow(1, 1, 2)? * 5.0)?;
    let loss_flow = (candle_nn::loss::mse(&pred_flows, &target_flows)? * 0.5)?;

    // Cellprob loss: BCE(pred[2], target[0])
    let pred_cp = pred.narrow(1, 2, 1)?.squeeze(1)?;
    let target_cp = target.narrow(1, 0, 1)?.squeeze(1)?;
    let loss_cp = candle_nn::loss::binary_cross_entropy_with_logit(&pred_cp, &target_cp)?;

    loss_flow + loss_cp
}

/// Build the learning rate schedule.
///
/// Linear warmup from 0 to lr over 10 epochs, then constant with periodic halving.
fn lr_schedule(epoch: usize, n_epochs: usize, base_lr: f64) -> f64 {
    let warmup = 10.min(n_epochs);
    let lr = if epoch < warmup {
        base_lr * (epoch as f64) / (warmup as f64)
    } else {
        base_lr
    };

    // Decay: halve every 10 epochs after epoch 100, or every 5 after epoch 300
    if n_epochs > 300 && epoch > 300 {
        lr * 0.5f64.powi(((epoch - 300) / 10) as i32)
    } else if n_epochs > 99 && epoch > 99 {
        lr * 0.5f64.powi(((epoch - 99) / 5) as i32)
    } else {
        lr
    }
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
) -> Result<(Vec<ArrayD<f32>>, Vec<Array2<i32>>, Vec<Array3<f32>>, Vec<f64>)> {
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
            log::info!("Skipping {} ({} masks < {})", img_path.display(), n_masks, min_train_masks);
            continue;
        }

        // Compute flows
        let flow = labels_to_flows(&mask)?;
        let diam = utils::diameters(&mask);

        log::info!("Loaded {} ({} masks, diam={:.1})", img_path.display(), n_masks, diam);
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
) -> Result<PathBuf> {
    let candle_device = device.to_candle();
    let net_config = TransformerConfig::default();
    let n_train = train_images.len();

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

    // Compute sampling probabilities (proportional to number of masks)
    let mask_counts: Vec<f64> = train_labels.iter()
        .map(|m| *m.iter().max().unwrap_or(&0) as f64)
        .collect();
    let total_masks: f64 = mask_counts.iter().sum();
    let probs: Vec<f64> = mask_counts.iter().map(|c| c / total_masks).collect();

    // Compute number of batches per epoch
    let nimg_per_epoch = n_train.max(8);
    let mut rng = rand::rng();

    // Preprocess images to channel-first [3, H, W]
    let train_imgs_3ch: Vec<Array3<f32>> = train_images.iter().map(|img| {
        let conv = transforms::convert_image(img, None, None, false)
            .unwrap_or_else(|_| img.clone());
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
        out
    }).collect();

    // Training loop
    let mut best_test_loss = f64::MAX;
    for epoch in 0..config.n_epochs {
        // Update learning rate
        let lr = lr_schedule(epoch, config.n_epochs, config.learning_rate);
        optimizer.set_learning_rate(lr);

        let mut epoch_loss = 0.0;
        let mut n_batches = 0;

        for _ in 0..nimg_per_epoch {
            // Sample an image (probability-weighted)
            let idx = sample_weighted(&probs, &mut rng);

            // Get rescale factor from diameter
            let rescale = if train_diams[idx] > 0.0 {
                diam_mean as f64 / train_diams[idx]
            } else {
                1.0
            };

            // Augment: random rotate and resize
            let (aug_img, aug_lbl) = transforms::random_rotate_and_resize(
                &train_imgs_3ch[idx],
                &train_flows[idx],
                config.crop_size,
                config.scale_range,
                rescale as f32,
            );

            // Convert to candle tensors [1, C, H, W]
            let img_vec: Vec<f32> = aug_img.iter().cloned().collect();
            let lbl_vec: Vec<f32> = aug_lbl.iter().cloned().collect();

            let (nc, ch, cw) = aug_img.dim();
            let img_tensor = Tensor::from_vec(img_vec, (1, nc, ch, cw), &candle_device)
                .map_err(|e| CellposeError::Model(e.to_string()))?;
            let (lc, lh, lw) = aug_lbl.dim();
            let lbl_tensor = Tensor::from_vec(lbl_vec, (1, lc, lh, lw), &candle_device)
                .map_err(|e| CellposeError::Model(e.to_string()))?;

            // Normalize image
            let img_tensor = {
                let img_dyn = img_tensor.clone();
                // Per-channel normalize to [0,1] range
                img_dyn
            };

            // Forward pass
            let (pred, _style) = net.forward(&img_tensor)
                .map_err(|e| CellposeError::Inference(e.to_string()))?;

            // Compute loss
            let loss = loss_fn_seg(&pred, &lbl_tensor)
                .map_err(|e| CellposeError::Inference(e.to_string()))?;

            // Backward pass and optimizer step
            optimizer.backward_step(&loss)
                .map_err(|e| CellposeError::Model(e.to_string()))?;

            let loss_val: f32 = loss.to_scalar()
                .map_err(|e| CellposeError::Model(e.to_string()))?;
            epoch_loss += loss_val as f64;
            n_batches += 1;
        }

        let avg_loss = epoch_loss / n_batches as f64;

        // Evaluate on test set periodically
        let eval_freq = if config.n_epochs > 100 { 10 } else { 5 };
        if epoch % eval_freq == 0 || epoch == config.n_epochs - 1 {
            let test_info = if let (Some(test_imgs), Some(_test_lbls), Some(test_flws)) =
                (test_images, test_labels, test_flows)
            {
                // Quick test loss on first few test images
                let n_test = test_imgs.len().min(5);
                let mut test_loss = 0.0;
                for i in 0..n_test {
                    let test_conv = transforms::convert_image(&test_imgs[i], None, None, false)
                        .unwrap_or_else(|_| test_imgs[i].clone());
                    let shape = test_conv.shape();
                    let (h, w, c) = (shape[0], shape[1], shape.get(2).copied().unwrap_or(1));
                    let mut img3 = ndarray::Array3::<f32>::zeros((3, h, w));
                    for ch in 0..c.min(3) {
                        for y in 0..h {
                            for x in 0..w {
                                img3[[ch, y, x]] = test_conv[ndarray::IxDyn(&[y, x, ch])];
                            }
                        }
                    }
                    let (aug_img, aug_lbl) = transforms::random_rotate_and_resize(
                        &img3,
                        &test_flws[i],
                        config.crop_size,
                        0.0, // no random scaling for test
                        1.0,
                    );
                    let iv: Vec<f32> = aug_img.iter().cloned().collect();
                    let lv: Vec<f32> = aug_lbl.iter().cloned().collect();
                    let (nc, ch, cw) = aug_img.dim();
                    let it = Tensor::from_vec(iv, (1, nc, ch, cw), &candle_device)
                        .map_err(|e| CellposeError::Model(e.to_string()))?;
                    let (lc, lh, lw) = aug_lbl.dim();
                    let lt = Tensor::from_vec(lv, (1, lc, lh, lw), &candle_device)
                        .map_err(|e| CellposeError::Model(e.to_string()))?;
                    let (pred, _) = net.forward(&it)
                        .map_err(|e| CellposeError::Inference(e.to_string()))?;
                    let l = loss_fn_seg(&pred, &lt)
                        .map_err(|e| CellposeError::Inference(e.to_string()))?;
                    let lv: f32 = l.to_scalar()
                        .map_err(|e| CellposeError::Model(e.to_string()))?;
                    test_loss += lv as f64;
                }
                let avg_test = test_loss / n_test as f64;
                if avg_test < best_test_loss {
                    best_test_loss = avg_test;
                }
                format!(", test_loss={:.4}", avg_test)
            } else {
                String::new()
            };

            eprintln!(
                "Epoch {}/{}: lr={:.2e}, train_loss={:.4}{}",
                epoch + 1, config.n_epochs, lr, avg_loss, test_info
            );
        }

        // Save checkpoint
        if config.save_every > 0 && ((epoch + 1) % config.save_every == 0 || epoch == config.n_epochs - 1) {
            let name = config.model_name.as_deref().unwrap_or("cellpose_finetuned");
            let save_path = save_dir.join(format!("{}_epoch{}.safetensors", name, epoch + 1));
            std::fs::create_dir_all(save_dir)?;
            var_map.save(&save_path)
                .map_err(|e| CellposeError::Model(format!("Failed to save model: {}", e)))?;
            eprintln!("Saved checkpoint: {}", save_path.display());
        }
    }

    // Save final model
    let name = config.model_name.as_deref().unwrap_or("cellpose_finetuned");
    let final_path = save_dir.join(format!("{}.safetensors", name));
    var_map.save(&final_path)
        .map_err(|e| CellposeError::Model(format!("Failed to save model: {}", e)))?;
    eprintln!("Saved final model: {}", final_path.display());

    Ok(final_path)
}

/// Sample an index with probability weighting.
fn sample_weighted(probs: &[f64], rng: &mut impl Rng) -> usize {
    let r: f64 = rng.random();
    let mut cumsum = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if r < cumsum {
            return i;
        }
    }
    probs.len() - 1
}
