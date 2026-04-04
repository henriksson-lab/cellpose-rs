//! CellposeModel — main public API for cell segmentation.
//!
//! Port of cellpose/models.py

use std::path::Path;

use ndarray::{s, Array2, Array3, Array4, ArrayD, IxDyn};

use crate::core::{self, ProgressFn};
use crate::dynamics;
use crate::error::{CellposeError, Result};
use crate::network::{Transformer, TransformerConfig};
use crate::transforms::{self, NormalizeParams};
use crate::utils;

/// Output from segmentation: masks, flows, and styles.
pub struct EvalOutput {
    /// Labeled segmentation masks. 0 = background, 1+ = cell labels.
    /// Shape: (Ly, Lx) for 2D, (Lz, Ly, Lx) for 3D.
    pub masks: ArrayD<i32>,
    /// Flow field: (2, Ly, Lx) for 2D, (3, Lz, Ly, Lx) for 3D.
    pub flows: ArrayD<f32>,
    /// Cell probability map.
    pub cellprob: ArrayD<f32>,
    /// Style vector (256-dim).
    pub styles: Array2<f32>,
}

/// Main Cellpose model for cell/nucleus segmentation.
pub struct CellposeModel {
    /// The underlying ViT-SAM transformer network.
    net: Transformer,
    /// Compute device.
    #[allow(dead_code)]
    device: core::Device,
    /// Default cell diameter for rescaling.
    pub diam_mean: f32,
    /// Whether the model uses fp16 inference.
    use_fp16: bool,
}

impl CellposeModel {
    /// Create a new CellposeModel from a pretrained safetensors file.
    ///
    /// # Arguments
    /// * `model_path` - Path to safetensors weight file
    /// * `device` - Compute device (CPU, CUDA, Metal)
    /// * `config` - Optional transformer config (defaults to ViT-L, ps=8, nout=3)
    pub fn new(
        model_path: &Path,
        device: core::Device,
        config: Option<TransformerConfig>,
    ) -> Result<Self> {
        Self::new_with_dtype(model_path, device, config, false)
    }

    /// Create a new CellposeModel with optional fp16 inference.
    pub fn new_with_dtype(
        model_path: &Path,
        device: core::Device,
        config: Option<TransformerConfig>,
        use_fp16: bool,
    ) -> Result<Self> {
        let config = config.unwrap_or_default();
        let candle_device = device.to_candle();

        let dtype = if use_fp16 { candle_core::DType::F16 } else { candle_core::DType::F32 };
        let net = crate::network::load_model_with_dtype(model_path, &config, &candle_device, dtype)
            .map_err(|e| CellposeError::Model(format!("Failed to load model: {}", e)))?;

        let diam_mean = net.diam_mean;

        Ok(Self {
            net,
            device,
            diam_mean,
            use_fp16,
        })
    }

    /// Create a CellposeModel from an already-loaded Transformer.
    pub fn from_transformer(net: Transformer, device: core::Device) -> Self {
        let diam_mean = net.diam_mean;
        Self {
            net,
            device,
            diam_mean,
            use_fp16: false,
        }
    }

    /// Run segmentation on a single 2D image.
    ///
    /// # Arguments
    /// * `img` - Input image as dynamic array (H,W), (H,W,C), or (C,H,W)
    /// * `params` - Segmentation parameters
    ///
    /// # Returns
    /// * `EvalOutput` with masks, flows, cellprob, and styles.
    pub fn eval(&self, img: &ArrayD<f32>, params: &EvalParams) -> Result<EvalOutput> {
        // Convert image to standard format (H, W, 3)
        let img_conv = transforms::convert_image(img, params.channel_axis, None, false)?;

        // Get image dimensions
        let shape = img_conv.shape();
        let (ly, lx) = (shape[0], shape[1]);

        // Compute rescale factor from diameter
        let rescale = if let Some(diameter) = params.diameter {
            self.diam_mean / diameter
        } else {
            1.0
        };

        // Transpose to (1, 3, Ly, Lx) for network input
        // img_conv is (Ly, Lx, 3)
        let mut img_nchw = Array4::<f32>::zeros((1, 3, ly, lx));
        for yi in 0..ly {
            for xi in 0..lx {
                for c in 0..3 {
                    img_nchw[[0, c, yi, xi]] = img_conv[IxDyn(&[yi, xi, c])];
                }
            }
        }

        // Normalize
        let norm_params = params.normalize_params.clone().unwrap_or_default();
        if norm_params.normalize {
            let img_dyn = img_nchw.clone().into_dyn();
            let img_norm = transforms::normalize_img(&img_dyn, &norm_params)?;
            let img_norm_4d = img_norm
                .into_dimensionality::<ndarray::Ix4>()
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            img_nchw = img_norm_4d;
        }

        // Rescale if diameter specified
        if (rescale - 1.0).abs() > 1e-4 {
            let new_ly = ((ly as f32) * rescale).round() as usize;
            let new_lx = ((lx as f32) * rescale).round() as usize;
            let mut img_resized = Array4::<f32>::zeros((1, 3, new_ly, new_lx));
            for c in 0..3 {
                let slice = img_nchw.slice(s![0, c, .., ..]).to_owned();
                let resized = transforms::resize_image_2d(&slice, new_ly, new_lx);
                img_resized.slice_mut(s![0, c, .., ..]).assign(&resized);
            }
            img_nchw = img_resized;
        }

        // Run network
        let (yf, styles) = core::run_net_with_progress(
            &self.net,
            &img_nchw,
            params.batch_size,
            params.augment,
            params.tile_overlap,
            params.bsize,
            params.progress.as_ref(),
        )?;

        // Extract dP and cellprob from network output
        // yf is (1, nout, Ly_scaled, Lx_scaled), nout=3: [dY, dX, cellprob]
        let (_, nout, ly_s, lx_s) = yf.dim();

        let mut dp = Array3::<f32>::zeros((2, ly_s, lx_s));
        let mut cellprob = Array2::<f32>::zeros((ly_s, lx_s));

        for yi in 0..ly_s {
            for xi in 0..lx_s {
                dp[[0, yi, xi]] = yf[[0, 0, yi, xi]]; // dY
                dp[[1, yi, xi]] = yf[[0, 1, yi, xi]]; // dX
                cellprob[[yi, xi]] = yf[[0, nout - 1, yi, xi]]; // cellprob
            }
        }

        // Compute masks
        let niter = params.niter.unwrap_or_else(|| {
            // Default: scale with cell size
            (200.0 * (self.diam_mean / 30.0).max(1.0)) as usize
        });

        let masks = if params.compute_masks {
            let candle_device = self.device.to_candle();
            let m = dynamics::compute_masks_gpu(
                &dp,
                &cellprob,
                niter,
                params.cellprob_threshold,
                params.flow_threshold,
                params.min_size,
                params.max_size_fraction,
                &candle_device,
            )?;

            // Resample masks back to original size if rescaled
            if (rescale - 1.0).abs() > 1e-4 {
                resample_masks(&m, ly, lx)
            } else {
                m
            }
        } else {
            Array2::<i32>::zeros((ly, lx))
        };

        // Resample flows back to original size if rescaled
        let (dp_out, cellprob_out) = if (rescale - 1.0).abs() > 1e-4 {
            let mut dp_resized = Array3::<f32>::zeros((2, ly, lx));
            for c in 0..2 {
                let slice = dp.slice(s![c, .., ..]).to_owned();
                let resized = transforms::resize_image_2d(&slice, ly, lx);
                dp_resized.slice_mut(s![c, .., ..]).assign(&resized);
            }
            let cp_resized = transforms::resize_image_2d(&cellprob, ly, lx);
            (dp_resized, cp_resized)
        } else {
            (dp, cellprob)
        };

        // Post-process: fill holes and remove small masks
        let masks = if params.compute_masks {
            utils::fill_holes_and_remove_small_masks(&masks, params.min_size)
        } else {
            masks
        };

        Ok(EvalOutput {
            masks: masks.into_dyn(),
            flows: dp_out.into_dyn(),
            cellprob: cellprob_out.into_dyn(),
            styles,
        })
    }

    /// Run segmentation on a batch of 2D images simultaneously.
    ///
    /// All images must be the same size. Runs a single batched GPU forward pass,
    /// then computes masks for each image (in parallel via rayon).
    ///
    /// # Arguments
    /// * `imgs` - Vec of input images, each as dynamic array (H,W,C) or (H,W)
    /// * `params` - Segmentation parameters
    ///
    /// # Returns
    /// * Vec of `EvalOutput`, one per image.
    pub fn eval_batch(&self, imgs: &[ArrayD<f32>], params: &EvalParams) -> Result<Vec<EvalOutput>> {
        use rayon::prelude::*;

        if imgs.is_empty() {
            return Ok(Vec::new());
        }

        let n_imgs = imgs.len();
        let norm_params = params.normalize_params.clone().unwrap_or_default();
        let rescale = if let Some(diameter) = params.diameter {
            self.diam_mean / diameter
        } else {
            1.0
        };

        // Convert and preprocess all images
        let mut preprocessed: Vec<ndarray::Array3<f32>> = Vec::with_capacity(n_imgs);
        let mut ly = 0usize;
        let mut lx = 0usize;
        for img in imgs {
            let img_conv = transforms::convert_image(img, params.channel_axis, None, false)?;
            if ly == 0 {
                ly = img_conv.shape()[0];
                lx = img_conv.shape()[1];
            }
            let mut single = ndarray::Array3::<f32>::zeros((3, ly, lx));
            for yi in 0..ly {
                for xi in 0..lx {
                    for c in 0..3 {
                        single[[c, yi, xi]] = img_conv[IxDyn(&[yi, xi, c])];
                    }
                }
            }
            if norm_params.normalize {
                let img_dyn = single.clone().insert_axis(ndarray::Axis(0)).into_dyn();
                let img_norm = transforms::normalize_img(&img_dyn, &norm_params)?;
                let s4 = img_norm.into_dimensionality::<ndarray::Ix4>()
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
                single = s4.index_axis(ndarray::Axis(0), 0).to_owned();
            }
            if (rescale - 1.0).abs() > 1e-4 {
                let ly_s = ((ly as f32) * rescale).round() as usize;
                let lx_s = ((lx as f32) * rescale).round() as usize;
                let mut resized = ndarray::Array3::<f32>::zeros((3, ly_s, lx_s));
                for c in 0..3 {
                    let slice = single.slice(s![c, .., ..]).to_owned();
                    let r = transforms::resize_image_2d(&slice, ly_s, lx_s);
                    resized.slice_mut(s![c, .., ..]).assign(&r);
                }
                preprocessed.push(resized);
            } else {
                preprocessed.push(single);
            }
        }

        let (ly_s, lx_s) = (preprocessed[0].shape()[1], preprocessed[0].shape()[2]);
        let bsize = params.bsize;
        let nout = self.net.config.nout;
        let device = self.net.device();
        let model_dtype = self.net.w2_dtype();
        let needs_tiling = ly_s > bsize || lx_s > bsize;

        // Create internal tiles for each image and collect them all
        // For images <= bsize, there's exactly 1 tile (the image itself).
        struct ImageTiling {
            ysub: Vec<[usize; 2]>,
            xsub: Vec<[usize; 2]>,
            tile_ly: usize,
            tile_lx: usize,
            ntiles: usize,
        }

        let mut all_tiles: Vec<f32> = Vec::new();
        let mut image_tilings: Vec<ImageTiling> = Vec::with_capacity(n_imgs);
        let mut tile_h = 0usize;
        let mut tile_w = 0usize;

        for img in &preprocessed {
            if needs_tiling {
                let tiles = transforms::make_tiles(img, bsize, params.augment, params.tile_overlap);
                let (ny, nx, nchan, th, tw) = tiles.img.dim();
                tile_h = th;
                tile_w = tw;
                let ntiles = ny * nx;
                // Flatten tiles to (ntiles, nchan, th, tw) and append
                let flat = tiles.img.into_shape_with_order((ntiles, nchan, th, tw))
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
                all_tiles.extend(flat.iter());
                image_tilings.push(ImageTiling {
                    ysub: tiles.ysub,
                    xsub: tiles.xsub,
                    tile_ly: tiles.ly,
                    tile_lx: tiles.lx,
                    ntiles,
                });
            } else {
                // Single tile = the whole image, possibly padded to bsize
                tile_h = bsize.max(ly_s);
                tile_w = bsize.max(lx_s);
                let mut padded = ndarray::Array3::<f32>::zeros((3, tile_h, tile_w));
                padded.slice_mut(s![.., ..ly_s, ..lx_s]).assign(img);
                all_tiles.extend(padded.iter());
                image_tilings.push(ImageTiling {
                    ysub: vec![[0, ly_s]],
                    xsub: vec![[0, lx_s]],
                    tile_ly: ly_s,
                    tile_lx: lx_s,
                    ntiles: 1,
                });
            }
        }

        let total_tiles = all_tiles.len() / (3 * tile_h * tile_w);

        // Batched forward pass — all tiles from all images in one go
        let mut batch_tensor = candle_core::Tensor::from_vec(
            all_tiles, (total_tiles, 3, tile_h, tile_w), device,
        ).map_err(|e| CellposeError::Model(e.to_string()))?;

        if model_dtype != candle_core::DType::F32 {
            batch_tensor = batch_tensor.to_dtype(model_dtype)
                .map_err(|e| CellposeError::Model(e.to_string()))?;
        }

        let (pred, _style) = self.net.forward(&batch_tensor)
            .map_err(|e| CellposeError::Inference(e.to_string()))?;

        let pred_f32 = if model_dtype != candle_core::DType::F32 {
            pred.to_dtype(candle_core::DType::F32)
                .map_err(|e| CellposeError::Model(e.to_string()))?
        } else {
            pred
        };

        let pred_data: Vec<f32> = pred_f32.flatten_all()
            .map_err(|e| CellposeError::Model(e.to_string()))?
            .to_vec1()
            .map_err(|e| CellposeError::Model(e.to_string()))?;
        let pred_arr = ndarray::Array4::from_shape_vec(
            (total_tiles, nout, tile_h, tile_w), pred_data,
        ).map_err(|e| CellposeError::Shape(e.to_string()))?;

        // Scatter tile outputs back per image and average_tiles
        let niter = params.niter.unwrap_or_else(|| {
            (200.0 * (self.diam_mean / 30.0).max(1.0)) as usize
        });
        let candle_device = self.device.to_candle();

        let mut tile_offset = 0usize;
        let mut per_image: Vec<(Array3<f32>, Array2<f32>, Array2<i32>)> = Vec::with_capacity(n_imgs);

        for tiling in &image_tilings {
            let nt = tiling.ntiles;
            // Extract this image's tile outputs
            let tile_outputs = pred_arr.slice(s![tile_offset..tile_offset + nt, .., .., ..]).to_owned();
            tile_offset += nt;

            // Average tiles back to image size
            let yf = transforms::average_tiles(
                &tile_outputs,
                &tiling.ysub,
                &tiling.xsub,
                tiling.tile_ly,
                tiling.tile_lx,
            );

            // Extract dp and cellprob (crop to actual scaled size)
            let mut dp = Array3::<f32>::zeros((2, ly_s, lx_s));
            let mut cellprob = Array2::<f32>::zeros((ly_s, lx_s));
            for yi in 0..ly_s {
                for xi in 0..lx_s {
                    dp[[0, yi, xi]] = yf[[0, yi, xi]];
                    dp[[1, yi, xi]] = yf[[1, yi, xi]];
                    cellprob[[yi, xi]] = yf[[nout - 1, yi, xi]];
                }
            }

            let masks = if params.compute_masks {
                let m = dynamics::compute_masks_gpu(
                    &dp, &cellprob, niter,
                    params.cellprob_threshold, params.flow_threshold,
                    params.min_size, params.max_size_fraction,
                    &candle_device,
                )?;
                if (rescale - 1.0).abs() > 1e-4 {
                    resample_masks(&m, ly, lx)
                } else {
                    m
                }
            } else {
                Array2::<i32>::zeros((ly, lx))
            };
            per_image.push((dp, cellprob, masks));
        }

        // Post-process in parallel
        let results: Vec<Result<EvalOutput>> = per_image.into_par_iter().map(|(dp, cellprob, masks)| {
            let masks = if params.compute_masks {
                utils::fill_holes_and_remove_small_masks(&masks, params.min_size)
            } else {
                masks
            };

            let (dp_out, cellprob_out) = if (rescale - 1.0).abs() > 1e-4 {
                let mut dp_resized = Array3::<f32>::zeros((2, ly, lx));
                for c in 0..2 {
                    let slice = dp.slice(s![c, .., ..]).to_owned();
                    let resized = transforms::resize_image_2d(&slice, ly, lx);
                    dp_resized.slice_mut(s![c, .., ..]).assign(&resized);
                }
                let cp_resized = transforms::resize_image_2d(&cellprob, ly, lx);
                (dp_resized, cp_resized)
            } else {
                (dp, cellprob)
            };

            Ok(EvalOutput {
                masks: masks.into_dyn(),
                flows: dp_out.into_dyn(),
                cellprob: cellprob_out.into_dyn(),
                styles: ndarray::Array2::zeros((1, 256)),
            })
        }).collect();

        results.into_iter().collect()
    }

    /// Run segmentation on a 3D z-stack.
    pub fn eval_3d(&self, img: &ArrayD<f32>, params: &EvalParams) -> Result<EvalOutput> {
        // Convert to (Lz, H, W, 3) then to (Lz, 3, H, W)
        let img_conv = transforms::convert_image(img, params.channel_axis, params.z_axis, true)?;
        let shape = img_conv.shape();
        let (lz, ly, lx) = (shape[0], shape[1], shape[2]);

        let mut img_nchw = Array4::<f32>::zeros((lz, 3, ly, lx));
        for z in 0..lz {
            for yi in 0..ly {
                for xi in 0..lx {
                    for c in 0..3 {
                        img_nchw[[z, c, yi, xi]] = img_conv[IxDyn(&[z, yi, xi, c])];
                    }
                }
            }
        }

        // Normalize
        let norm_params = params.normalize_params.clone().unwrap_or_default();
        if norm_params.normalize {
            let img_dyn = img_nchw.clone().into_dyn();
            let img_norm = transforms::normalize_img(&img_dyn, &norm_params)?;
            img_nchw = img_norm
                .into_dimensionality::<ndarray::Ix4>()
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
        }

        // Run 3D inference
        let (yf, styles) = core::run_3d_with_progress(
            &self.net,
            &img_nchw,
            params.batch_size,
            params.augment,
            params.tile_overlap,
            params.bsize,
            params.progress.as_ref(),
        )?;

        // yf is (Lz, 4, Ly, Lx) with [dZ, dY, dX, cellprob]
        let mut dp = ndarray::Array4::<f32>::zeros((3, lz, ly, lx));
        let mut cellprob = Array3::<f32>::zeros((lz, ly, lx));

        for z in 0..lz {
            for yi in 0..ly {
                for xi in 0..lx {
                    dp[[0, z, yi, xi]] = yf[[z, 0, yi, xi]]; // dZ
                    dp[[1, z, yi, xi]] = yf[[z, 1, yi, xi]]; // dY
                    dp[[2, z, yi, xi]] = yf[[z, 2, yi, xi]]; // dX
                    cellprob[[z, yi, xi]] = yf[[z, 3, yi, xi]];
                }
            }
        }

        // For 3D: compute masks per-slice and stitch, or use full 3D dynamics
        let masks = if params.compute_masks {
            if params.stitch_threshold > 0.0 {
                // 2D per-slice + stitch
                let mut masks_3d = ndarray::Array3::<i32>::zeros((lz, ly, lx));
                for z in 0..lz {
                    let dp_slice = Array3::<f32>::from_shape_fn((2, ly, lx), |(c, yi, xi)| {
                        dp[[c + 1, z, yi, xi]] // dY, dX
                    });
                    let cp_slice = cellprob.slice(s![z, .., ..]).to_owned();
                    let niter = params.niter.unwrap_or(200);
                    let m = dynamics::compute_masks(
                        &dp_slice,
                        &cp_slice,
                        niter,
                        params.cellprob_threshold,
                        params.flow_threshold,
                        params.min_size,
                        params.max_size_fraction,
                    )?;
                    masks_3d.slice_mut(s![z, .., ..]).assign(&m);
                }
                let masks_3d = utils::stitch3d(&masks_3d, params.stitch_threshold);
                utils::fill_holes_and_remove_small_masks_3d(&masks_3d, params.min_size)
            } else {
                // TODO: Full 3D dynamics (compute_masks_3d)
                // For now, fall back to per-slice
                let mut masks_3d = ndarray::Array3::<i32>::zeros((lz, ly, lx));
                for z in 0..lz {
                    let dp_slice = Array3::<f32>::from_shape_fn((2, ly, lx), |(c, yi, xi)| {
                        dp[[c + 1, z, yi, xi]]
                    });
                    let cp_slice = cellprob.slice(s![z, .., ..]).to_owned();
                    let niter = params.niter.unwrap_or(200);
                    let m = dynamics::compute_masks(
                        &dp_slice,
                        &cp_slice,
                        niter,
                        params.cellprob_threshold,
                        params.flow_threshold,
                        params.min_size,
                        params.max_size_fraction,
                    )?;
                    masks_3d.slice_mut(s![z, .., ..]).assign(&m);
                }
                masks_3d
            }
        } else {
            ndarray::Array3::<i32>::zeros((lz, ly, lx))
        };

        Ok(EvalOutput {
            masks: masks.into_dyn(),
            flows: dp.into_dyn(),
            cellprob: cellprob.into_dyn(),
            styles,
        })
    }
}

/// Parameters for segmentation.
#[derive(Clone)]
pub struct EvalParams {
    /// Cell diameter in pixels. Used to compute rescaling: scale = diam_mean / diameter.
    /// None = no rescaling.
    pub diameter: Option<f32>,
    /// Number of tiles per batch (default 8).
    pub batch_size: usize,
    /// Tile size in pixels (default 256).
    pub bsize: usize,
    /// Tile overlap fraction (default 0.1).
    pub tile_overlap: f64,
    /// Test-time augmentation (default false).
    pub augment: bool,
    /// Flow error threshold; masks above this are removed (default 0.4).
    pub flow_threshold: f32,
    /// Cell probability threshold (default 0.0).
    pub cellprob_threshold: f32,
    /// Minimum mask size in pixels (default 15).
    pub min_size: i32,
    /// Maximum mask size as fraction of image (default 0.4).
    pub max_size_fraction: f32,
    /// Number of Euler integration iterations. None = auto-scale with diameter.
    pub niter: Option<usize>,
    /// Whether to compute masks (default true). Set false for flows-only.
    pub compute_masks: bool,
    /// Normalization parameters. None = default percentile normalization.
    pub normalize_params: Option<NormalizeParams>,
    /// Channel axis hint for convert_image.
    pub channel_axis: Option<usize>,
    /// Z axis hint for 3D images.
    pub z_axis: Option<usize>,
    /// IoU threshold for stitching 2D masks across z-slices (0 = no stitching).
    pub stitch_threshold: f32,
    /// Optional progress callback: receives (tiles_completed, total_tiles).
    pub progress: Option<ProgressFn>,
}

impl Default for EvalParams {
    fn default() -> Self {
        Self {
            diameter: Some(30.0),
            batch_size: 8,
            bsize: 256,
            tile_overlap: 0.1,
            augment: false,
            flow_threshold: 0.4,
            cellprob_threshold: 0.0,
            min_size: 15,
            max_size_fraction: 0.4,
            niter: None,
            compute_masks: true,
            normalize_params: None,
            channel_axis: None,
            z_axis: None,
            stitch_threshold: 0.0,
            progress: None,
        }
    }
}

/// Resample labeled masks to a new size using nearest-neighbor interpolation.
fn resample_masks(masks: &Array2<i32>, new_h: usize, new_w: usize) -> Array2<i32> {
    let (h, w) = masks.dim();
    let mut out = Array2::<i32>::zeros((new_h, new_w));
    for yi in 0..new_h {
        let src_y = ((yi as f64 + 0.5) * h as f64 / new_h as f64) as usize;
        let src_y = src_y.min(h - 1);
        for xi in 0..new_w {
            let src_x = ((xi as f64 + 0.5) * w as f64 / new_w as f64) as usize;
            let src_x = src_x.min(w - 1);
            out[[yi, xi]] = masks[[src_y, src_x]];
        }
    }
    out
}
