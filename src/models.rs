//! CellposeModel — main public API for cell segmentation.
//!
//! Port of cellpose/models.py

use std::path::{Path, PathBuf};

use ndarray::{s, Array2, Array3, Array4, ArrayD, IxDyn};

use crate::core::{self, ProgressFn};
use crate::dynamics;
use crate::error::{CellposeError, Result};
use crate::network::{Transformer, TransformerConfig};
use crate::transforms::{self, NormalizeParams};
use crate::utils;

/// Built-in Cellpose-SAM model names.
pub const MODEL_NAMES: &[&str] = &["cpsam"];

/// Name of the GUI/CLI user-model list file in the Cellpose model directory.
pub const MODEL_LIST_FILENAME: &str = "gui_models.txt";

/// Python `CellposeModel` defaults to `use_bfloat16=True`.
pub const DEFAULT_USE_BFLOAT16: bool = true;

/// Output from segmentation: masks, flows, and styles.
pub struct EvalOutput {
    /// Labeled segmentation masks. 0 = background, 1+ = cell labels.
    /// Shape: (Ly, Lx) for 2D, (Lz, Ly, Lx) for 3D.
    pub masks: ArrayD<i32>,
    /// Flow field: (2, Ly, Lx) for 2D, (3, Lz, Ly, Lx) for 3D.
    pub flows: ArrayD<f32>,
    /// RGB/HSV flow visualization corresponding to Python `flows[0]`.
    pub flow_rgb: ArrayD<u8>,
    /// Cell probability map.
    pub cellprob: ArrayD<f32>,
    /// Style vector (256-dim).
    pub styles: Array2<f32>,
}

/// Borrowed view of the Python `flows` return value.
///
/// Python `CellposeModel.eval` returns `(masks, flows, styles)`, where
/// `flows[0]` is flow RGB, `flows[1]` is dP, `flows[2]` is cell probability,
/// matching the current Python return structure.
pub struct PythonEvalFlows<'a> {
    pub flow_rgb: &'a ArrayD<u8>,
    pub d_p: &'a ArrayD<f32>,
    pub cellprob: &'a ArrayD<f32>,
}

/// One entry from Python's `flows` list returned by `CellposeModel.eval`.
pub enum PythonEvalFlow<'a> {
    FlowRgb(&'a ArrayD<u8>),
    Dp(&'a ArrayD<f32>),
    Cellprob(&'a ArrayD<f32>),
}

impl<'a> PythonEvalFlows<'a> {
    /// Borrow the Python-compatible `flows` list shape:
    /// `[flow_rgb, dP, cellprob]`.
    pub fn as_python_list(&self) -> [PythonEvalFlow<'a>; 3] {
        [
            PythonEvalFlow::FlowRgb(self.flow_rgb),
            PythonEvalFlow::Dp(self.d_p),
            PythonEvalFlow::Cellprob(self.cellprob),
        ]
    }
}

/// Borrowed view of Python's list-input `eval` return:
/// `(masks, flows, styles)`, where each field is a list ordered by image.
pub struct PythonEvalBatch<'a> {
    pub masks: Vec<&'a ArrayD<i32>>,
    pub flows: Vec<PythonEvalFlows<'a>>,
    pub styles: Vec<&'a Array2<f32>>,
}

impl EvalOutput {
    /// Return data in the same logical grouping as Python `eval`:
    /// `(masks, flows, styles)`.
    pub fn as_python_eval(&self) -> (&ArrayD<i32>, PythonEvalFlows<'_>, &Array2<f32>) {
        (
            &self.masks,
            PythonEvalFlows {
                flow_rgb: &self.flow_rgb,
                d_p: &self.flows,
                cellprob: &self.cellprob,
            },
            &self.styles,
        )
    }
}

/// Return a batch of `EvalOutput` values in Python's list-input grouping:
/// `(masks, flows, styles)` with one list entry per image.
pub fn as_python_eval_batch(outputs: &[EvalOutput]) -> PythonEvalBatch<'_> {
    PythonEvalBatch {
        masks: outputs.iter().map(|out| &out.masks).collect(),
        flows: outputs
            .iter()
            .map(|out| PythonEvalFlows {
                flow_rgb: &out.flow_rgb,
                d_p: &out.flows,
                cellprob: &out.cellprob,
            })
            .collect(),
        styles: outputs.iter().map(|out| &out.styles).collect(),
    }
}

/// Rust snake_case equivalent of Python `model_path`.
///
/// Cellpose v4 only has the built-in `cpsam` model here, so the arguments are
/// accepted for API parity and ignored just like Python delegates all calls to
/// `cache_CPSAM_model_path`.
pub fn model_path(_model_type: &str, _model_index: usize) -> Result<PathBuf> {
    cache_cpsam_model_path()
}

/// Rust snake_case equivalent of Python `cache_CPSAM_model_path`.
pub fn cache_cpsam_model_path() -> Result<PathBuf> {
    let model_dir = crate::network::default_model_dir();
    std::fs::create_dir_all(&model_dir)?;
    let cached_file = crate::network::default_model_path();
    if cached_file.exists() {
        return Ok(cached_file);
    }

    crate::network::download_model(false).map_err(|e| {
        CellposeError::Io(std::io::Error::new(
            std::io::ErrorKind::Other,
            e.to_string(),
        ))
    })
}

/// Return the path to Python's `MODEL_LIST_PATH` equivalent.
pub fn model_list_path() -> PathBuf {
    crate::network::default_model_dir().join(MODEL_LIST_FILENAME)
}

/// Rust snake_case equivalent of Python `get_user_models`.
pub fn get_user_models() -> Result<Vec<String>> {
    let path = model_list_path();
    if !path.exists() {
        return Ok(Vec::new());
    }

    let contents = std::fs::read_to_string(path)?;
    Ok(contents
        .lines()
        .map(str::trim_end)
        .map(ToOwned::to_owned)
        .collect())
}

fn resolve_pretrained_model_path(pretrained_model: &Path) -> Result<PathBuf> {
    if pretrained_model.exists() {
        return Ok(pretrained_model.to_path_buf());
    }

    let model_name = pretrained_model.to_string_lossy();
    let mut all_models: Vec<String> = MODEL_NAMES.iter().map(|name| (*name).to_string()).collect();
    all_models.extend(get_user_models()?);

    let resolved = if all_models.iter().any(|name| name == model_name.as_ref()) {
        crate::network::default_model_dir().join(model_name.as_ref())
    } else {
        crate::network::default_model_path()
    };

    if resolved.exists() {
        Ok(resolved)
    } else if resolved.file_name().and_then(|name| name.to_str()) == Some("cpsam") {
        cache_cpsam_model_path()
    } else {
        Err(CellposeError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("model file not recognized: {}", resolved.display()),
        )))
    }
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
    /// Whether the model uses bfloat16 inference.
    #[allow(dead_code)]
    use_bfloat16: bool,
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
        Self::new_with_dtype(model_path, device, config, DEFAULT_USE_BFLOAT16)
    }

    /// Create a new CellposeModel with Python-compatible optional bfloat16 inference.
    pub fn new_with_dtype(
        model_path: &Path,
        device: core::Device,
        config: Option<TransformerConfig>,
        use_bfloat16: bool,
    ) -> Result<Self> {
        let config = config.unwrap_or_default();
        let candle_device = device.to_candle();

        let effective_use_bfloat16 = use_bfloat16 && device != core::Device::Cpu;
        let dtype = if effective_use_bfloat16 {
            candle_core::DType::BF16
        } else {
            candle_core::DType::F32
        };
        let model_path = resolve_pretrained_model_path(model_path)?;
        let net =
            crate::network::load_model_with_dtype(&model_path, &config, &candle_device, dtype)
                .map_err(|e| CellposeError::Model(format!("Failed to load model: {}", e)))?;

        let diam_mean = net.diam_mean;

        Ok(Self {
            net,
            device,
            diam_mean,
            use_bfloat16: effective_use_bfloat16,
        })
    }

    /// Create a CellposeModel from an already-loaded Transformer.
    pub fn from_transformer(net: Transformer, device: core::Device) -> Self {
        let diam_mean = net.diam_mean;
        Self {
            net,
            device,
            diam_mean,
            use_bfloat16: false,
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
        let mut img_conv = transforms::convert_image(img, params.channel_axis, None, false)?;

        // Get image dimensions
        let shape = img_conv.shape();
        let (ly, lx) = (shape[0], shape[1]);

        // Compute rescale factor from diameter
        let rescale = image_scaling(params.diameter);

        // Normalize while the image is still channel-last, matching Cellpose.
        let norm_params = params.normalize_params.clone().unwrap_or_default();
        if should_apply_normalization(&norm_params) {
            img_conv = transforms::normalize_img(&img_conv, &norm_params)?;
        }

        // Stack dimension: Python core.run_net expects (Lz, Ly, Lx, nchan).
        let mut img_stack = Array4::<f32>::zeros((1, ly, lx, 3));
        for yi in 0..ly {
            for xi in 0..lx {
                for c in 0..3 {
                    img_stack[[0, yi, xi, c]] = img_conv[IxDyn(&[yi, xi, c])];
                }
            }
        }

        // Rescale if diameter specified
        if (rescale - 1.0).abs() > 1e-4 {
            let new_ly = ((ly as f32) * rescale).round() as usize;
            let new_lx = ((lx as f32) * rescale).round() as usize;
            let mut img_resized = Array4::<f32>::zeros((1, new_ly, new_lx, 3));
            for c in 0..3 {
                let slice = img_stack.slice(s![0, .., .., c]).to_owned();
                let resized = transforms::resize_image_2d(&slice, new_ly, new_lx);
                img_resized.slice_mut(s![0, .., .., c]).assign(&resized);
            }
            img_stack = img_resized;
        }

        // Run network
        let (yf, styles) = core::run_net_with_progress(
            &self.net,
            &img_stack,
            params.batch_size,
            params.augment,
            params.tile_overlap,
            params.bsize,
            params.progress.as_ref(),
        )?;

        // Extract dP and cellprob from network output
        // yf is (1, Ly_scaled, Lx_scaled, nout), nout=3: [dY, dX, cellprob]
        let (_, ly_s, lx_s, nout) = yf.dim();

        let mut dp = Array3::<f32>::zeros((2, ly_s, lx_s));
        let mut cellprob = Array2::<f32>::zeros((ly_s, lx_s));

        for yi in 0..ly_s {
            for xi in 0..lx_s {
                dp[[0, yi, xi]] = yf[[0, yi, xi, 0]]; // dY
                dp[[1, yi, xi]] = yf[[0, yi, xi, 1]]; // dX
                cellprob[[yi, xi]] = yf[[0, yi, xi, nout - 1]]; // cellprob
            }
        }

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
            (dp.clone(), cellprob.clone())
        };

        // Compute masks. Python's default resample=True runs dynamics at
        // original size; --no_resample computes masks at network scale.
        let niter = auto_niter(params.niter, rescale);

        let masks = if params.compute_masks {
            let candle_device = self.device.to_candle();
            let masks = if params.resample {
                let result = dynamics::compute_masks_with_final_pixels_gpu(
                    &dp_out,
                    &cellprob_out,
                    niter,
                    params.cellprob_threshold,
                    params.flow_threshold,
                    params.min_size,
                    params.max_size_fraction,
                    &candle_device,
                )?;
                result.masks
            } else {
                let result = dynamics::compute_masks_with_final_pixels_gpu(
                    &dp,
                    &cellprob,
                    niter,
                    params.cellprob_threshold,
                    params.flow_threshold,
                    params.min_size,
                    params.max_size_fraction,
                    &candle_device,
                )?;
                if (rescale - 1.0).abs() > 1e-4 {
                    resample_masks(&result.masks, ly, lx)
                } else {
                    result.masks
                }
            };
            utils::fill_holes_and_remove_small_masks(&masks, params.min_size).into_dyn()
        } else {
            ArrayD::<i32>::zeros(IxDyn(&[0]))
        };

        let flow_rgb = dx_to_circ(&dp_out);

        Ok(EvalOutput {
            masks,
            flows: dp_out.into_dyn(),
            flow_rgb: flow_rgb.into_dyn(),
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
        let rescale = image_scaling(params.diameter);

        // Convert and preprocess all images
        let mut preprocessed: Vec<ndarray::Array3<f32>> = Vec::with_capacity(n_imgs);
        let mut ly = 0usize;
        let mut lx = 0usize;
        for img in imgs {
            let mut img_conv = transforms::convert_image(img, params.channel_axis, None, false)?;
            if ly == 0 {
                ly = img_conv.shape()[0];
                lx = img_conv.shape()[1];
            } else if img_conv.shape()[0] != ly || img_conv.shape()[1] != lx {
                return Err(CellposeError::Shape(
                    "eval_batch requires all images to have the same height and width".into(),
                ));
            }
            if should_apply_normalization(&norm_params) {
                img_conv = transforms::normalize_img(&img_conv, &norm_params)?;
            }
            let mut single = ndarray::Array3::<f32>::zeros((3, ly, lx));
            for yi in 0..ly {
                for xi in 0..lx {
                    for c in 0..3 {
                        single[[c, yi, xi]] = img_conv[IxDyn(&[yi, xi, c])];
                    }
                }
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

        // Create internal tiles for each image and collect them all. Match
        // Python core.run_net by padding before tiling and cropping after
        // averaging tile outputs.
        struct ImageTiling {
            ysub: Vec<[usize; 2]>,
            xsub: Vec<[usize; 2]>,
            tile_ly: usize,
            tile_lx: usize,
            ntiles: usize,
            ny: usize,
            nx: usize,
            ypad1: usize,
            xpad1: usize,
        }

        let mut all_tiles: Vec<f32> = Vec::new();
        let mut image_tilings: Vec<ImageTiling> = Vec::with_capacity(n_imgs);
        let mut tile_h = 0usize;
        let mut tile_w = 0usize;

        for img in &preprocessed {
            let (nchan, img_ly, img_lx) = img.dim();
            let (ypad1, ypad2, xpad1, xpad2) =
                transforms::get_pad_yx(img_ly, img_lx, 16, 1, Some([bsize, bsize]));
            let mut padded = ndarray::Array3::<f32>::zeros((
                nchan,
                img_ly + ypad1 + ypad2,
                img_lx + xpad1 + xpad2,
            ));
            padded
                .slice_mut(s![.., ypad1..ypad1 + img_ly, xpad1..xpad1 + img_lx])
                .assign(img);

            let tiles = transforms::make_tiles(&padded, bsize, params.augment, params.tile_overlap);
            let (ny, nx, nchan, th, tw) = tiles.img.dim();
            tile_h = th;
            tile_w = tw;
            let ntiles = ny * nx;
            let flat = tiles
                .img
                .into_shape_with_order((ntiles, nchan, th, tw))
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            all_tiles.extend(flat.iter());
            image_tilings.push(ImageTiling {
                ysub: tiles.ysub,
                xsub: tiles.xsub,
                tile_ly: tiles.ly,
                tile_lx: tiles.lx,
                ntiles,
                ny,
                nx,
                ypad1,
                xpad1,
            });
        }

        let total_tiles = all_tiles.len() / (3 * tile_h * tile_w);

        // Batched forward pass — all tiles from all images in one go
        let mut batch_tensor =
            candle_core::Tensor::from_vec(all_tiles, (total_tiles, 3, tile_h, tile_w), device)
                .map_err(|e| CellposeError::Model(e.to_string()))?;

        if model_dtype != candle_core::DType::F32 {
            batch_tensor = batch_tensor
                .to_dtype(model_dtype)
                .map_err(|e| CellposeError::Model(e.to_string()))?;
        }

        let (pred, _style) = self
            .net
            .forward(&batch_tensor)
            .map_err(|e| CellposeError::Inference(e.to_string()))?;

        let pred_f32 = if model_dtype != candle_core::DType::F32 {
            pred.to_dtype(candle_core::DType::F32)
                .map_err(|e| CellposeError::Model(e.to_string()))?
        } else {
            pred
        };

        let pred_data: Vec<f32> = pred_f32
            .flatten_all()
            .map_err(|e| CellposeError::Model(e.to_string()))?
            .to_vec1()
            .map_err(|e| CellposeError::Model(e.to_string()))?;
        let pred_arr =
            ndarray::Array4::from_shape_vec((total_tiles, nout, tile_h, tile_w), pred_data)
                .map_err(|e| CellposeError::Shape(e.to_string()))?;

        // Scatter tile outputs back per image and average_tiles
        let niter = auto_niter(params.niter, rescale);
        let candle_device = self.device.to_candle();

        let mut tile_offset = 0usize;
        let mut per_image: Vec<(Array3<f32>, Array2<f32>, Option<Array2<i32>>)> =
            Vec::with_capacity(n_imgs);

        for tiling in &image_tilings {
            let nt = tiling.ntiles;
            // Extract this image's tile outputs
            let mut tile_outputs = pred_arr
                .slice(s![tile_offset..tile_offset + nt, .., .., ..])
                .to_owned();
            tile_offset += nt;

            if params.augment {
                let mut augmented = tile_outputs
                    .into_shape_with_order((tiling.ny, tiling.nx, nout, tile_h, tile_w))
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
                transforms::unaugment_tiles(&mut augmented);
                tile_outputs = augmented
                    .into_shape_with_order((nt, nout, tile_h, tile_w))
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
            }

            // Average tiles back to image size
            let yf = transforms::average_tiles(
                &tile_outputs,
                &tiling.ysub,
                &tiling.xsub,
                tiling.tile_ly,
                tiling.tile_lx,
            );

            // Extract dp and cellprob (crop away Python-style pre-padding)
            let mut dp = Array3::<f32>::zeros((2, ly_s, lx_s));
            let mut cellprob = Array2::<f32>::zeros((ly_s, lx_s));
            for yi in 0..ly_s {
                for xi in 0..lx_s {
                    let py = tiling.ypad1 + yi;
                    let px = tiling.xpad1 + xi;
                    dp[[0, yi, xi]] = yf[[0, py, px]];
                    dp[[1, yi, xi]] = yf[[1, py, px]];
                    cellprob[[yi, xi]] = yf[[nout - 1, py, px]];
                }
            }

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
                (dp.clone(), cellprob.clone())
            };

            let masks = if params.compute_masks {
                if params.resample {
                    let result = dynamics::compute_masks_with_final_pixels_gpu(
                        &dp_out,
                        &cellprob_out,
                        niter,
                        params.cellprob_threshold,
                        params.flow_threshold,
                        params.min_size,
                        params.max_size_fraction,
                        &candle_device,
                    )?;
                    Some(result.masks)
                } else {
                    let result = dynamics::compute_masks_with_final_pixels_gpu(
                        &dp,
                        &cellprob,
                        niter,
                        params.cellprob_threshold,
                        params.flow_threshold,
                        params.min_size,
                        params.max_size_fraction,
                        &candle_device,
                    )?;
                    if (rescale - 1.0).abs() > 1e-4 {
                        Some(resample_masks(&result.masks, ly, lx))
                    } else {
                        Some(result.masks)
                    }
                }
            } else {
                None
            };
            per_image.push((dp_out, cellprob_out, masks));
        }

        // Post-process in parallel
        let results: Vec<Result<EvalOutput>> = per_image
            .into_par_iter()
            .map(|(dp_out, cellprob_out, masks)| {
                let masks = if let Some(masks) = masks {
                    utils::fill_holes_and_remove_small_masks(&masks, params.min_size).into_dyn()
                } else {
                    ArrayD::<i32>::zeros(IxDyn(&[0]))
                };

                Ok(EvalOutput {
                    masks,
                    flow_rgb: dx_to_circ(&dp_out).into_dyn(),
                    flows: dp_out.into_dyn(),
                    cellprob: cellprob_out.into_dyn(),
                    styles: ndarray::Array2::zeros((1, 256)),
                })
            })
            .collect();

        results.into_iter().collect()
    }

    /// Run segmentation on a 3D z-stack.
    ///
    /// This mirrors Python Cellpose's `stitch_threshold > 0` path when
    /// `do_3D=False`: run the 2D network independently on each z-plane, then
    /// stitch 2D masks across planes.
    pub fn eval_stitch_stack(&self, img: &ArrayD<f32>, params: &EvalParams) -> Result<EvalOutput> {
        let mut img_conv =
            transforms::convert_image(img, params.channel_axis, params.z_axis, true)?;
        let shape = img_conv.shape();
        let (lz, ly, lx) = (shape[0], shape[1], shape[2]);

        let norm_params = params.normalize_params.clone().unwrap_or_default();
        if should_apply_normalization(&norm_params) {
            img_conv = transforms::normalize_img(&img_conv, &norm_params)?;
        }

        let rescale = image_scaling(params.diameter);
        let (ly_s, lx_s) = if (rescale - 1.0).abs() > 1e-4 {
            (
                ((ly as f32) * rescale).round() as usize,
                ((lx as f32) * rescale).round() as usize,
            )
        } else {
            (ly, lx)
        };

        let mut img_stack = Array4::<f32>::zeros((lz, ly_s, lx_s, 3));
        for z in 0..lz {
            for c in 0..3 {
                let mut plane = Array2::<f32>::zeros((ly, lx));
                for yi in 0..ly {
                    for xi in 0..lx {
                        plane[[yi, xi]] = img_conv[IxDyn(&[z, yi, xi, c])];
                    }
                }
                let plane = if (rescale - 1.0).abs() > 1e-4 {
                    transforms::resize_image_2d(&plane, ly_s, lx_s)
                } else {
                    plane
                };
                img_stack.slice_mut(s![z, .., .., c]).assign(&plane);
            }
        }

        let (yf, styles) = core::run_net_with_progress(
            &self.net,
            &img_stack,
            params.batch_size,
            params.augment,
            params.tile_overlap,
            params.bsize,
            params.progress.as_ref(),
        )?;

        let (_, _, _, nout) = yf.dim();
        let mut dp = ndarray::Array4::<f32>::zeros((2, lz, ly_s, lx_s));
        let mut cellprob = Array3::<f32>::zeros((lz, ly_s, lx_s));
        for z in 0..lz {
            for yi in 0..ly_s {
                for xi in 0..lx_s {
                    dp[[0, z, yi, xi]] = yf[[z, yi, xi, 0]];
                    dp[[1, z, yi, xi]] = yf[[z, yi, xi, 1]];
                    cellprob[[z, yi, xi]] = yf[[z, yi, xi, nout - 1]];
                }
            }
        }

        let (dp_out, cellprob_out) = if (rescale - 1.0).abs() > 1e-4 {
            let mut dp_resized = ndarray::Array4::<f32>::zeros((2, lz, ly, lx));
            for c in 0..2 {
                for z in 0..lz {
                    let slice = dp.slice(s![c, z, .., ..]).to_owned();
                    let resized = transforms::resize_image_2d(&slice, ly, lx);
                    dp_resized.slice_mut(s![c, z, .., ..]).assign(&resized);
                }
            }
            let mut cp_resized = Array3::<f32>::zeros((lz, ly, lx));
            for z in 0..lz {
                let slice = cellprob.slice(s![z, .., ..]).to_owned();
                let resized = transforms::resize_image_2d(&slice, ly, lx);
                cp_resized.slice_mut(s![z, .., ..]).assign(&resized);
            }
            (dp_resized, cp_resized)
        } else {
            (dp.clone(), cellprob.clone())
        };

        let niter = auto_niter(params.niter, rescale);
        let masks = if params.compute_masks {
            let (mask_dp, mask_cellprob, mask_ly, mask_lx) = if params.resample {
                (&dp_out, &cellprob_out, ly, lx)
            } else {
                (&dp, &cellprob, ly_s, lx_s)
            };

            let mut masks_3d = ndarray::Array3::<i32>::zeros((lz, mask_ly, mask_lx));
            for z in 0..lz {
                let dp_slice =
                    Array3::<f32>::from_shape_fn((2, mask_ly, mask_lx), |(c, yi, xi)| {
                        mask_dp[[c, z, yi, xi]]
                    });
                let cp_slice = mask_cellprob.slice(s![z, .., ..]).to_owned();
                let result = dynamics::compute_masks_with_final_pixels(
                    &dp_slice,
                    &cp_slice,
                    niter,
                    params.cellprob_threshold,
                    params.flow_threshold,
                    -1,
                    params.max_size_fraction,
                )?;
                masks_3d.slice_mut(s![z, .., ..]).assign(&result.masks);
            }
            let stitched = utils::stitch_3d(&masks_3d, params.stitch_threshold);
            let stitched = utils::fill_holes_and_remove_small_masks_3d(&stitched, params.min_size);
            if !params.resample && (rescale - 1.0).abs() > 1e-4 {
                resample_masks_3d(&stitched, ly, lx).into_dyn()
            } else {
                stitched.into_dyn()
            }
        } else {
            ArrayD::<i32>::zeros(IxDyn(&[0]))
        };

        let flow_rgb = dx_to_circ_stack(&dp_out);

        Ok(EvalOutput {
            masks,
            flows: dp_out.into_dyn(),
            flow_rgb: flow_rgb.into_dyn(),
            cellprob: cellprob_out.into_dyn(),
            styles,
        })
    }

    /// Run segmentation on a 3D z-stack.
    pub fn eval_3d(&self, img: &ArrayD<f32>, params: &EvalParams) -> Result<EvalOutput> {
        // Convert to Python's core/run_3D shape: (Lz, Ly, Lx, nchan).
        let mut img_conv =
            transforms::convert_image(img, params.channel_axis, params.z_axis, true)?;
        let shape = img_conv.shape();
        let (lz, ly, lx) = (shape[0], shape[1], shape[2]);

        let norm_params = params.normalize_params.clone().unwrap_or_default();
        if should_apply_normalization(&norm_params) {
            img_conv = transforms::normalize_img(&img_conv, &norm_params)?;
        }

        let rescale = image_scaling(params.diameter);
        let anisotropy = params.anisotropy.unwrap_or(1.0);
        let ly_s = if (rescale - 1.0).abs() > 1e-4 {
            ((ly as f32) * rescale).round().max(1.0) as usize
        } else {
            ly
        };
        let lx_s = if (rescale - 1.0).abs() > 1e-4 {
            ((lx as f32) * rescale).round().max(1.0) as usize
        } else {
            lx
        };
        let lz_s = if (anisotropy - 1.0).abs() > 1e-4 || (rescale - 1.0).abs() > 1e-4 {
            ((lz as f32) * anisotropy * rescale).round().max(1.0) as usize
        } else {
            lz
        };

        let mut img_stack = Array4::<f32>::zeros((lz, ly, lx, 3));
        for z in 0..lz {
            for yi in 0..ly {
                for xi in 0..lx {
                    for c in 0..3 {
                        img_stack[[z, yi, xi, c]] = img_conv[IxDyn(&[z, yi, xi, c])];
                    }
                }
            }
        }
        if ly_s != ly || lx_s != lx {
            img_stack = resize_stack_xy_channel_last(&img_stack, ly_s, lx_s);
        }
        if lz_s != lz {
            img_stack = resize_stack_z_channel_last(&img_stack, lz_s);
        }

        // Run 3D inference
        let (yf, styles) = core::run_3d_with_progress(
            &self.net,
            &img_stack,
            params.batch_size,
            params.augment,
            params.tile_overlap,
            params.bsize,
            params.progress.as_ref(),
        )?;

        // yf is (Lz, Ly, Lx, 4) with [dZ, dY, dX, cellprob]
        let mut dp = ndarray::Array4::<f32>::zeros((3, lz_s, ly_s, lx_s));
        let mut cellprob = Array3::<f32>::zeros((lz_s, ly_s, lx_s));

        for z in 0..lz_s {
            for yi in 0..ly_s {
                for xi in 0..lx_s {
                    dp[[0, z, yi, xi]] = yf[[z, yi, xi, 0]]; // dZ
                    dp[[1, z, yi, xi]] = yf[[z, yi, xi, 1]]; // dY
                    dp[[2, z, yi, xi]] = yf[[z, yi, xi, 2]]; // dX
                    cellprob[[z, yi, xi]] = yf[[z, yi, xi, 3]];
                }
            }
        }

        if let Some(sigma) = params.flow3d_smooth {
            if sigma.iter().any(|v| *v > 0.0) {
                dp = gaussian_smooth_flows_3d(&dp, sigma);
            }
        }

        let (dp_for_masks, cellprob_for_masks) =
            if params.resample && (lz_s != lz || ly_s != ly || lx_s != lx) {
                (
                    resize_flows_3d_to_shape(&dp, lz, ly, lx),
                    resize_cellprob_3d_to_shape(&cellprob, lz, ly, lx),
                )
            } else {
                (dp.clone(), cellprob.clone())
            };
        let (mask_lz, mask_ly, mask_lx) = cellprob_for_masks.dim();

        // For 3D: compute masks per-slice and stitch, or use full 3D dynamics
        let masks = if params.compute_masks {
            if params.stitch_threshold > 0.0 {
                // 2D per-slice + stitch
                let mut masks_3d = ndarray::Array3::<i32>::zeros((mask_lz, mask_ly, mask_lx));
                for z in 0..mask_lz {
                    let dp_slice =
                        Array3::<f32>::from_shape_fn((2, mask_ly, mask_lx), |(c, yi, xi)| {
                            dp_for_masks[[c + 1, z, yi, xi]] // dY, dX
                        });
                    let cp_slice = cellprob_for_masks.slice(s![z, .., ..]).to_owned();
                    let niter = auto_niter(params.niter, rescale);
                    let result = dynamics::compute_masks_with_final_pixels(
                        &dp_slice,
                        &cp_slice,
                        niter,
                        params.cellprob_threshold,
                        params.flow_threshold,
                        -1,
                        params.max_size_fraction,
                    )?;
                    masks_3d.slice_mut(s![z, .., ..]).assign(&result.masks);
                }
                let masks_3d = utils::stitch_3d(&masks_3d, params.stitch_threshold);
                let masks_3d =
                    utils::fill_holes_and_remove_small_masks_3d(&masks_3d, params.min_size);
                if !params.resample && (mask_lz != lz || mask_ly != ly || mask_lx != lx) {
                    resize_masks_3d_to_shape(&masks_3d, lz, ly, lx).into_dyn()
                } else {
                    masks_3d.into_dyn()
                }
            } else {
                let niter = auto_niter(params.niter, rescale);
                let result = dynamics::compute_masks_3d(
                    &dp_for_masks,
                    &cellprob_for_masks,
                    niter,
                    params.cellprob_threshold,
                    params.min_size,
                    params.max_size_fraction,
                )?;
                if !params.resample && (mask_lz != lz || mask_ly != ly || mask_lx != lx) {
                    resize_masks_3d_to_shape(&result.masks, lz, ly, lx).into_dyn()
                } else {
                    result.masks.into_dyn()
                }
            }
        } else {
            ArrayD::<i32>::zeros(IxDyn(&[0]))
        };

        let (dp_out, cellprob_out) = if params.resample {
            (dp_for_masks, cellprob_for_masks)
        } else {
            (dp, cellprob)
        };
        let flow_rgb = dx_to_circ_stack(&dp_out.slice(s![1..3, .., .., ..]).to_owned());

        Ok(EvalOutput {
            masks,
            flows: dp_out.into_dyn(),
            flow_rgb: flow_rgb.into_dyn(),
            cellprob: cellprob_out.into_dyn(),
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
    /// Run dynamics at original image size after network rescaling (Python `resample`).
    pub resample: bool,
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
    /// 3D Z/YX sampling ratio used by Python `anisotropy`.
    pub anisotropy: Option<f32>,
    /// Optional 3D flow smoothing sigma in Z/Y/X order (Python `flow3D_smooth`).
    pub flow3d_smooth: Option<[f32; 3]>,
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
            resample: true,
            flow_threshold: 0.4,
            cellprob_threshold: 0.0,
            min_size: 15,
            max_size_fraction: 0.4,
            niter: None,
            compute_masks: true,
            normalize_params: None,
            channel_axis: None,
            z_axis: None,
            anisotropy: None,
            flow3d_smooth: None,
            stitch_threshold: 0.0,
            progress: None,
        }
    }
}

fn image_scaling(diameter: Option<f32>) -> f32 {
    match diameter {
        Some(d) if d > 0.0 => 30.0 / d,
        _ => 1.0,
    }
}

fn auto_niter(niter: Option<usize>, image_scaling: f32) -> usize {
    match niter {
        Some(n) if n > 0 => n,
        _ => (200.0 / image_scaling.max(f32::EPSILON)) as usize,
    }
}

fn should_apply_normalization(params: &NormalizeParams) -> bool {
    params.normalize
}

/// Approximate Cellpose `plot.dx_to_circ`: encode dY/dX direction as HSV RGB.
fn dx_to_circ(dp: &Array3<f32>) -> Array3<u8> {
    let (_, h, w) = dp.dim();
    let mut out = Array3::<u8>::zeros((h, w, 3));
    for y in 0..h {
        for x in 0..w {
            let dy = dp[[0, y, x]];
            let dx = dp[[1, y, x]];
            let mag = (dy * dy + dx * dx).sqrt().min(1.0);
            let hue = (dy.atan2(dx) + std::f32::consts::PI) / (2.0 * std::f32::consts::PI);
            let (r, g, b) = hsv_to_rgb(hue, mag, mag);
            out[[y, x, 0]] = (r * 255.0).round() as u8;
            out[[y, x, 1]] = (g * 255.0).round() as u8;
            out[[y, x, 2]] = (b * 255.0).round() as u8;
        }
    }
    out
}

fn dx_to_circ_stack(dp: &Array4<f32>) -> Array4<u8> {
    let (_, lz, h, w) = dp.dim();
    let mut out = Array4::<u8>::zeros((lz, h, w, 3));
    for z in 0..lz {
        let rgb = dx_to_circ(&dp.slice(s![.., z, .., ..]).to_owned());
        out.slice_mut(s![z, .., .., ..]).assign(&rgb);
    }
    out
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    if s <= 0.0 {
        return (v, v, v);
    }
    let h = (h.fract() * 6.0).max(0.0);
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

fn gaussian_smooth_flows_3d(dp: &Array4<f32>, sigma_zyx: [f32; 3]) -> Array4<f32> {
    let mut out = dp.clone();
    for axis in 1..=3 {
        let sigma = sigma_zyx[axis - 1];
        if sigma > 0.0 {
            out = gaussian_smooth_axis4(&out, axis, sigma);
        }
    }
    out
}

fn gaussian_smooth_axis4(arr: &Array4<f32>, axis: usize, sigma: f32) -> Array4<f32> {
    let radius = (sigma * 3.0).ceil() as isize;
    if radius <= 0 {
        return arr.clone();
    }
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0f32;
    for k in -radius..=radius {
        let v = (-(k * k) as f32 / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        sum += v;
    }
    for v in &mut kernel {
        *v /= sum;
    }

    let (cmax, zmax, ymax, xmax) = arr.dim();
    let mut out = Array4::<f32>::zeros(arr.dim());
    for c in 0..cmax {
        for z in 0..zmax {
            for y in 0..ymax {
                for x in 0..xmax {
                    let mut acc = 0.0;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let offset = ki as isize - radius;
                        let (zz, yy, xx) = match axis {
                            1 => (clamp_index(z as isize + offset, zmax), y, x),
                            2 => (z, clamp_index(y as isize + offset, ymax), x),
                            3 => (z, y, clamp_index(x as isize + offset, xmax)),
                            _ => (z, y, x),
                        };
                        acc += arr[[c, zz, yy, xx]] * kv;
                    }
                    out[[c, z, y, x]] = acc;
                }
            }
        }
    }
    out
}

fn clamp_index(idx: isize, len: usize) -> usize {
    idx.clamp(0, len.saturating_sub(1) as isize) as usize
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

fn resample_masks_3d(
    masks: &ndarray::Array3<i32>,
    new_h: usize,
    new_w: usize,
) -> ndarray::Array3<i32> {
    let (lz, _, _) = masks.dim();
    let mut out = ndarray::Array3::<i32>::zeros((lz, new_h, new_w));
    for z in 0..lz {
        let resized = resample_masks(&masks.slice(s![z, .., ..]).to_owned(), new_h, new_w);
        out.slice_mut(s![z, .., ..]).assign(&resized);
    }
    out
}

fn resize_stack_xy_channel_last(img: &Array4<f32>, new_h: usize, new_w: usize) -> Array4<f32> {
    let (lz, _, _, nchan) = img.dim();
    let mut out = Array4::<f32>::zeros((lz, new_h, new_w, nchan));
    for z in 0..lz {
        for c in 0..nchan {
            let resized =
                transforms::resize_image_2d(&img.slice(s![z, .., .., c]).to_owned(), new_h, new_w);
            out.slice_mut(s![z, .., .., c]).assign(&resized);
        }
    }
    out
}

fn resize_stack_z_channel_last(img: &Array4<f32>, new_z: usize) -> Array4<f32> {
    let (lz, ly, lx, nchan) = img.dim();
    let mut out = Array4::<f32>::zeros((new_z, ly, lx, nchan));
    for z in 0..new_z {
        let src = if new_z == 1 {
            0.0
        } else {
            z as f32 * (lz.saturating_sub(1)) as f32 / (new_z.saturating_sub(1)) as f32
        };
        let z0 = src.floor() as usize;
        let z1 = (z0 + 1).min(lz - 1);
        let t = src - z0 as f32;
        for yi in 0..ly {
            for xi in 0..lx {
                for c in 0..nchan {
                    out[[z, yi, xi, c]] =
                        img[[z0, yi, xi, c]] * (1.0 - t) + img[[z1, yi, xi, c]] * t;
                }
            }
        }
    }
    out
}

fn resize_flows_3d_to_shape(
    dp: &Array4<f32>,
    new_z: usize,
    new_h: usize,
    new_w: usize,
) -> Array4<f32> {
    let (nflow, lz, _, _) = dp.dim();
    let mut xy = Array4::<f32>::zeros((nflow, lz, new_h, new_w));
    for c in 0..nflow {
        for z in 0..lz {
            let resized =
                transforms::resize_image_2d(&dp.slice(s![c, z, .., ..]).to_owned(), new_h, new_w);
            xy.slice_mut(s![c, z, .., ..]).assign(&resized);
        }
    }
    resize_array4_axis1(&xy, new_z)
}

fn resize_cellprob_3d_to_shape(
    cellprob: &Array3<f32>,
    new_z: usize,
    new_h: usize,
    new_w: usize,
) -> Array3<f32> {
    let (lz, _, _) = cellprob.dim();
    let mut xy = Array3::<f32>::zeros((lz, new_h, new_w));
    for z in 0..lz {
        let resized =
            transforms::resize_image_2d(&cellprob.slice(s![z, .., ..]).to_owned(), new_h, new_w);
        xy.slice_mut(s![z, .., ..]).assign(&resized);
    }
    resize_array3_axis0(&xy, new_z)
}

fn resize_masks_3d_to_shape(
    masks: &ndarray::Array3<i32>,
    new_z: usize,
    new_h: usize,
    new_w: usize,
) -> ndarray::Array3<i32> {
    let xy = resample_masks_3d(masks, new_h, new_w);
    let (lz, _, _) = xy.dim();
    let mut out = ndarray::Array3::<i32>::zeros((new_z, new_h, new_w));
    for z in 0..new_z {
        let src_z = if new_z == 1 {
            0
        } else {
            ((z as f32 * (lz.saturating_sub(1)) as f32 / (new_z.saturating_sub(1)) as f32).round()
                as usize)
                .min(lz - 1)
        };
        out.slice_mut(s![z, .., ..])
            .assign(&xy.slice(s![src_z, .., ..]));
    }
    out
}

fn resize_array4_axis1(arr: &Array4<f32>, new_axis1: usize) -> Array4<f32> {
    let (cmax, old, h, w) = arr.dim();
    let mut out = Array4::<f32>::zeros((cmax, new_axis1, h, w));
    for z in 0..new_axis1 {
        let src = if new_axis1 == 1 {
            0.0
        } else {
            z as f32 * (old.saturating_sub(1)) as f32 / (new_axis1.saturating_sub(1)) as f32
        };
        let z0 = src.floor() as usize;
        let z1 = (z0 + 1).min(old - 1);
        let t = src - z0 as f32;
        for c in 0..cmax {
            for y in 0..h {
                for x in 0..w {
                    out[[c, z, y, x]] = arr[[c, z0, y, x]] * (1.0 - t) + arr[[c, z1, y, x]] * t;
                }
            }
        }
    }
    out
}

fn resize_array3_axis0(arr: &Array3<f32>, new_axis0: usize) -> Array3<f32> {
    let (old, h, w) = arr.dim();
    let mut out = Array3::<f32>::zeros((new_axis0, h, w));
    for z in 0..new_axis0 {
        let src = if new_axis0 == 1 {
            0.0
        } else {
            z as f32 * (old.saturating_sub(1)) as f32 / (new_axis0.saturating_sub(1)) as f32
        };
        let z0 = src.floor() as usize;
        let z1 = (z0 + 1).min(old - 1);
        let t = src - z0 as f32;
        for y in 0..h {
            for x in 0..w {
                out[[z, y, x]] = arr[[z0, y, x]] * (1.0 - t) + arr[[z1, y, x]] * t;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{as_python_eval_batch, auto_niter, image_scaling, EvalOutput, PythonEvalFlow};
    use ndarray::{Array2, ArrayD, IxDyn};

    #[test]
    fn diameter_uses_cellpose_training_diameter() {
        assert!((image_scaling(Some(15.0)) - 2.0).abs() < 1e-6);
        assert!((image_scaling(Some(60.0)) - 0.5).abs() < 1e-6);
        assert_eq!(image_scaling(Some(0.0)), 1.0);
        assert_eq!(image_scaling(None), 1.0);
    }

    #[test]
    fn auto_niter_matches_python_scaling() {
        assert_eq!(auto_niter(None, 2.0), 100);
        assert_eq!(auto_niter(Some(0), 0.5), 400);
        assert_eq!(auto_niter(Some(123), 2.0), 123);
    }

    #[test]
    fn eval_output_exposes_python_return_grouping() {
        let output = EvalOutput {
            masks: ArrayD::zeros(IxDyn(&[4, 5])),
            flows: ArrayD::zeros(IxDyn(&[2, 4, 5])),
            flow_rgb: ArrayD::zeros(IxDyn(&[4, 5, 3])),
            cellprob: ArrayD::zeros(IxDyn(&[4, 5])),
            styles: Array2::zeros((1, 256)),
        };

        let (masks, flows, styles) = output.as_python_eval();
        assert_eq!(masks.shape(), &[4, 5]);
        assert_eq!(flows.flow_rgb.shape(), &[4, 5, 3]);
        assert_eq!(flows.d_p.shape(), &[2, 4, 5]);
        assert_eq!(flows.cellprob.shape(), &[4, 5]);
        assert_eq!(styles.shape(), &[1, 256]);

        let flow_list = flows.as_python_list();
        assert!(matches!(flow_list[0], PythonEvalFlow::FlowRgb(_)));
        assert!(matches!(flow_list[1], PythonEvalFlow::Dp(_)));
        assert!(matches!(flow_list[2], PythonEvalFlow::Cellprob(_)));
    }

    #[test]
    fn eval_batch_exposes_python_list_input_grouping() {
        let outputs = vec![
            EvalOutput {
                masks: ArrayD::zeros(IxDyn(&[4, 5])),
                flows: ArrayD::zeros(IxDyn(&[2, 4, 5])),
                flow_rgb: ArrayD::zeros(IxDyn(&[4, 5, 3])),
                cellprob: ArrayD::zeros(IxDyn(&[4, 5])),
                styles: Array2::zeros((1, 256)),
            },
            EvalOutput {
                masks: ArrayD::zeros(IxDyn(&[6, 7])),
                flows: ArrayD::zeros(IxDyn(&[2, 6, 7])),
                flow_rgb: ArrayD::zeros(IxDyn(&[6, 7, 3])),
                cellprob: ArrayD::zeros(IxDyn(&[6, 7])),
                styles: Array2::zeros((1, 256)),
            },
        ];

        let batch = as_python_eval_batch(&outputs);
        assert_eq!(batch.masks.len(), 2);
        assert_eq!(batch.flows.len(), 2);
        assert_eq!(batch.styles.len(), 2);
        assert_eq!(batch.masks[1].shape(), &[6, 7]);
        assert_eq!(batch.flows[1].d_p.shape(), &[2, 6, 7]);
    }
}
