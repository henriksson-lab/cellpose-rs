//! Device management and tiled network execution.
//!
//! Port of cellpose/core.py — orchestrates running the ViT-SAM network
//! over tiled images and combining results.

use candle_core::{DType, Tensor};
use ndarray::{s, Array4};

use std::sync::Arc;

use crate::error::{CellposeError, Result};
use crate::network::Transformer;
use crate::transforms;

/// Progress callback: receives (tiles_completed, total_tiles).
pub type ProgressFn = Arc<dyn Fn(usize, usize) + Send + Sync>;

/// Device selection for compute operations.
#[derive(Clone, Debug, PartialEq)]
pub enum Device {
    Cpu,
    Cuda(usize),
    Metal,
}

impl Default for Device {
    fn default() -> Self {
        Device::Cpu
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Cpu => write!(f, "CPU"),
            Device::Cuda(ordinal) => write!(f, "CUDA:{}", ordinal),
            Device::Metal => write!(f, "Metal"),
        }
    }
}

impl Device {
    /// Convert to a candle Device.
    pub fn to_candle(&self) -> candle_core::Device {
        match self {
            Device::Cpu => candle_core::Device::Cpu,
            Device::Cuda(ordinal) => {
                candle_core::Device::cuda_if_available(*ordinal).unwrap_or(candle_core::Device::Cpu)
            }
            Device::Metal => {
                candle_core::Device::new_metal(0).unwrap_or(candle_core::Device::Cpu)
            }
        }
    }

    /// Auto-detect the best available device.
    pub fn auto() -> Self {
        if Self::cuda_is_available() {
            Device::Cuda(0)
        } else if Self::metal_is_available() {
            Device::Metal
        } else {
            Device::Cpu
        }
    }

    /// Check if CUDA is available (compiled with `cuda` feature and device is present).
    pub fn cuda_is_available() -> bool {
        candle_core::utils::cuda_is_available()
    }

    /// Check if Metal is available (compiled with `metal` feature on macOS).
    pub fn metal_is_available() -> bool {
        candle_core::utils::metal_is_available()
    }
}

/// Run the network on a stack of 2D images with tiling.
///
/// # Arguments
/// * `net` - The Cellpose-SAM transformer
/// * `imgi` - Input images, shape (Lz, nchan, Ly, Lx)
/// * `batch_size` - Number of tiles to process simultaneously
/// * `augment` - Whether to use test-time augmentation (flipped tiles)
/// * `tile_overlap` - Fraction of overlap between tiles (default 0.1)
/// * `bsize` - Tile size in pixels (default 224)
///
/// # Returns
/// * `(yf, styles)` where yf is (Lz, nout, Ly, Lx) and styles is (Lz, 256)
pub fn run_net(
    net: &Transformer,
    imgi: &Array4<f32>,  // (Lz, nchan, Ly, Lx)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    run_net_with_progress(net, imgi, batch_size, augment, tile_overlap, bsize, None)
}

/// Like `run_net`, but with an optional progress callback.
/// The callback receives (tiles_completed_so_far, total_tiles_across_all_slices).
pub fn run_net_with_progress(
    net: &Transformer,
    imgi: &Array4<f32>,  // (Lz, nchan, Ly, Lx)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    progress: Option<&ProgressFn>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    let (lz, _nchan, ly, lx) = imgi.dim();
    let nout = net.config.nout;
    let device = net.device();

    // Pre-compute total tile count for progress reporting
    let total_tiles = {
        let sample = imgi.slice(s![0, .., .., ..]).to_owned();
        let t = transforms::make_tiles(&sample, bsize, augment, tile_overlap);
        let (ny, nx, _, _, _) = t.img.dim();
        ny * nx * lz
    };
    let mut tiles_done: usize = 0;

    let mut yf = Array4::<f32>::zeros((lz, nout, ly, lx));
    let mut styles = ndarray::Array2::<f32>::zeros((lz, 256));

    for z in 0..lz {
        let img_slice = imgi.slice(s![z, .., .., ..]).to_owned(); // (nchan, Ly, Lx)

        // Create tiles
        let tiles = transforms::make_tiles(&img_slice, bsize, augment, tile_overlap);

        // Flatten tiles for batching: collect all tiles into (ntiles, nchan, bsize_y, bsize_x)
        let (ny, nx, nchan, tile_h, tile_w) = tiles.img.dim();
        let ntiles = ny * nx;

        // If augmenting, unflip tiles after inference
        let mut tiles_img = tiles.img.clone();
        if augment {
            transforms::unaugment_tiles(&mut tiles_img);
        }

        // Reshape to (ntiles, nchan, tile_h, tile_w) for batching
        let flat_tiles = tiles_img
            .into_shape_with_order((ntiles, nchan, tile_h, tile_w))
            .map_err(|e| CellposeError::Shape(e.to_string()))?;

        // Process tiles in batches
        let mut tile_outputs = Array4::<f32>::zeros((ntiles, nout, tile_h, tile_w));
        let mut batch_style = ndarray::Array2::<f32>::zeros((ntiles, 256));

        // Pad tiles to bsize if smaller (needed for pos_embed compatibility)
        let needs_pad = tile_h < bsize || tile_w < bsize;
        let pad_h = bsize.max(tile_h);
        let pad_w = bsize.max(tile_w);

        for batch_start in (0..ntiles).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(ntiles);
            let batch_n = batch_end - batch_start;

            // Detect model dtype from network weights
            let model_dtype = net.w2_dtype();

            // Convert batch to candle tensor, padding to bsize if needed
            let (batch_tensor, net_h, net_w) = if needs_pad {
                let mut padded = ndarray::Array4::<f32>::zeros((batch_n, nchan, pad_h, pad_w));
                for i in 0..batch_n {
                    padded.slice_mut(s![i, .., ..tile_h, ..tile_w])
                        .assign(&flat_tiles.slice(s![batch_start + i, .., .., ..]));
                }
                let vec: Vec<f32> = padded.iter().cloned().collect();
                let t = Tensor::from_vec(vec, (batch_n, nchan, pad_h, pad_w), device)
                    .map_err(|e| CellposeError::Model(e.to_string()))?
                    .to_dtype(model_dtype)
                    .map_err(|e| CellposeError::Model(e.to_string()))?;
                (t, pad_h, pad_w)
            } else {
                let batch_data = flat_tiles
                    .slice(s![batch_start..batch_end, .., .., ..])
                    .to_owned();
                let vec: Vec<f32> = batch_data.iter().cloned().collect();
                let t = Tensor::from_vec(vec, (batch_n, nchan, tile_h, tile_w), device)
                    .map_err(|e| CellposeError::Model(e.to_string()))?
                    .to_dtype(model_dtype)
                    .map_err(|e| CellposeError::Model(e.to_string()))?;
                (t, tile_h, tile_w)
            };

            // Forward pass
            let (pred, style) = net.forward(&batch_tensor)
                .map_err(|e| CellposeError::Inference(e.to_string()))?;

            // Cast back to f32 if model uses fp16, then copy to tile_outputs
            let pred_f32 = if model_dtype != DType::F32 {
                pred.to_dtype(DType::F32).map_err(|e| CellposeError::Model(e.to_string()))?
            } else {
                pred
            };
            let pred_data: Vec<f32> = pred_f32.flatten_all()
                .map_err(|e| CellposeError::Model(e.to_string()))?
                .to_vec1()
                .map_err(|e| CellposeError::Model(e.to_string()))?;
            let pred_arr = ndarray::Array4::from_shape_vec(
                (batch_n, nout, net_h, net_w),
                pred_data,
            ).map_err(|e| CellposeError::Shape(e.to_string()))?;

            if needs_pad {
                tile_outputs
                    .slice_mut(s![batch_start..batch_end, .., .., ..])
                    .assign(&pred_arr.slice(s![.., .., ..tile_h, ..tile_w]));
            } else {
                tile_outputs
                    .slice_mut(s![batch_start..batch_end, .., .., ..])
                    .assign(&pred_arr);
            }

            let style_data: Vec<f32> = style.flatten_all()
                .map_err(|e| CellposeError::Model(e.to_string()))?
                .to_vec1()
                .map_err(|e| CellposeError::Model(e.to_string()))?;
            let style_arr = ndarray::Array2::from_shape_vec(
                (batch_n, 256),
                style_data,
            ).map_err(|e| CellposeError::Shape(e.to_string()))?;
            batch_style
                .slice_mut(s![batch_start..batch_end, ..])
                .assign(&style_arr);

            tiles_done += batch_n;
            if let Some(cb) = &progress {
                cb(tiles_done, total_tiles);
            }
        }

        // Average overlapping tiles back to image size
        let yf_slice = transforms::average_tiles(
            &tile_outputs,
            &tiles.ysub,
            &tiles.xsub,
            tiles.ly,
            tiles.lx,
        );

        // Crop back to original image size (remove padding)
        yf.slice_mut(s![z, .., .., ..])
            .assign(&yf_slice.slice(s![.., ..ly, ..lx]));

        // Average styles across tiles
        let mean_style = batch_style.mean_axis(ndarray::Axis(0))
            .unwrap_or_else(|| ndarray::Array1::zeros(256));
        styles.slice_mut(s![z, ..]).assign(&mean_style);
    }

    Ok((yf, styles))
}

/// Run 3D inference by processing three orthogonal planes (YX, ZY, ZX).
///
/// # Arguments
/// * `net` - The Cellpose-SAM transformer (used for all three planes)
/// * `imgs` - Input images, shape (Lz, nchan, Ly, Lx)
/// * `batch_size` - Number of tiles per batch
/// * `augment` - Whether to use test-time augmentation
/// * `tile_overlap` - Overlap fraction
/// * `bsize` - Tile size
///
/// # Returns
/// * `(yf, styles)` where yf is (Lz, 4, Ly, Lx) with channels [dZ, dY, dX, cellprob]
pub fn run_3d(
    net: &Transformer,
    imgs: &Array4<f32>,  // (Lz, nchan, Ly, Lx)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    run_3d_with_progress(net, imgs, batch_size, augment, tile_overlap, bsize, None)
}

/// Like `run_3d`, but with an optional progress callback.
pub fn run_3d_with_progress(
    net: &Transformer,
    imgs: &Array4<f32>,  // (Lz, nchan, Ly, Lx)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    progress: Option<&ProgressFn>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    let (lz, _nchan, ly, lx) = imgs.dim();

    // Output: (Lz, 4, Ly, Lx) — channels are [dZ, dY, dX, cellprob]
    let mut yf = Array4::<f32>::zeros((lz, 4, ly, lx));
    let mut styles = ndarray::Array2::<f32>::zeros((lz, 256));

    // Plane 1: YX (standard, process each z-slice)
    let (yf_yx, styles_yx) = run_net_with_progress(net, imgs, batch_size, augment, tile_overlap, bsize, progress)?;
    // yf_yx is (Lz, 3, Ly, Lx) with channels [dY, dX, cellprob]
    // Map: dY → channel 1, dX → channel 2, cellprob → channel 3
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                yf[[z, 1, yi, xi]] += yf_yx[[z, 0, yi, xi]]; // dY
                yf[[z, 2, yi, xi]] += yf_yx[[z, 1, yi, xi]]; // dX
                yf[[z, 3, yi, xi]] += yf_yx[[z, 2, yi, xi]]; // cellprob
            }
        }
    }
    styles.assign(&styles_yx);

    // Plane 2: ZY — transpose to (Lx, nchan, Lz, Ly), run, transpose back
    let mut imgs_zy = Array4::<f32>::zeros((lx, _nchan, lz, ly));
    for z in 0..lz {
        for c in 0.._nchan {
            for yi in 0..ly {
                for xi in 0..lx {
                    imgs_zy[[xi, c, z, yi]] = imgs[[z, c, yi, xi]];
                }
            }
        }
    }
    let (yf_zy, _) = run_net_with_progress(net, &imgs_zy, batch_size, augment, tile_overlap, bsize, progress)?;
    // yf_zy is (Lx, 3, Lz, Ly) with channels [dZ, dY, cellprob_zy]
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                yf[[z, 0, yi, xi]] += yf_zy[[xi, 0, z, yi]]; // dZ
                yf[[z, 1, yi, xi]] += yf_zy[[xi, 1, z, yi]]; // dY
                yf[[z, 3, yi, xi]] += yf_zy[[xi, 2, z, yi]]; // cellprob
            }
        }
    }

    // Plane 3: ZX — transpose to (Ly, nchan, Lz, Lx), run, transpose back
    let mut imgs_zx = Array4::<f32>::zeros((ly, _nchan, lz, lx));
    for z in 0..lz {
        for c in 0.._nchan {
            for yi in 0..ly {
                for xi in 0..lx {
                    imgs_zx[[yi, c, z, xi]] = imgs[[z, c, yi, xi]];
                }
            }
        }
    }
    let (yf_zx, _) = run_net_with_progress(net, &imgs_zx, batch_size, augment, tile_overlap, bsize, progress)?;
    // yf_zx is (Ly, 3, Lz, Lx) with channels [dZ, dX, cellprob_zx]
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                yf[[z, 0, yi, xi]] += yf_zx[[yi, 0, z, xi]]; // dZ
                yf[[z, 2, yi, xi]] += yf_zx[[yi, 1, z, xi]]; // dX
                yf[[z, 3, yi, xi]] += yf_zx[[yi, 2, z, xi]]; // cellprob
            }
        }
    }

    // Average across the 3 planes for flow channels, and across 3 for cellprob
    // dZ was accumulated 2x (ZY + ZX), dY 2x (YX + ZY), dX 2x (YX + ZX), cellprob 3x
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                yf[[z, 0, yi, xi]] /= 2.0; // dZ
                yf[[z, 1, yi, xi]] /= 2.0; // dY
                yf[[z, 2, yi, xi]] /= 2.0; // dX
                yf[[z, 3, yi, xi]] /= 3.0; // cellprob (from all 3 planes)
            }
        }
    }

    Ok((yf, styles))
}
