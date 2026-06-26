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
            Device::Metal => candle_core::Device::new_metal(0).unwrap_or(candle_core::Device::Cpu),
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

/// Rust snake_case equivalent of Python `use_gpu`.
pub fn use_gpu(gpu_number: usize, use_torch: bool) -> Result<bool> {
    if !use_torch {
        return Err(CellposeError::Compute(
            "cellpose only runs with PyTorch in Python; Rust uses Candle".to_string(),
        ));
    }

    Ok(matches!(
        Device::Cuda(gpu_number).to_candle(),
        candle_core::Device::Cuda(_)
    ) || matches!(Device::Metal.to_candle(), candle_core::Device::Metal(_)))
}

/// Rust snake_case equivalent of Python `assign_device`.
///
/// Returns `(device, gpu_used)`, matching Python's `(torch.device, bool)`.
pub fn assign_device(use_torch: bool, gpu: bool, device: &str) -> Result<(Device, bool)> {
    if !use_torch {
        return Err(CellposeError::Compute(
            "cellpose only runs with PyTorch in Python; Rust uses Candle".to_string(),
        ));
    }

    if !gpu {
        return Ok((Device::Cpu, false));
    }

    if device == "mps" {
        if Device::metal_is_available() {
            Ok((Device::Metal, true))
        } else {
            Ok((Device::Cpu, false))
        }
    } else {
        let ordinal = device.parse::<usize>().map_err(|e| {
            CellposeError::Compute(format!("invalid gpu device {:?}: {}", device, e))
        })?;
        if Device::cuda_is_available() {
            Ok((Device::Cuda(ordinal), true))
        } else if Device::metal_is_available() {
            Ok((Device::Metal, true))
        } else {
            Ok((Device::Cpu, false))
        }
    }
}

/// Run the network on a stack of 2D images with tiling.
///
/// # Arguments
/// * `net` - The Cellpose-SAM transformer
/// * `imgi` - Input images, shape (Lz, Ly, Lx, nchan)
/// * `batch_size` - Number of tiles to process simultaneously
/// * `augment` - Whether to use test-time augmentation (flipped tiles)
/// * `tile_overlap` - Fraction of overlap between tiles (default 0.1)
/// * `bsize` - Tile size in pixels (default 224)
///
/// # Returns
/// * `(yf, styles)` where yf is (Lz, Ly, Lx, nout) and styles is (Lz, 256)
pub fn run_net(
    net: &Transformer,
    imgi: &Array4<f32>, // (Lz, Ly, Lx, nchan)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    run_net_with_progress(net, imgi, batch_size, augment, tile_overlap, bsize, None)
}

/// Python-compatible `run_net(..., rsz=...)` entry point.
///
/// Python accepts `rsz=None`, a scalar resize factor, or a two-element
/// `(y_scale, x_scale)` value and performs that resize inside `run_net` before
/// padding/tiling. The existing `run_net` wrapper is kept for callers that
/// already resized their input.
pub fn run_net_with_resize(
    net: &Transformer,
    imgi: &Array4<f32>,
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    rsz: Option<[f32; 2]>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    run_net_with_resize_and_progress(
        net,
        imgi,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        rsz,
        None,
    )
}

/// Like Python `run_net(..., rsz=...)`, with an optional progress callback.
pub fn run_net_with_resize_and_progress(
    net: &Transformer,
    imgi: &Array4<f32>,
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    rsz: Option<[f32; 2]>,
    progress: Option<&ProgressFn>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    let imgi = resize_run_net_input(imgi, rsz);
    run_net_with_progress(
        net,
        &imgi,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        progress,
    )
}

/// Like `run_net`, but with an optional progress callback.
/// The callback receives (tiles_completed_so_far, total_tiles_across_all_slices).
pub fn run_net_with_progress(
    net: &Transformer,
    imgi: &Array4<f32>, // (Lz, Ly, Lx, nchan)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    progress: Option<&ProgressFn>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    let (lz, ly, lx, nchan) = imgi.dim();
    let nout = net.config.nout;
    let device = net.device();
    let (ypad1, ypad2, xpad1, xpad2) = transforms::get_pad_yx(ly, lx, 16, 1, Some([bsize, bsize]));

    // Pre-compute total tile count for progress reporting
    let total_tiles = {
        let sample = imgi.slice(s![0, .., .., ..]).to_owned();
        let (sample_ly, sample_lx, sample_nchan) = sample.dim();
        let mut sample_padded = ndarray::Array3::<f32>::zeros((
            sample_nchan,
            sample_ly + ypad1 + ypad2,
            sample_lx + xpad1 + xpad2,
        ));
        for yi in 0..sample_ly {
            for xi in 0..sample_lx {
                for c in 0..sample_nchan {
                    sample_padded[[c, ypad1 + yi, xpad1 + xi]] = sample[[yi, xi, c]];
                }
            }
        }
        let t = transforms::make_tiles(&sample_padded, bsize, augment, tile_overlap);
        let (ny, nx, _, _, _) = t.img.dim();
        ny * nx * lz
    };
    let mut tiles_done: usize = 0;

    let mut yf = Array4::<f32>::zeros((lz, ly, lx, nout));
    let styles = ndarray::Array2::<f32>::zeros((lz, 256));

    let padded_ly = ly + ypad1 + ypad2;
    let padded_lx = lx + xpad1 + xpad2;
    let sample_padded = ndarray::Array3::<f32>::zeros((nchan, padded_ly, padded_lx));
    let sample_tiles = transforms::make_tiles(&sample_padded, bsize, augment, tile_overlap);
    let (ny, nx, _, tile_h, tile_w) = sample_tiles.img.dim();
    let ntiles = ny * nx;
    let nimgs = run_net_images_per_iteration(batch_size, ntiles);

    for z_start in (0..lz).step_by(nimgs) {
        let z_end = (z_start + nimgs).min(lz);
        let nz = z_end - z_start;
        let mut all_tiles = ndarray::Array4::<f32>::zeros((ntiles * nz, nchan, tile_h, tile_w));
        let mut tilings = Vec::with_capacity(nz);

        for (i, z) in (z_start..z_end).enumerate() {
            let img_slice = imgi.slice(s![z, .., .., ..]).to_owned(); // (Ly, Lx, nchan)
            let mut img_padded = ndarray::Array3::<f32>::zeros((nchan, padded_ly, padded_lx));
            for yi in 0..ly {
                for xi in 0..lx {
                    for c in 0..nchan {
                        img_padded[[c, ypad1 + yi, xpad1 + xi]] = img_slice[[yi, xi, c]];
                    }
                }
            }

            let tiles = transforms::make_tiles(&img_padded, bsize, augment, tile_overlap);
            let flat_tiles = tiles
                .img
                .clone()
                .into_shape_with_order((ntiles, nchan, tile_h, tile_w))
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            all_tiles
                .slice_mut(s![i * ntiles..(i + 1) * ntiles, .., .., ..])
                .assign(&flat_tiles);
            tilings.push(tiles);
        }

        // Process tiles in batches
        let mut tile_outputs = Array4::<f32>::zeros((ntiles * nz, nout, tile_h, tile_w));
        let mut batch_style = ndarray::Array2::<f32>::zeros((ntiles * nz, 256));

        // Pad tiles to bsize if smaller (needed for pos_embed compatibility)
        let needs_pad = tile_h < bsize || tile_w < bsize;
        let pad_h = bsize.max(tile_h);
        let pad_w = bsize.max(tile_w);

        for batch_start in (0..(ntiles * nz)).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(ntiles * nz);
            let batch_n = batch_end - batch_start;

            // Detect model dtype from network weights
            let model_dtype = net.w2_dtype();

            // Convert batch to candle tensor, padding to bsize if needed
            let (batch_tensor, net_h, net_w) = if needs_pad {
                let mut padded = ndarray::Array4::<f32>::zeros((batch_n, nchan, pad_h, pad_w));
                for i in 0..batch_n {
                    padded
                        .slice_mut(s![i, .., ..tile_h, ..tile_w])
                        .assign(&all_tiles.slice(s![batch_start + i, .., .., ..]));
                }
                let vec: Vec<f32> = padded.iter().cloned().collect();
                let t = Tensor::from_vec(vec, (batch_n, nchan, pad_h, pad_w), device)
                    .map_err(|e| CellposeError::Model(e.to_string()))?
                    .to_dtype(model_dtype)
                    .map_err(|e| CellposeError::Model(e.to_string()))?;
                (t, pad_h, pad_w)
            } else {
                let batch_data = all_tiles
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
            let (pred, style) = net
                .forward(&batch_tensor)
                .map_err(|e| CellposeError::Inference(e.to_string()))?;

            // Cast back to f32 if model uses fp16, then copy to tile_outputs
            let pred_f32 = if model_dtype != DType::F32 {
                pred.to_dtype(DType::F32)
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
                ndarray::Array4::from_shape_vec((batch_n, nout, net_h, net_w), pred_data)
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;

            if needs_pad {
                tile_outputs
                    .slice_mut(s![batch_start..batch_end, .., .., ..])
                    .assign(&pred_arr.slice(s![.., .., ..tile_h, ..tile_w]));
            } else {
                tile_outputs
                    .slice_mut(s![batch_start..batch_end, .., .., ..])
                    .assign(&pred_arr);
            }

            let style_data: Vec<f32> = style
                .flatten_all()
                .map_err(|e| CellposeError::Model(e.to_string()))?
                .to_vec1()
                .map_err(|e| CellposeError::Model(e.to_string()))?;
            let style_arr = ndarray::Array2::from_shape_vec((batch_n, 256), style_data)
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            batch_style
                .slice_mut(s![batch_start..batch_end, ..])
                .assign(&style_arr);

            tiles_done += batch_n;
            if let Some(cb) = &progress {
                cb(tiles_done, total_tiles);
            }
        }

        for (i, z) in (z_start..z_end).enumerate() {
            let tiles = &tilings[i];
            let mut image_outputs = tile_outputs
                .slice(s![i * ntiles..(i + 1) * ntiles, .., .., ..])
                .to_owned();
            if augment {
                let mut augmented = image_outputs
                    .into_shape_with_order((ny, nx, nout, tile_h, tile_w))
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
                transforms::unaugment_tiles(&mut augmented);
                image_outputs = augmented
                    .into_shape_with_order((ntiles, nout, tile_h, tile_w))
                    .map_err(|e| CellposeError::Shape(e.to_string()))?;
            }

            // Average overlapping tiles back to image size
            let yf_slice = transforms::average_tiles(
                &image_outputs,
                &tiles.ysub,
                &tiles.xsub,
                tiles.ly,
                tiles.lx,
            );

            // Crop back to original image size (remove padding)
            let cropped = yf_slice.slice(s![.., ypad1..ypad1 + ly, xpad1..xpad1 + lx]);
            for yi in 0..ly {
                for xi in 0..lx {
                    for c in 0..nout {
                        yf[[z, yi, xi, c]] = cropped[[c, yi, xi]];
                    }
                }
            }
        }

        // Python allocates `styles` but leaves the style accumulation commented
        // out in this path, so the public return stays zero-filled.
        let _ = &batch_style;
    }

    Ok((yf, styles))
}

fn run_net_images_per_iteration(batch_size: usize, ntiles: usize) -> usize {
    (batch_size / ntiles).max(1)
}

fn resize_run_net_input(imgi: &Array4<f32>, rsz: Option<[f32; 2]>) -> Array4<f32> {
    let Some([yscale, xscale]) = rsz else {
        return imgi.clone();
    };
    let (lz, ly, lx, nchan) = imgi.dim();
    let lyr = scaled_run_net_len(ly, yscale);
    let lxr = scaled_run_net_len(lx, xscale);
    let mut out = Array4::<f32>::zeros((lz, lyr, lxr, nchan));
    for z in 0..lz {
        for c in 0..nchan {
            let plane = imgi.slice(s![z, .., .., c]).to_owned();
            let resized = transforms::resize_image_2d(&plane, lyr, lxr);
            out.slice_mut(s![z, .., .., c]).assign(&resized);
        }
    }
    out
}

fn scaled_run_net_len(len: usize, scale: f32) -> usize {
    ((len as f32) * scale).max(1.0) as usize
}

/// Run 3D inference by processing three orthogonal planes (YX, ZY, ZX).
///
/// # Arguments
/// * `net` - The Cellpose-SAM transformer (used for all three planes)
/// * `imgs` - Input images, shape (Lz, Ly, Lx, nchan)
/// * `batch_size` - Number of tiles per batch
/// * `augment` - Whether to use test-time augmentation
/// * `tile_overlap` - Overlap fraction
/// * `bsize` - Tile size
///
/// # Returns
/// * `(yf, styles)` where yf is (Lz, Ly, Lx, 4) with channels [dZ, dY, dX, cellprob]
pub fn run_3d(
    net: &Transformer,
    imgs: &Array4<f32>, // (Lz, Ly, Lx, nchan)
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
    imgs: &Array4<f32>, // (Lz, Ly, Lx, nchan)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    progress: Option<&ProgressFn>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    let (lz, ly, lx, nchan) = imgs.dim();
    let (flow_y_channel, flow_x_channel, cellprob_channel) =
        run_3d_plane_output_channels(net.config.nout)?;

    // Output: (Lz, Ly, Lx, 4) — channels are [dZ, dY, dX, cellprob]
    let mut yf = Array4::<f32>::zeros((lz, ly, lx, 4));
    // Plane 1: YX (standard, process each z-slice)
    let (yf_yx, _) = run_net_with_progress(
        net,
        imgs,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        progress,
    )?;
    // Python run_3D uses plane output channels 0 and 1 for flows, and -1
    // for cellprob.
    // Map YX dY -> channel 1, dX -> channel 2, cellprob -> channel 3.
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                yf[[z, yi, xi, 1]] += yf_yx[[z, yi, xi, flow_y_channel]]; // dY
                yf[[z, yi, xi, 2]] += yf_yx[[z, yi, xi, flow_x_channel]]; // dX
                yf[[z, yi, xi, 3]] += yf_yx[[z, yi, xi, cellprob_channel]]; // cellprob
            }
        }
    }
    // Plane 2: ZY — Python transpose (1, 0, 2, 3) => (Ly, Lz, Lx, nchan)
    let mut imgs_zy = Array4::<f32>::zeros((ly, lz, lx, nchan));
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                for c in 0..nchan {
                    imgs_zy[[yi, z, xi, c]] = imgs[[z, yi, xi, c]];
                }
            }
        }
    }
    let (yf_zy, _) = run_net_with_progress(
        net,
        &imgs_zy,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        progress,
    )?;
    // Map ZY first plane-flow channel -> dZ and second -> dX.
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                yf[[z, yi, xi, 0]] += yf_zy[[yi, z, xi, flow_y_channel]]; // dZ
                yf[[z, yi, xi, 2]] += yf_zy[[yi, z, xi, flow_x_channel]]; // dX
                yf[[z, yi, xi, 3]] += yf_zy[[yi, z, xi, cellprob_channel]]; // cellprob
            }
        }
    }

    // Plane 3: ZX — Python transpose (2, 0, 1, 3) => (Lx, Lz, Ly, nchan)
    let mut imgs_zx = Array4::<f32>::zeros((lx, lz, ly, nchan));
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                for c in 0..nchan {
                    imgs_zx[[xi, z, yi, c]] = imgs[[z, yi, xi, c]];
                }
            }
        }
    }
    let (yf_zx, styles_zx) = run_net_with_progress(
        net,
        &imgs_zx,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        progress,
    )?;
    // Map ZX first plane-flow channel -> dZ and second -> dY.
    for z in 0..lz {
        for yi in 0..ly {
            for xi in 0..lx {
                yf[[z, yi, xi, 0]] += yf_zx[[xi, z, yi, flow_y_channel]]; // dZ
                yf[[z, yi, xi, 1]] += yf_zx[[xi, z, yi, flow_x_channel]]; // dY
                yf[[z, yi, xi, 3]] += yf_zx[[xi, z, yi, cellprob_channel]]; // cellprob
            }
        }
    }

    Ok((yf, styles_zx))
}

fn run_3d_plane_output_channels(nout: usize) -> Result<(usize, usize, usize)> {
    if nout < 3 {
        return Err(CellposeError::Shape(format!(
            "network output must have at least 3 channels, got {nout}"
        )));
    }
    Ok((0, 1, nout - 1))
}

#[cfg(test)]
mod tests {
    use super::{
        assign_device, resize_run_net_input, run_3d_plane_output_channels,
        run_net_images_per_iteration, use_gpu, Device,
    };
    use ndarray::Array4;

    #[test]
    fn assign_device_returns_python_style_device_and_gpu_flag() {
        let (device, gpu) = assign_device(true, false, "0").expect("cpu fallback");
        assert_eq!(device, Device::Cpu);
        assert!(!gpu);
    }

    #[test]
    fn use_gpu_rejects_non_torch_parity_mode() {
        assert!(use_gpu(0, false).is_err());
    }

    #[test]
    fn run_3d_plane_channels_match_python_core() {
        assert_eq!(run_3d_plane_output_channels(3).unwrap(), (0, 1, 2));
        assert_eq!(run_3d_plane_output_channels(5).unwrap(), (0, 1, 4));
        assert!(run_3d_plane_output_channels(2).is_err());
    }

    #[test]
    fn run_net_resize_branch_matches_python_rsz_shape_rules() {
        let img = Array4::<f32>::zeros((2, 5, 7, 3));

        let same = resize_run_net_input(&img, None);
        assert_eq!(same.dim(), (2, 5, 7, 3));

        let scalar = resize_run_net_input(&img, Some([0.5, 0.5]));
        assert_eq!(scalar.dim(), (2, 2, 3, 3));

        let anisotropic = resize_run_net_input(&img, Some([2.0, 0.5]));
        assert_eq!(anisotropic.dim(), (2, 10, 3, 3));
    }

    #[test]
    fn run_net_resize_branch_keeps_python_int_truncation() {
        let img = Array4::<f32>::zeros((2, 11, 13, 3));
        let resized = resize_run_net_input(&img, Some([0.5, 2.0]));
        assert_eq!(resized.dim(), (2, 5, 26, 3));
    }

    #[test]
    fn run_net_groups_slices_like_python_nimgs_rule() {
        assert_eq!(run_net_images_per_iteration(8, 1), 8);
        assert_eq!(run_net_images_per_iteration(8, 4), 2);
        assert_eq!(run_net_images_per_iteration(8, 9), 1);
    }
}
