//! Device management and tiled network execution.
//!
//! Port of cellpose/core.py — orchestrates running the ViT-SAM network
//! over tiled images and combining results.

use candle_core::{DType, Tensor};
use ndarray::{s, Array4};

use crate::error::{CellposeError, Result};
use crate::network::Transformer;
use crate::transforms;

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
    let (lz, _nchan, ly, lx) = imgi.dim();
    let nout = net.config.nout;
    let device = net.device();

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

        for batch_start in (0..ntiles).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(ntiles);
            let batch_n = batch_end - batch_start;

            // Convert batch to candle tensor
            let batch_data = flat_tiles
                .slice(s![batch_start..batch_end, .., .., ..])
                .to_owned();
            let batch_vec: Vec<f32> = batch_data.iter().cloned().collect();
            let batch_tensor = Tensor::from_vec(
                batch_vec,
                (batch_n, nchan, tile_h, tile_w),
                device,
            ).map_err(|e| CellposeError::Model(e.to_string()))?
            .to_dtype(DType::F32)
            .map_err(|e| CellposeError::Model(e.to_string()))?;

            // Forward pass
            let (pred, style) = net.forward(&batch_tensor)
                .map_err(|e| CellposeError::Inference(e.to_string()))?;

            // Copy predictions back to ndarray
            let pred_data: Vec<f32> = pred.flatten_all()
                .map_err(|e| CellposeError::Model(e.to_string()))?
                .to_vec1()
                .map_err(|e| CellposeError::Model(e.to_string()))?;
            let pred_arr = ndarray::ArrayD::from_shape_vec(
                vec![batch_n, nout, tile_h, tile_w],
                pred_data,
            ).map_err(|e| CellposeError::Shape(e.to_string()))?;

            tile_outputs
                .slice_mut(s![batch_start..batch_end, .., .., ..])
                .assign(&pred_arr.into_dimensionality::<ndarray::Ix4>()
                    .map_err(|e| CellposeError::Shape(e.to_string()))?);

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
    let (lz, _nchan, ly, lx) = imgs.dim();

    // Output: (Lz, 4, Ly, Lx) — channels are [dZ, dY, dX, cellprob]
    let mut yf = Array4::<f32>::zeros((lz, 4, ly, lx));
    let mut styles = ndarray::Array2::<f32>::zeros((lz, 256));

    // Plane 1: YX (standard, process each z-slice)
    let (yf_yx, styles_yx) = run_net(net, imgs, batch_size, augment, tile_overlap, bsize)?;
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
    let (yf_zy, _) = run_net(net, &imgs_zy, batch_size, augment, tile_overlap, bsize)?;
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
    let (yf_zx, _) = run_net(net, &imgs_zx, batch_size, augment, tile_overlap, bsize)?;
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
