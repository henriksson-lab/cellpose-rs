//! Device management and tiled network execution.
//!
//! Port of cellpose/core.py — orchestrates running the ViT-SAM network
//! over tiled images and combining results.

use candle_core::{DType, Tensor};
use ndarray::{s, Array2, Array4};
use serde::Serialize;

use std::sync::Arc;
use std::time::Instant;

use crate::cpdino::CpDinoTransformer;
use crate::error::{CellposeError, Result};
use crate::network::{Transformer, TransformerForwardTiming};
use crate::transforms;

/// Progress callback: receives (tiles_completed, total_tiles).
pub type ProgressFn = Arc<dyn Fn(usize, usize) + Send + Sync>;

/// Optional timing counters for `run_net` backend profiling.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RunNetTiming {
    pub resize_s: f64,
    pub total_s: f64,
    pub total_tiles: usize,
    pub tile_batches: usize,
    pub prepare_tiles_s: f64,
    pub tensor_upload_s: f64,
    pub forward_s: f64,
    pub pred_download_s: f64,
    pub style_download_s: f64,
    pub average_tiles_s: f64,
    pub network: TransformerForwardTiming,
}

/// Backend-neutral output from one batch of network tiles.
///
/// `predictions` has shape `(batch, nout, tile_h, tile_w)` and `styles` has
/// shape `(batch, style_dim)`.
#[derive(Debug)]
pub struct InferenceBatchOutput {
    pub predictions: Array4<f32>,
    pub styles: Array2<f32>,
}

/// Minimal inference contract used by Cellpose tiling and postprocessing.
pub trait InferenceNetwork {
    /// Number of prediction channels emitted per tile.
    fn output_channels(&self) -> usize;

    /// Run one batch of already padded channel-first tiles.
    fn forward_tiles(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput>;

    /// Run one batch and return predictions without requiring style vectors.
    ///
    /// Backends may override this to avoid transferring styles from an
    /// accelerator. The default preserves compatibility for other backends.
    fn forward_tile_predictions(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<Array4<f32>> {
        Ok(self.forward_tiles(tiles, timing)?.predictions)
    }
}

/// Run one batch of tiles through a Candle network and collect the results on the host.
///
/// `forward` returns the predictions and, if the caller wants them, the style vectors.
fn forward_candle_tiles(
    tiles: &Array4<f32>,
    device: &candle_core::Device,
    model_dtype: DType,
    mut timing: Option<&mut RunNetTiming>,
    forward: impl FnOnce(
        &Tensor,
        Option<&mut TransformerForwardTiming>,
    ) -> candle_core::Result<(Tensor, Option<Tensor>)>,
) -> Result<InferenceBatchOutput> {
    let (batch_n, nchan, tile_h, tile_w) = tiles.dim();

    let t0 = Instant::now();
    let data: Vec<f32> = tiles.iter().copied().collect();
    let batch_tensor = Tensor::from_vec(data, (batch_n, nchan, tile_h, tile_w), device)
        .map_err(|e| CellposeError::Model(e.to_string()))?
        .to_dtype(model_dtype)
        .map_err(|e| CellposeError::Model(e.to_string()))?;
    if timing.is_some() {
        batch_tensor
            .device()
            .synchronize()
            .map_err(|e| CellposeError::Model(e.to_string()))?;
    }
    if let Some(t) = timing.as_deref_mut() {
        t.tensor_upload_s += t0.elapsed().as_secs_f64();
        t.tile_batches += 1;
    }

    let t0 = Instant::now();
    let (pred, style) = forward(&batch_tensor, timing.as_deref_mut().map(|t| &mut t.network))
        .map_err(|e| CellposeError::Inference(e.to_string()))?;
    if timing.is_some() {
        pred.device()
            .synchronize()
            .map_err(|e| CellposeError::Inference(e.to_string()))?;
    }
    if let Some(t) = timing.as_deref_mut() {
        t.forward_s += t0.elapsed().as_secs_f64();
    }

    let t0 = Instant::now();
    let pred_f32 = if model_dtype != DType::F32 {
        pred.to_dtype(DType::F32)
            .map_err(|e| CellposeError::Model(e.to_string()))?
    } else {
        pred
    };
    let (out_b, out_nout, out_h, out_w) = pred_f32
        .dims4()
        .map_err(|e| CellposeError::Model(e.to_string()))?;
    let pred_data: Vec<f32> = pred_f32
        .flatten_all()
        .map_err(|e| CellposeError::Model(e.to_string()))?
        .to_vec1()
        .map_err(|e| CellposeError::Model(e.to_string()))?;
    let predictions = Array4::from_shape_vec((out_b, out_nout, out_h, out_w), pred_data)
        .map_err(|e| CellposeError::Shape(e.to_string()))?;
    if let Some(t) = timing.as_deref_mut() {
        t.pred_download_s += t0.elapsed().as_secs_f64();
    }

    let styles = if let Some(style) = style {
        let t0 = Instant::now();
        let (style_b, style_dim) = style
            .dims2()
            .map_err(|e| CellposeError::Model(e.to_string()))?;
        let style_data: Vec<f32> = style
            .flatten_all()
            .map_err(|e| CellposeError::Model(e.to_string()))?
            .to_vec1()
            .map_err(|e| CellposeError::Model(e.to_string()))?;
        let styles = Array2::from_shape_vec((style_b, style_dim), style_data)
            .map_err(|e| CellposeError::Shape(e.to_string()))?;
        if let Some(t) = timing.as_deref_mut() {
            t.style_download_s += t0.elapsed().as_secs_f64();
        }
        styles
    } else {
        Array2::zeros((batch_n, 0))
    };

    Ok(InferenceBatchOutput {
        predictions,
        styles,
    })
}

impl Transformer {
    fn forward_tiles_select(
        &self,
        tiles: &Array4<f32>,
        collect_styles: bool,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        forward_candle_tiles(tiles, self.device(), self.w2_dtype(), timing, |x, t| {
            let (pred, style) = self.forward_with_timing(x, t)?;
            Ok((pred, collect_styles.then_some(style)))
        })
    }
}

impl InferenceNetwork for Transformer {
    fn output_channels(&self) -> usize {
        self.config.nout
    }

    fn forward_tiles(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        self.forward_tiles_select(tiles, true, timing)
    }

    fn forward_tile_predictions(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<Array4<f32>> {
        Ok(self.forward_tiles_select(tiles, false, timing)?.predictions)
    }
}

impl InferenceNetwork for CpDinoTransformer {
    fn output_channels(&self) -> usize {
        self.config.nout
    }

    /// CPDINO has no style vectors; like CPSAM it reports zeros.
    fn forward_tiles(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<InferenceBatchOutput> {
        Ok(InferenceBatchOutput {
            predictions: self.forward_tile_predictions(tiles, timing)?,
            styles: Array2::zeros((tiles.dim().0, 256)),
        })
    }

    fn forward_tile_predictions(
        &self,
        tiles: &Array4<f32>,
        timing: Option<&mut RunNetTiming>,
    ) -> Result<Array4<f32>> {
        let output = forward_candle_tiles(tiles, self.device(), self.dtype(), timing, |x, t| {
            Ok((self.forward_with_timing(x, t)?, None))
        })?;
        Ok(output.predictions)
    }
}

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
        self.try_to_candle().unwrap_or(candle_core::Device::Cpu)
    }

    /// Convert to a candle Device, preserving accelerator initialization errors.
    pub fn try_to_candle(&self) -> Result<candle_core::Device> {
        match self {
            Device::Cpu => Ok(candle_core::Device::Cpu),
            Device::Cuda(ordinal) => candle_core::Device::new_cuda(*ordinal)
                .and_then(keep_freed_cuda_memory)
                .map_err(|e| {
                    CellposeError::Compute(format!(
                        "failed to initialize CUDA device {}: {}",
                        ordinal, e
                    ))
                }),
            Device::Metal => candle_core::Device::new_metal(0)
                .map_err(|e| CellposeError::Compute(format!("failed to initialize Metal: {}", e))),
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

    /// Return the CUDA compute capability as `major * 10 + minor`, e.g. 75 for sm_75.
    pub fn cuda_compute_capability(ordinal: usize) -> Option<usize> {
        if let Ok(cap) = std::env::var("CUDA_COMPUTE_CAP") {
            return parse_compute_capability(&cap);
        }

        let output = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=compute_cap", "--format=csv,noheader,nounits"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }

        let stdout = std::str::from_utf8(&output.stdout).ok()?;
        stdout
            .lines()
            .nth(ordinal)
            .and_then(parse_compute_capability)
    }

    /// Whether this device can execute BF16 kernels used by Candle reliably.
    pub fn supports_bfloat16(&self) -> bool {
        match self {
            Device::Cpu => false,
            Device::Cuda(ordinal) => Self::cuda_compute_capability(*ordinal)
                .map(|cap| cap >= 80)
                .unwrap_or(false),
            Device::Metal => true,
        }
    }
}

/// Let the process reuse freed GPU memory, as PyTorch does.
///
/// By default CUDA returns it to the driver at every synchronization, and allocating the large
/// attention tensors again takes about as long as computing them.
#[cfg(feature = "cuda")]
fn keep_freed_cuda_memory(device: candle_core::Device) -> candle_core::Result<candle_core::Device> {
    device
        .as_cuda_device()?
        .set_memory_pool_release_threshold(u64::MAX)?;
    Ok(device)
}

#[cfg(not(feature = "cuda"))]
fn keep_freed_cuda_memory(device: candle_core::Device) -> candle_core::Result<candle_core::Device> {
    Ok(device)
}

fn parse_compute_capability(value: &str) -> Option<usize> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some((major, minor)) = trimmed.split_once('.') {
        let major = major.trim().parse::<usize>().ok()?;
        let minor = minor.trim().parse::<usize>().ok()?;
        return Some(major * 10 + minor);
    }

    trimmed.parse::<usize>().ok()
}

/// Tune this process for CPU inference. Call it once, first thing in `main`.
///
/// Inference allocates and frees large tensors all the time. glibc returns such blocks to the
/// kernel at once, so every operation pays for fresh zeroed pages; this keeps them for reuse
/// instead, which means that freed memory stays with the process. It also limits Rayon's global
/// pool to one thread per physical core, as the kernels gain nothing from hyper-threading.
///
/// These settings affect the whole process, so the library never applies them by itself.
/// `RAYON_NUM_THREADS` and `MALLOC_MMAP_MAX_` take precedence if set.
pub fn configure_cpu_runtime() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if std::env::var_os("MALLOC_MMAP_MAX_").is_none() {
        // SAFETY: mallopt only changes allocator parameters and is thread-safe.
        unsafe {
            libc::mallopt(libc::M_MMAP_MAX, 0);
            libc::mallopt(libc::M_TRIM_THRESHOLD, libc::c_int::MAX);
            libc::mallopt(libc::M_TOP_PAD, 256 << 20);
        }
    }
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let threads = num_cpus::get_physical().min(num_cpus::get()).max(1);
        // Fails only if the pool is already running, in which case it is left alone.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }
}

/// Rust snake_case equivalent of Python `use_gpu`.
pub fn use_gpu(gpu_number: usize, use_torch: bool) -> Result<bool> {
    if !use_torch {
        return Err(CellposeError::Compute(
            "cellpose only runs with PyTorch in Python; Rust uses Candle".to_string(),
        ));
    }

    Ok(Device::Cuda(gpu_number).try_to_candle().is_ok() || Device::Metal.try_to_candle().is_ok())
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
        let cuda = Device::Cuda(ordinal);
        if Device::cuda_is_available() && cuda.try_to_candle().is_ok() {
            Ok((cuda, true))
        } else if Device::metal_is_available() && Device::Metal.try_to_candle().is_ok() {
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
    net: &impl InferenceNetwork,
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
    net: &impl InferenceNetwork,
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
    net: &impl InferenceNetwork,
    imgi: &Array4<f32>,
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    rsz: Option<[f32; 2]>,
    progress: Option<&ProgressFn>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    run_net_with_resize_progress_and_timing(
        net,
        imgi,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        rsz,
        progress,
        None,
    )
}

/// Like `run_net_with_resize_and_progress`, with optional timing counters.
pub fn run_net_with_resize_progress_and_timing(
    net: &impl InferenceNetwork,
    imgi: &Array4<f32>,
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    rsz: Option<[f32; 2]>,
    progress: Option<&ProgressFn>,
    mut timing: Option<&mut RunNetTiming>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    let t0 = Instant::now();
    let imgi = resize_run_net_input(imgi, rsz);
    if let Some(t) = timing.as_deref_mut() {
        t.resize_s += t0.elapsed().as_secs_f64();
    }
    run_net_with_progress_and_timing(
        net,
        &imgi,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        progress,
        timing,
    )
}

/// Like `run_net_with_progress`, with optional timing counters.
pub fn run_net_with_progress_and_timing(
    net: &impl InferenceNetwork,
    imgi: &Array4<f32>, // (Lz, Ly, Lx, nchan)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    progress: Option<&ProgressFn>,
    timing: Option<&mut RunNetTiming>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    run_net_impl(
        net,
        imgi,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        progress,
        timing,
        true,
    )
}

/// Run the network without downloading or accumulating style vectors.
pub fn run_net_predictions_with_resize_progress_and_timing(
    net: &impl InferenceNetwork,
    imgi: &Array4<f32>,
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    rsz: Option<[f32; 2]>,
    progress: Option<&ProgressFn>,
    mut timing: Option<&mut RunNetTiming>,
) -> Result<Array4<f32>> {
    let t0 = Instant::now();
    let imgi = resize_run_net_input(imgi, rsz);
    if let Some(t) = timing.as_deref_mut() {
        t.resize_s += t0.elapsed().as_secs_f64();
    }
    let (predictions, _) = run_net_impl(
        net,
        &imgi,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        progress,
        timing,
        false,
    )?;
    Ok(predictions)
}

/// Like `run_net`, but with an optional progress callback.
/// The callback receives (tiles_completed_so_far, total_tiles_across_all_slices).
pub fn run_net_with_progress(
    net: &impl InferenceNetwork,
    imgi: &Array4<f32>, // (Lz, Ly, Lx, nchan)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    progress: Option<&ProgressFn>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    run_net_impl(
        net,
        imgi,
        batch_size,
        augment,
        tile_overlap,
        bsize,
        progress,
        None,
        true,
    )
}

fn run_net_impl<N: InferenceNetwork + ?Sized>(
    net: &N,
    imgi: &Array4<f32>, // (Lz, Ly, Lx, nchan)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    progress: Option<&ProgressFn>,
    mut timing: Option<&mut RunNetTiming>,
    collect_styles: bool,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    let total_start = Instant::now();
    let (lz, ly, lx, nchan) = imgi.dim();
    if imgi.is_empty() || batch_size == 0 || bsize == 0 || !tile_overlap.is_finite() {
        return Err(CellposeError::Shape(format!(
            "cannot run the network on shape {:?} with batch_size {batch_size}, bsize {bsize} \
             and tile_overlap {tile_overlap}",
            imgi.shape()
        )));
    }
    let nout = net.output_channels();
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
    if let Some(t) = timing.as_deref_mut() {
        t.total_tiles += total_tiles;
    }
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
        let t0 = Instant::now();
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
        if let Some(t) = timing.as_deref_mut() {
            t.prepare_tiles_s += t0.elapsed().as_secs_f64();
        }

        // Process tiles in batches
        let mut tile_outputs = Array4::<f32>::zeros((ntiles * nz, nout, tile_h, tile_w));
        let mut batch_style = Array2::<f32>::zeros((ntiles * nz, 256));

        // Pad tiles to bsize if smaller (needed for pos_embed compatibility)
        let needs_pad = tile_h < bsize || tile_w < bsize;
        let pad_h = bsize.max(tile_h);
        let pad_w = bsize.max(tile_w);

        for batch_start in (0..(ntiles * nz)).step_by(batch_size) {
            let batch_end = (batch_start + batch_size).min(ntiles * nz);
            let batch_n = batch_end - batch_start;

            let t0 = Instant::now();
            let batch_tiles = if needs_pad {
                let mut padded = ndarray::Array4::<f32>::zeros((batch_n, nchan, pad_h, pad_w));
                for i in 0..batch_n {
                    padded
                        .slice_mut(s![i, .., ..tile_h, ..tile_w])
                        .assign(&all_tiles.slice(s![batch_start + i, .., .., ..]));
                }
                padded
            } else {
                all_tiles
                    .slice(s![batch_start..batch_end, .., .., ..])
                    .to_owned()
            };
            if let Some(t) = timing.as_deref_mut() {
                t.prepare_tiles_s += t0.elapsed().as_secs_f64();
            }

            let batch_output = if collect_styles {
                net.forward_tiles(&batch_tiles, timing.as_deref_mut())?
            } else {
                InferenceBatchOutput {
                    predictions: net
                        .forward_tile_predictions(&batch_tiles, timing.as_deref_mut())?,
                    styles: Array2::zeros((batch_n, 0)),
                }
            };
            let pred_shape = batch_output.predictions.dim();
            let expected_pred_shape = if needs_pad {
                (batch_n, nout, pad_h, pad_w)
            } else {
                (batch_n, nout, tile_h, tile_w)
            };
            if pred_shape != expected_pred_shape {
                return Err(CellposeError::Shape(format!(
                    "backend returned prediction shape {:?}, expected {:?}",
                    pred_shape, expected_pred_shape
                )));
            }
            if collect_styles {
                let style_shape = batch_output.styles.dim();
                if style_shape != (batch_n, 256) {
                    return Err(CellposeError::Shape(format!(
                        "backend returned style shape {:?}, expected {:?}",
                        style_shape,
                        (batch_n, 256)
                    )));
                }
            }

            if needs_pad {
                tile_outputs
                    .slice_mut(s![batch_start..batch_end, .., .., ..])
                    .assign(
                        &batch_output
                            .predictions
                            .slice(s![.., .., ..tile_h, ..tile_w]),
                    );
            } else {
                tile_outputs
                    .slice_mut(s![batch_start..batch_end, .., .., ..])
                    .assign(&batch_output.predictions);
            }

            if collect_styles {
                batch_style
                    .slice_mut(s![batch_start..batch_end, ..])
                    .assign(&batch_output.styles);
            }

            tiles_done += batch_n;
            if let Some(cb) = &progress {
                cb(tiles_done, total_tiles);
            }
        }

        let t0 = Instant::now();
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
        if let Some(t) = timing.as_deref_mut() {
            t.average_tiles_s += t0.elapsed().as_secs_f64();
        }

        // Python allocates `styles` but leaves the style accumulation commented
        // out in this path, so the public return stays zero-filled.
        let _ = &batch_style;
    }

    if let Some(t) = timing.as_deref_mut() {
        t.total_s += total_start.elapsed().as_secs_f64();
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
    net: &impl InferenceNetwork,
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
    net: &impl InferenceNetwork,
    imgs: &Array4<f32>, // (Lz, Ly, Lx, nchan)
    batch_size: usize,
    augment: bool,
    tile_overlap: f64,
    bsize: usize,
    progress: Option<&ProgressFn>,
) -> Result<(Array4<f32>, ndarray::Array2<f32>)> {
    let (lz, ly, lx, nchan) = imgs.dim();
    let (flow_y_channel, flow_x_channel, cellprob_channel) =
        run_3d_plane_output_channels(net.output_channels())?;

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
        assign_device, parse_compute_capability, resize_run_net_input,
        run_3d_plane_output_channels, run_net_images_per_iteration, run_net_impl,
        run_net_predictions_with_resize_progress_and_timing, use_gpu, Device, InferenceBatchOutput,
        InferenceNetwork, RunNetTiming,
    };
    use crate::error::Result;
    use ndarray::{Array2, Array4};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakeBackend {
        nout: usize,
        calls: AtomicUsize,
        bad_style_shape: bool,
    }

    impl FakeBackend {
        fn new(nout: usize) -> Self {
            Self {
                nout,
                calls: AtomicUsize::new(0),
                bad_style_shape: false,
            }
        }
    }

    impl InferenceNetwork for FakeBackend {
        fn output_channels(&self) -> usize {
            self.nout
        }

        fn forward_tiles(
            &self,
            tiles: &Array4<f32>,
            timing: Option<&mut RunNetTiming>,
        ) -> Result<InferenceBatchOutput> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let (batch, _channels, tile_h, tile_w) = tiles.dim();
            if let Some(t) = timing {
                t.tile_batches += 1;
            }
            let styles = if self.bad_style_shape {
                Array2::<f32>::zeros((batch, 128))
            } else {
                Array2::<f32>::zeros((batch, 256))
            };
            Ok(InferenceBatchOutput {
                predictions: Array4::<f32>::zeros((batch, self.nout, tile_h, tile_w)),
                styles,
            })
        }

        fn forward_tile_predictions(
            &self,
            tiles: &Array4<f32>,
            timing: Option<&mut RunNetTiming>,
        ) -> Result<Array4<f32>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let (batch, _channels, tile_h, tile_w) = tiles.dim();
            if let Some(t) = timing {
                t.tile_batches += 1;
            }
            Ok(Array4::<f32>::zeros((batch, self.nout, tile_h, tile_w)))
        }
    }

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
    fn parse_cuda_compute_capability_accepts_nvidia_smi_and_env_forms() {
        assert_eq!(parse_compute_capability("7.5"), Some(75));
        assert_eq!(parse_compute_capability("75"), Some(75));
        assert_eq!(parse_compute_capability(" 8.9 "), Some(89));
        assert_eq!(parse_compute_capability(""), None);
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

    #[test]
    fn run_net_impl_accepts_backend_neutral_tile_forwarder() {
        let img = Array4::<f32>::zeros((1, 8, 8, 3));
        let backend = FakeBackend::new(3);
        let mut timing = RunNetTiming::default();

        let (yf, styles) = run_net_impl(
            &backend,
            &img,
            4,
            false,
            0.1,
            16,
            None,
            Some(&mut timing),
            true,
        )
        .unwrap();

        assert_eq!(yf.dim(), (1, 8, 8, 3));
        assert_eq!(styles.dim(), (1, 256));
        assert_eq!(backend.calls.load(Ordering::Relaxed), 1);
        assert_eq!(timing.tile_batches, 1);
    }

    #[test]
    fn predictions_only_does_not_require_styles() {
        let img = Array4::<f32>::zeros((1, 8, 8, 3));
        let backend = FakeBackend {
            bad_style_shape: true,
            ..FakeBackend::new(3)
        };

        let predictions = run_net_predictions_with_resize_progress_and_timing(
            &backend, &img, 4, false, 0.1, 16, None, None, None,
        )
        .unwrap();

        assert_eq!(predictions.dim(), (1, 8, 8, 3));
        assert_eq!(backend.calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn run_net_impl_rejects_backend_style_shape_mismatch() {
        let img = Array4::<f32>::zeros((1, 8, 8, 3));
        let backend = FakeBackend {
            bad_style_shape: true,
            ..FakeBackend::new(3)
        };

        let err = run_net_impl(&backend, &img, 4, false, 0.1, 16, None, None, true).unwrap_err();
        assert!(err.to_string().contains("backend returned style shape"));
    }
}
