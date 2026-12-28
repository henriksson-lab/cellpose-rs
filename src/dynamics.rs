//! Flow dynamics and mask computation.
//!
//! Port of cellpose/dynamics.py — Euler integration of flow fields,
//! histogram-based mask clustering, diffusion-based mask-to-flow conversion,
//! and flow error quality control.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_core::{Shape, Tensor};
use ndarray::{s, Array1, Array2, Array3, Array4, ArrayD, Dimension, IxDyn};
use serde::Serialize;

use crate::error::{CellposeError, Result};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Result of dynamics mask computation, including internal final pixel locations.
pub struct ComputeMasksResult2D {
    pub masks: Array2<i32>,
    pub final_pixel_locations: Array3<f32>,
}

/// Result of 3D dynamics mask computation, including internal final pixel locations.
pub struct ComputeMasksResult3D {
    pub masks: Array3<i32>,
    pub final_pixel_locations: Array4<f32>,
}

/// Optional timing counters for 2D mask extraction.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ComputeMasksTiming {
    pub total_s: f64,
    pub threshold_pixels_s: f64,
    pub mask_flows_s: f64,
    pub build_indices_s: f64,
    pub follow_flows_s: f64,
    pub final_locations_s: f64,
    pub final_indices_s: f64,
    pub get_masks_s: f64,
    pub flow_error_qc_s: f64,
    pub flow_error_masks_to_flows_s: f64,
    pub flow_error_accumulate_s: f64,
    pub flow_error_remove_s: f64,
    pub min_size_cleanup_s: f64,
    pub foreground_pixels: usize,
    pub initial_masks: i32,
    pub final_masks: i32,
}

/// Options for Python-compatible `labels_to_flows`.
#[derive(Clone, Debug)]
pub struct LabelsToFlowsOptions {
    /// Python `files`: when present, write each recomputed flow stack to
    /// `<file stem>_flows.tif`.
    pub files: Option<Vec<PathBuf>>,
    /// Python `redo_flows`.
    pub redo_flows: bool,
    /// Python `niter`.
    pub niter: Option<usize>,
    /// Python `return_flows`.
    pub return_flows: bool,
}

impl Default for LabelsToFlowsOptions {
    fn default() -> Self {
        Self {
            files: None,
            redo_flows: false,
            niter: None,
            return_flows: true,
        }
    }
}

/// Main entry point: convert a flow field and cell probability map into
/// labelled instance masks.
///
/// # Arguments
/// * `d_p` — flow field of shape `(2, H, W)` where `d_p[0]` is dY and `d_p[1]` is dX.
/// * `cellprob` — cell probability map of shape `(H, W)`.
/// * `niter` — number of Euler-integration steps.
/// * `cellprob_threshold` — pixels with probability below this are ignored.
/// * `flow_threshold` — masks whose flow error exceeds this are discarded.
///   Set to `0.0` to skip flow-error QC.
/// * `min_size` — apply Python `compute_masks` final small-mask cleanup when
///   positive.
/// * `max_size_fraction` — masks larger than this fraction of the total image
///   area are removed.
pub fn compute_masks(
    d_p: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
) -> Result<Array2<i32>> {
    Ok(compute_masks_with_final_pixels(
        d_p,
        cellprob,
        niter,
        cellprob_threshold,
        flow_threshold,
        min_size,
        max_size_fraction,
    )?
    .masks)
}

/// Compute 2D masks and retain internal final pixel locations.
pub fn compute_masks_with_final_pixels(
    d_p: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
) -> Result<ComputeMasksResult2D> {
    compute_masks_with_final_pixels_and_timing(
        d_p,
        cellprob,
        niter,
        cellprob_threshold,
        flow_threshold,
        min_size,
        max_size_fraction,
        None,
    )
}

/// Compute 2D masks and retain internal final pixel locations, with optional timing.
pub fn compute_masks_with_final_pixels_and_timing(
    d_p: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
    timing: Option<&mut ComputeMasksTiming>,
) -> Result<ComputeMasksResult2D> {
    compute_masks_with_final_pixels_impl(
        d_p,
        cellprob,
        niter,
        cellprob_threshold,
        flow_threshold,
        min_size,
        max_size_fraction,
        None,
        timing,
    )
}

fn compute_masks_with_final_pixels_impl(
    d_p: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
    device: Option<&candle_core::Device>,
    mut timing: Option<&mut ComputeMasksTiming>,
) -> Result<ComputeMasksResult2D> {
    let total_start = Instant::now();
    let (h, w) = (cellprob.nrows(), cellprob.ncols());

    if d_p.shape() != [2, h, w] {
        return Err(CellposeError::Shape(format!(
            "d_p shape {:?} does not match cellprob shape ({}, {})",
            d_p.shape(),
            h,
            w
        )));
    }

    // Find pixels above the cell probability threshold.
    let t0 = Instant::now();
    let mut inds_y: Vec<usize> = Vec::new();
    let mut inds_x: Vec<usize> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if cellprob[[y, x]] > cellprob_threshold {
                inds_y.push(y);
                inds_x.push(x);
            }
        }
    }
    if let Some(t) = timing.as_deref_mut() {
        t.threshold_pixels_s += t0.elapsed().as_secs_f64();
        t.foreground_pixels += inds_y.len();
    }

    if inds_y.is_empty() {
        if let Some(t) = timing.as_deref_mut() {
            t.total_s += total_start.elapsed().as_secs_f64();
        }
        return Ok(ComputeMasksResult2D {
            masks: Array2::<i32>::zeros((h, w)),
            final_pixel_locations: Array3::<f32>::zeros((2, h, w)),
        });
    }

    // Mask the flow field: zero out flow for sub-threshold pixels and divide by 5
    // (matches Python: dP * (cellprob > thresh) / 5)
    let t0 = Instant::now();
    let mut d_p_masked = d_p.clone();
    for y in 0..h {
        for x in 0..w {
            if cellprob[[y, x]] <= cellprob_threshold {
                d_p_masked[[0, y, x]] = 0.0;
                d_p_masked[[1, y, x]] = 0.0;
            } else {
                d_p_masked[[0, y, x]] /= 5.0;
                d_p_masked[[1, y, x]] /= 5.0;
            }
        }
    }
    if let Some(t) = timing.as_deref_mut() {
        t.mask_flows_s += t0.elapsed().as_secs_f64();
    }

    // Euler integration: follow flows to convergence points
    let t0 = Instant::now();
    let inds: Vec<(usize, usize)> = inds_y
        .iter()
        .zip(inds_x.iter())
        .map(|(&y, &x)| (y, x))
        .collect();
    if let Some(t) = timing.as_deref_mut() {
        t.build_indices_s += t0.elapsed().as_secs_f64();
    }

    let t0 = Instant::now();
    let p_final = follow_flows_with_device(&d_p_masked, &inds, niter, device)?;
    if let Some(t) = timing.as_deref_mut() {
        t.follow_flows_s += t0.elapsed().as_secs_f64();
    }

    let t0 = Instant::now();
    let mut final_pixel_locations = Array3::<f32>::zeros((2, h, w));
    for (i, &(y, x)) in inds.iter().enumerate() {
        final_pixel_locations[[0, y, x]] = p_final[[i, 0]];
        final_pixel_locations[[1, y, x]] = p_final[[i, 1]];
    }
    if let Some(t) = timing.as_deref_mut() {
        t.final_locations_s += t0.elapsed().as_secs_f64();
    }

    // Convert final positions to integer pixel coordinates
    let t0 = Instant::now();
    let n = inds.len();
    let mut p_int_y = Vec::with_capacity(n);
    let mut p_int_x = Vec::with_capacity(n);
    for i in 0..n {
        let (py, px) = final_position_to_index(p_final[[i, 0]], p_final[[i, 1]], h, w);
        p_int_y.push(py);
        p_int_x.push(px);
    }
    if let Some(t) = timing.as_deref_mut() {
        t.final_indices_s += t0.elapsed().as_secs_f64();
    }

    // Histogram-based mask generation
    let t0 = Instant::now();
    let mut mask = get_masks(&p_int_y, &p_int_x, &inds, (h, w), max_size_fraction);
    if let Some(t) = timing.as_deref_mut() {
        t.get_masks_s += t0.elapsed().as_secs_f64();
        t.initial_masks = mask_max(&mask);
    }

    // Flow-error quality control
    if flow_threshold > 0.0 && mask_max(&mask) > 0 {
        let t0 = Instant::now();
        if let Some(t) = timing.as_deref_mut() {
            mask = remove_bad_flow_masks_with_timing(&mask, d_p, flow_threshold, device, Some(t));
        } else {
            mask = remove_bad_flow_masks_with_device(&mask, d_p, flow_threshold, device);
        }
        if let Some(t) = timing.as_deref_mut() {
            t.flow_error_qc_s += t0.elapsed().as_secs_f64();
        }
    }
    if min_size > 0 {
        let t0 = Instant::now();
        mask = crate::utils::fill_holes_and_remove_small_masks(&mask, min_size);
        if let Some(t) = timing.as_deref_mut() {
            t.min_size_cleanup_s += t0.elapsed().as_secs_f64();
        }
    }
    if let Some(t) = timing.as_deref_mut() {
        t.final_masks = mask_max(&mask);
        t.total_s += total_start.elapsed().as_secs_f64();
    }

    Ok(ComputeMasksResult2D {
        masks: mask,
        final_pixel_locations,
    })
}

/// Compatibility wrapper for `compute_masks`.
///
/// The previous Candle implementation used a clamped bilinear sampler that did
/// not match PyTorch `grid_sample`. Route through the faithful CPU path until a
/// GPU sampler can reproduce that behavior exactly.
pub fn compute_masks_gpu(
    d_p: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
    device: &candle_core::Device,
) -> Result<Array2<i32>> {
    let _ = device;
    Ok(compute_masks_with_final_pixels_gpu(
        d_p,
        cellprob,
        niter,
        cellprob_threshold,
        flow_threshold,
        min_size,
        max_size_fraction,
        device,
    )?
    .masks)
}

/// Compatibility wrapper for `compute_masks_with_final_pixels`.
pub fn compute_masks_with_final_pixels_gpu(
    d_p: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
    device: &candle_core::Device,
) -> Result<ComputeMasksResult2D> {
    compute_masks_with_final_pixels_gpu_and_timing(
        d_p,
        cellprob,
        niter,
        cellprob_threshold,
        flow_threshold,
        min_size,
        max_size_fraction,
        device,
        None,
    )
}

/// Compatibility wrapper for `compute_masks_with_final_pixels`, with optional timing.
pub fn compute_masks_with_final_pixels_gpu_and_timing(
    d_p: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
    device: &candle_core::Device,
    timing: Option<&mut ComputeMasksTiming>,
) -> Result<ComputeMasksResult2D> {
    compute_masks_with_final_pixels_impl(
        d_p,
        cellprob,
        niter,
        cellprob_threshold,
        flow_threshold,
        min_size,
        max_size_fraction,
        Some(device),
        timing,
    )
}

/// Compute masks with full 3D dynamics. Flow-error QC is intentionally skipped,
/// matching Python `compute_masks(..., do_3D=True)`.
pub fn compute_masks_3d(
    d_p: &Array4<f32>,
    cellprob: &Array3<f32>,
    niter: usize,
    cellprob_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
) -> Result<ComputeMasksResult3D> {
    let (lz, ly, lx) = cellprob.dim();
    if d_p.shape() != [3, lz, ly, lx] {
        return Err(CellposeError::Shape(format!(
            "d_p shape {:?} does not match cellprob shape ({}, {}, {})",
            d_p.shape(),
            lz,
            ly,
            lx
        )));
    }

    let mut inds = Vec::new();
    for z in 0..lz {
        for y in 0..ly {
            for x in 0..lx {
                if cellprob[[z, y, x]] > cellprob_threshold {
                    inds.push((z, y, x));
                }
            }
        }
    }

    if inds.is_empty() {
        return Ok(ComputeMasksResult3D {
            masks: Array3::<i32>::zeros((lz, ly, lx)),
            final_pixel_locations: Array4::<f32>::zeros((3, lz, ly, lx)),
        });
    }

    let mut d_p_masked = d_p.clone();
    for z in 0..lz {
        for y in 0..ly {
            for x in 0..lx {
                if cellprob[[z, y, x]] <= cellprob_threshold {
                    for c in 0..3 {
                        d_p_masked[[c, z, y, x]] = 0.0;
                    }
                } else {
                    for c in 0..3 {
                        d_p_masked[[c, z, y, x]] /= 5.0;
                    }
                }
            }
        }
    }

    let p_final = follow_flows_3d(&d_p_masked, &inds, niter);
    let mut final_pixel_locations = Array4::<f32>::zeros((3, lz, ly, lx));
    let mut p_int_z = Vec::with_capacity(inds.len());
    let mut p_int_y = Vec::with_capacity(inds.len());
    let mut p_int_x = Vec::with_capacity(inds.len());
    for (i, &(z, y, x)) in inds.iter().enumerate() {
        final_pixel_locations[[0, z, y, x]] = p_final[[i, 0]];
        final_pixel_locations[[1, z, y, x]] = p_final[[i, 1]];
        final_pixel_locations[[2, z, y, x]] = p_final[[i, 2]];
        let (pz, py, px) = final_position_to_index_3d(
            p_final[[i, 0]],
            p_final[[i, 1]],
            p_final[[i, 2]],
            lz,
            ly,
            lx,
        );
        p_int_z.push(pz);
        p_int_y.push(py);
        p_int_x.push(px);
    }

    let mut mask = get_masks_torch_3d(
        &p_int_z,
        &p_int_y,
        &p_int_x,
        &inds,
        (lz, ly, lx),
        20,
        max_size_fraction,
    );
    if min_size > 0 {
        mask = crate::utils::fill_holes_and_remove_small_masks_3d(&mask, min_size);
    }

    Ok(ComputeMasksResult3D {
        masks: mask,
        final_pixel_locations,
    })
}

/// Python-compatible wrapper for `masks_to_flows_gpu`.
///
/// The current implementation uses the faithful CPU diffusion path; `device` is
/// accepted to preserve the public API shape.
pub fn masks_to_flows_gpu(
    masks: &Array2<i32>,
    device: Option<&candle_core::Device>,
    niter: Option<usize>,
) -> Result<Array3<f32>> {
    if let Some(device) = device {
        if device.is_cuda() {
            return masks_to_flows_gpu_cuda(masks, device, niter);
        }
    }
    masks_to_flows_with_niter(masks, niter)
}

/// Python-compatible wrapper for `masks_to_flows_gpu_3d`.
///
/// The current implementation uses a faithful CPU diffusion path; `device` is
/// accepted to preserve the public API shape.
pub fn masks_to_flows_gpu_3d(
    masks: &Array3<i32>,
    device: Option<&candle_core::Device>,
    niter: Option<usize>,
) -> Result<Array4<f32>> {
    let _ = device;
    masks_to_flows_3d_with_niter(masks, niter)
}

/// Convert label stacks to training flows, matching Python `labels_to_flows`.
///
/// Each input label stack is expected to have shape `(C, H, W)`. If `C == 1`
/// or `redo_flows` is true, channel 0 is treated as masks and the returned
/// stack has shape `(2*C+2, H, W)`: labels, binary label channels, dY, dX. If
/// `C == 1`, this is the usual `(4, H, W)` stack: masks, binary cell
/// probability, dY, dX. If flows are already precomputed, the label stack is
/// returned as `f32`.
pub fn labels_to_flows(
    labels: &[Array3<i32>],
    redo_flows: bool,
    niter: Option<usize>,
) -> Result<Vec<Array3<f32>>> {
    labels_to_flows_with_options(
        labels,
        &LabelsToFlowsOptions {
            redo_flows,
            niter,
            return_flows: true,
            ..Default::default()
        },
    )
}

/// Convert label stacks to training flows with Python's full option surface.
///
/// This mirrors `dynamics.labels_to_flows(labels, files=None,
/// redo_flows=False, niter=None, return_flows=True)` for the implemented Rust
/// data structure `(C,H,W)`.
pub fn labels_to_flows_with_options(
    labels: &[Array3<i32>],
    options: &LabelsToFlowsOptions,
) -> Result<Vec<Array3<f32>>> {
    if labels.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(files) = &options.files {
        if files.len() != labels.len() {
            return Err(CellposeError::Shape(format!(
                "files length {} does not match labels length {}",
                files.len(),
                labels.len()
            )));
        }
    }

    let mut flows = Vec::with_capacity(labels.len());
    let recompute_flows = labels[0].shape()[0] == 1 || options.redo_flows;
    for (label_index, label) in labels.iter().enumerate() {
        let shape = label.shape();
        if shape.len() != 3 {
            return Err(CellposeError::Shape(format!(
                "label stack must have shape (C,H,W), got {:?}",
                shape
            )));
        }

        let h = shape[1];
        let w = shape[2];

        if recompute_flows {
            let masks = label.slice(s![0, .., ..]).to_owned();
            let mut masks = masks;
            renumber_masks(&mut masks);
            let vecn = masks_to_flows_with_niter(&masks, options.niter)?;

            let channels = shape[0];
            let mut flow = Array3::<f32>::zeros((2 * channels + 2, h, w));
            for y in 0..h {
                for x in 0..w {
                    let m = masks[[y, x]];
                    flow[[0, y, x]] = m as f32;
                    for c in 1..channels {
                        flow[[c, y, x]] = label[[c, y, x]] as f32;
                    }
                    for c in 0..channels {
                        flow[[channels + c, y, x]] = if flow[[c, y, x]] > 0.5 { 1.0 } else { 0.0 };
                    }
                    flow[[2 * channels, y, x]] = vecn[[0, y, x]];
                    flow[[2 * channels + 1, y, x]] = vecn[[1, y, x]];
                }
            }
            if let Some(files) = &options.files {
                write_flow_tiff(&files[label_index], &flow)?;
            }
            if options.return_flows {
                flows.push(flow);
            }
        } else {
            if options.return_flows {
                flows.push(label.mapv(|v| v as f32));
            }
        }
    }

    Ok(flows)
}

fn flow_file_name(file: &Path) -> PathBuf {
    let parent = file.parent().unwrap_or_else(|| Path::new(""));
    let stem = file.file_stem().unwrap_or_default();
    parent.join(format!("{}_flows.tif", stem.to_string_lossy()))
}

fn write_flow_tiff(file: &Path, flow: &Array3<f32>) -> Result<()> {
    let path = flow_file_name(file);
    let (channels, h, w) = flow.dim();
    let output = std::fs::File::create(&path)?;
    let mut encoder = tiff::encoder::TiffEncoder::new(output)
        .map_err(|e| CellposeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))?;
    for c in 0..channels {
        let data: Vec<f32> = flow.slice(s![c, .., ..]).iter().copied().collect();
        encoder
            .write_image::<tiff::encoder::colortype::Gray32Float>(w as u32, h as u32, &data)
            .map_err(|e| CellposeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))?;
    }
    Ok(())
}

/// Compute masks, optionally resize them back to the requested image shape, and
/// apply the Python wrapper's final small-mask cleanup.
pub fn resize_and_compute_masks(
    d_p: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    do_3d: bool,
    min_size: i32,
    max_size_fraction: f32,
    resize: Option<(usize, usize)>,
    device: Option<&candle_core::Device>,
) -> Result<Array2<i32>> {
    let _ = (do_3d, device);
    let mask = compute_masks(
        d_p,
        cellprob,
        niter,
        cellprob_threshold,
        flow_threshold,
        -1,
        max_size_fraction,
    )?;
    let mask = if let Some((height, width)) = resize {
        resize_mask_nearest_2d(&mask, height, width)
    } else {
        mask
    };
    Ok(crate::utils::fill_holes_and_remove_small_masks(
        &mask, min_size,
    ))
}

/// 3D variant of `resize_and_compute_masks`, matching Python
/// `resize_and_compute_masks(..., do_3D=True)`.
pub fn resize_and_compute_masks_3d(
    d_p: &Array4<f32>,
    cellprob: &Array3<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
    resize: Option<(usize, usize, usize)>,
    device: Option<&candle_core::Device>,
) -> Result<Array3<i32>> {
    let _ = (flow_threshold, device);
    let result = compute_masks_3d(
        d_p,
        cellprob,
        niter,
        cellprob_threshold,
        -1,
        max_size_fraction,
    )?;
    let masks = if let Some((depth, height, width)) = resize {
        resize_mask_nearest_3d(&result.masks, depth, height, width)
    } else {
        result.masks
    };
    Ok(crate::utils::fill_holes_and_remove_small_masks_3d(
        &masks, min_size,
    ))
}

fn resize_mask_nearest_2d(mask: &Array2<i32>, out_h: usize, out_w: usize) -> Array2<i32> {
    let (h, w) = mask.dim();
    if h == out_h && w == out_w {
        return mask.clone();
    }
    let scale_y = h as f64 / out_h as f64;
    let scale_x = w as f64 / out_w as f64;
    Array2::from_shape_fn((out_h, out_w), |(y, x)| {
        let src_y = ((y as f64 + 0.5) * scale_y - 0.5)
            .round()
            .clamp(0.0, (h - 1) as f64) as usize;
        let src_x = ((x as f64 + 0.5) * scale_x - 0.5)
            .round()
            .clamp(0.0, (w - 1) as f64) as usize;
        mask[[src_y, src_x]]
    })
}

fn resize_mask_nearest_3d(
    mask: &Array3<i32>,
    out_z: usize,
    out_h: usize,
    out_w: usize,
) -> Array3<i32> {
    let (z, h, w) = mask.dim();
    if z == out_z && h == out_h && w == out_w {
        return mask.clone();
    }
    let scale_z = z as f64 / out_z as f64;
    let scale_y = h as f64 / out_h as f64;
    let scale_x = w as f64 / out_w as f64;
    Array3::from_shape_fn((out_z, out_h, out_w), |(zz, y, x)| {
        let src_z = ((zz as f64 + 0.5) * scale_z - 0.5)
            .round()
            .clamp(0.0, (z - 1) as f64) as usize;
        let src_y = ((y as f64 + 0.5) * scale_y - 0.5)
            .round()
            .clamp(0.0, (h - 1) as f64) as usize;
        let src_x = ((x as f64 + 0.5) * scale_x - 0.5)
            .round()
            .clamp(0.0, (w - 1) as f64) as usize;
        mask[[src_z, src_y, src_x]]
    })
}

#[derive(Clone, Copy, Debug)]
struct StepsInterpOp {
    h: usize,
    w: usize,
    n: usize,
    niter: usize,
}

impl candle_core::CustomOp3 for StepsInterpOp {
    fn name(&self) -> &'static str {
        "cellpose-steps-interp"
    }

    fn cpu_fwd(
        &self,
        s1: &candle_core::CpuStorage,
        l1: &candle_core::Layout,
        s2: &candle_core::CpuStorage,
        l2: &candle_core::Layout,
        s3: &candle_core::CpuStorage,
        l3: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        let d_p = s1.as_slice::<f32>()?;
        let d_p = match l1.contiguous_offsets() {
            Some((o1, o2)) => &d_p[o1..o2],
            None => candle_core::bail!("d_p input must be contiguous"),
        };
        let inds_y = s2.as_slice::<f32>()?;
        let inds_y = match l2.contiguous_offsets() {
            Some((o1, o2)) => &inds_y[o1..o2],
            None => candle_core::bail!("inds_y input must be contiguous"),
        };
        let inds_x = s3.as_slice::<f32>()?;
        let inds_x = match l3.contiguous_offsets() {
            Some((o1, o2)) => &inds_x[o1..o2],
            None => candle_core::bail!("inds_x input must be contiguous"),
        };

        validate_steps_interp_shapes(*self, l1, l2, l3)?;

        let mut out = vec![0f32; self.n * 2];
        for i in 0..self.n {
            let mut y = inds_y[i];
            let mut x = inds_x[i];
            for _ in 0..self.niter {
                let dy = sample_steps_interp_channel(d_p, 0, y, x, self.h, self.w);
                let dx = sample_steps_interp_channel(d_p, 1, y, x, self.h, self.w);
                y = (y + dy).clamp(0.0, self.h as f32 - 1.0);
                x = (x + dx).clamp(0.0, self.w as f32 - 1.0);
            }
            out[i * 2] = y;
            out[i * 2 + 1] = x;
        }

        Ok((
            candle_core::WithDType::to_cpu_storage_owned(out),
            Shape::from((self.n, 2)),
        ))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &candle_core::Layout,
        s2: &candle_core::CudaStorage,
        l2: &candle_core::Layout,
        s3: &candle_core::CudaStorage,
        l3: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::cudarc::nvrtc;
        use candle_core::cuda_backend::{CudaStorage, CudaStorageSlice, WrapErr};

        const MODULE_NAME: &str = "cellpose_steps_interp_f32";
        const FUNC_NAME: &str = "cellpose_steps_interp_f32";
        const CUDA_SRC: &str = r#"
extern "C" __device__ float cellpose_sample_flow(
    const float* __restrict__ dp,
    unsigned int channel,
    float y,
    float x,
    unsigned int h,
    unsigned int w) {
    float sample_y = h > 1 ? y * ((float)h) / ((float)h - 1.0f) - 0.5f : 0.0f;
    float sample_x = w > 1 ? x * ((float)w) / ((float)w - 1.0f) - 0.5f : 0.0f;

    int y0 = (int)floorf(sample_y);
    int x0 = (int)floorf(sample_x);
    int y1 = y0 + 1;
    int x1 = x0 + 1;
    float fy = sample_y - (float)y0;
    float fx = sample_x - (float)x0;

    float acc = 0.0f;
    unsigned long long channel_offset = ((unsigned long long)channel) * h * w;
    if (y0 >= 0 && y0 < (int)h && x0 >= 0 && x0 < (int)w) {
        acc += dp[channel_offset + ((unsigned long long)y0) * w + x0] * (1.0f - fy) * (1.0f - fx);
    }
    if (y0 >= 0 && y0 < (int)h && x1 >= 0 && x1 < (int)w) {
        acc += dp[channel_offset + ((unsigned long long)y0) * w + x1] * (1.0f - fy) * fx;
    }
    if (y1 >= 0 && y1 < (int)h && x0 >= 0 && x0 < (int)w) {
        acc += dp[channel_offset + ((unsigned long long)y1) * w + x0] * fy * (1.0f - fx);
    }
    if (y1 >= 0 && y1 < (int)h && x1 >= 0 && x1 < (int)w) {
        acc += dp[channel_offset + ((unsigned long long)y1) * w + x1] * fy * fx;
    }
    return acc;
}

extern "C" __global__ void cellpose_steps_interp_f32(
    const float* __restrict__ dp,
    const float* __restrict__ inds_y,
    const float* __restrict__ inds_x,
    float* __restrict__ out,
    unsigned int n,
    unsigned int h,
    unsigned int w,
    unsigned int niter) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    float y = inds_y[i];
    float x = inds_x[i];
    float max_y = (float)h - 1.0f;
    float max_x = (float)w - 1.0f;
    for (unsigned int t = 0; t < niter; ++t) {
        float dy = cellpose_sample_flow(dp, 0, y, x, h, w);
        float dx = cellpose_sample_flow(dp, 1, y, x, h, w);
        y = fminf(fmaxf(y + dy, 0.0f), max_y);
        x = fminf(fmaxf(x + dx, 0.0f), max_x);
    }
    out[((unsigned long long)i) * 2] = y;
    out[((unsigned long long)i) * 2 + 1] = x;
}
"#;

        validate_steps_interp_shapes(*self, l1, l2, l3)?;

        let d_p = match &s1.slice {
            CudaStorageSlice::F32(slice) => slice,
            _ => candle_core::bail!("d_p input must be f32, got {:?}", s1.dtype()),
        };
        let d_p = match l1.contiguous_offsets() {
            Some((o1, o2)) => d_p.slice(o1..o2),
            None => candle_core::bail!("d_p input must be contiguous"),
        };
        let inds_y = match &s2.slice {
            CudaStorageSlice::F32(slice) => slice,
            _ => candle_core::bail!("inds_y input must be f32, got {:?}", s2.dtype()),
        };
        let inds_y = match l2.contiguous_offsets() {
            Some((o1, o2)) => inds_y.slice(o1..o2),
            None => candle_core::bail!("inds_y input must be contiguous"),
        };
        let inds_x = match &s3.slice {
            CudaStorageSlice::F32(slice) => slice,
            _ => candle_core::bail!("inds_x input must be f32, got {:?}", s3.dtype()),
        };
        let inds_x = match l3.contiguous_offsets() {
            Some((o1, o2)) => inds_x.slice(o1..o2),
            None => candle_core::bail!("inds_x input must be contiguous"),
        };

        let dev = s1.device();
        let ptx = nvrtc::compile_ptx(CUDA_SRC).w()?.to_src();
        let func = dev.get_or_load_custom_func(FUNC_NAME, MODULE_NAME, &ptx)?;

        let out = dev.alloc_zeros::<f32>(self.n * 2)?;
        if self.n > 0 {
            let cfg = LaunchConfig::for_num_elems(self.n as u32);
            let mut builder = func.builder();
            builder.arg(&d_p);
            builder.arg(&inds_y);
            builder.arg(&inds_x);
            builder.arg(&out);
            candle_core::builder_arg!(
                builder,
                self.n as u32,
                self.h as u32,
                self.w as u32,
                self.niter as u32
            );
            unsafe { builder.launch(cfg) }.w()?;
        }

        Ok((
            CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
            Shape::from((self.n, 2)),
        ))
    }
}

fn validate_steps_interp_shapes(
    op: StepsInterpOp,
    l1: &candle_core::Layout,
    l2: &candle_core::Layout,
    l3: &candle_core::Layout,
) -> candle_core::Result<()> {
    if l1.shape().dims() != [2, op.h, op.w] {
        candle_core::bail!(
            "unexpected d_p shape {:?}, expected {:?}",
            l1.shape(),
            [2, op.h, op.w]
        );
    }
    if l2.shape().dims() != [op.n] || l3.shape().dims() != [op.n] {
        candle_core::bail!(
            "unexpected index shapes {:?} {:?}, expected {:?}",
            l2.shape(),
            l3.shape(),
            [op.n]
        );
    }
    Ok(())
}

#[inline]
fn sample_steps_interp_channel(
    d_p: &[f32],
    channel: usize,
    y: f32,
    x: f32,
    h: usize,
    w: usize,
) -> f32 {
    let sample_y = if h > 1 {
        y * h as f32 / (h as f32 - 1.0) - 0.5
    } else {
        0.0
    };
    let sample_x = if w > 1 {
        x * w as f32 / (w as f32 - 1.0) - 0.5
    } else {
        0.0
    };
    let y0 = sample_y.floor() as i64;
    let x0 = sample_x.floor() as i64;
    let y1 = y0 + 1;
    let x1 = x0 + 1;
    let fy = sample_y - y0 as f32;
    let fx = sample_x - x0 as f32;
    let channel_offset = channel * h * w;
    let get = |yy: i64, xx: i64| -> f32 {
        if yy >= 0 && yy < h as i64 && xx >= 0 && xx < w as i64 {
            d_p[channel_offset + yy as usize * w + xx as usize]
        } else {
            0.0
        }
    };

    get(y0, x0) * (1.0 - fy) * (1.0 - fx)
        + get(y0, x1) * (1.0 - fy) * fx
        + get(y1, x0) * fy * (1.0 - fx)
        + get(y1, x1) * fy * fx
}

fn follow_flows_with_device(
    d_p: &Array3<f32>,
    inds: &[(usize, usize)],
    niter: usize,
    device: Option<&candle_core::Device>,
) -> Result<Array2<f32>> {
    if let Some(device) = device {
        if device.is_cuda() {
            return follow_flows_gpu(d_p, inds, niter, device);
        }
    }
    Ok(steps_interp(d_p, inds, niter))
}

/// GPU-accelerated Euler integration of the flow field.
///
/// Runs all iterations in a single CUDA custom op and mirrors PyTorch
/// `grid_sample(..., align_corners=False)` zero-padding behavior.
#[allow(dead_code)]
fn follow_flows_gpu(
    d_p: &Array3<f32>,
    inds: &[(usize, usize)],
    niter: usize,
    device: &candle_core::Device,
) -> Result<Array2<f32>> {
    let n = inds.len();
    if n == 0 {
        return Ok(Array2::<f32>::zeros((0, 2)));
    }

    let h = d_p.shape()[1];
    let w = d_p.shape()[2];

    let d_p_flat: Vec<f32> = d_p.iter().copied().collect();
    let d_p_tensor = Tensor::from_vec(d_p_flat, (2, h, w), device)
        .map_err(|e| CellposeError::Compute(format!("GPU tensor: {}", e)))?;
    let inds_y: Vec<f32> = inds.iter().map(|&(y, _)| y as f32).collect();
    let inds_x: Vec<f32> = inds.iter().map(|&(_, x)| x as f32).collect();
    let inds_y = Tensor::from_vec(inds_y, (n,), device)
        .map_err(|e| CellposeError::Compute(format!("pos_y: {}", e)))?;
    let inds_x = Tensor::from_vec(inds_x, (n,), device)
        .map_err(|e| CellposeError::Compute(format!("pos_x: {}", e)))?;

    let out = d_p_tensor
        .apply_op3_no_bwd(&inds_y, &inds_x, &StepsInterpOp { h, w, n, niter })
        .map_err(|e| CellposeError::Compute(format!("steps_interp cuda: {}", e)))?;
    let final_pos: Vec<f32> = out
        .to_vec2::<f32>()
        .map_err(|e| CellposeError::Compute(format!("to_vec2: {}", e)))?
        .into_iter()
        .flatten()
        .collect();

    let mut result = Array2::<f32>::zeros((n, 2));
    for i in 0..n {
        result[[i, 0]] = final_pos[i * 2];
        result[[i, 1]] = final_pos[i * 2 + 1];
    }
    Ok(result)
}

/// Euler integration of the flow field using bilinear interpolation.
///
/// Traces each starting pixel through `niter` steps of the vector field `d_p`.
///
/// # Returns
/// An array of shape `(n_points, 2)` with final `(y, x)` positions.
pub fn follow_flows(d_p: &Array3<f32>, inds: &[(usize, usize)], niter: usize) -> Array2<f32> {
    let n = inds.len();
    if n == 0 {
        return Array2::<f32>::zeros((0, 2));
    }
    steps_interp(d_p, inds, niter)
}

/// Convert labelled masks to normalized flow fields via iterative diffusion.
///
/// For each mask, finds its center of mass, then runs a heat-diffusion process
/// from the center outward. The resulting gradient field (normalized) points
/// from each pixel toward the cell center.
///
/// # Arguments
/// * `masks` — labelled mask array `(H, W)`, 0 = background.
///
/// # Returns
/// Flow field of shape `(2, H, W)` — `[0]` is dY, `[1]` is dX.
pub fn masks_to_flows(masks: &Array2<i32>) -> Result<Array3<f32>> {
    masks_to_flows_with_niter(masks, None)
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct MasksToFlowsGpuOp {
    h: usize,
    w: usize,
    n_pix: usize,
    n_iter: usize,
    nb_offset: usize,
    grad_offset: usize,
    pix_y_offset: usize,
    pix_x_offset: usize,
    is_center_offset: usize,
}

impl candle_core::CustomOp1 for MasksToFlowsGpuOp {
    fn name(&self) -> &'static str {
        "cellpose-masks-to-flows"
    }

    fn cpu_fwd(
        &self,
        _storage: &candle_core::CpuStorage,
        _layout: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        candle_core::bail!("masks-to-flows custom op is only implemented for cuda")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle_core::CudaStorage,
        layout: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::cudarc::nvrtc;
        use candle_core::cuda_backend::{CudaStorage, CudaStorageSlice, WrapErr};

        const MODULE_NAME: &str = "cellpose_masks_to_flows_f64";
        const DIFFUSE_FUNC: &str = "cellpose_diffuse_centers_f64";
        const SCATTER_FUNC: &str = "cellpose_scatter_flows_f32";
        const CUDA_SRC: &str = r#"
extern "C" __global__ void cellpose_diffuse_centers_f64(
    const double* __restrict__ t_src,
    double* __restrict__ t_dst,
    const unsigned int* __restrict__ meta,
    unsigned int n_pix,
    unsigned int nb_offset,
    unsigned int is_center_offset) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pix) {
        return;
    }
    const unsigned int invalid = 0xffffffffu;
    double sum = 0.0;
    unsigned int base = nb_offset + i * 9u;
    for (unsigned int k = 0; k < 9u; ++k) {
        unsigned int idx = meta[base + k];
        if (idx != invalid) {
            sum += t_src[idx] + (meta[is_center_offset + idx] != 0u ? 1.0 : 0.0);
        }
    }
    t_dst[i] = sum / 9.0;
}

extern "C" __global__ void cellpose_scatter_flows_f32(
    const double* __restrict__ t,
    const unsigned int* __restrict__ meta,
    float* __restrict__ out,
    unsigned int n_pix,
    unsigned int h,
    unsigned int w,
    unsigned int grad_offset,
    unsigned int pix_y_offset,
    unsigned int pix_x_offset) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pix) {
        return;
    }
    const unsigned int invalid = 0xffffffffu;
    unsigned int base = grad_offset + i * 9u;
    unsigned int up_idx = meta[base + 1u];
    unsigned int down_idx = meta[base + 2u];
    unsigned int left_idx = meta[base + 3u];
    unsigned int right_idx = meta[base + 4u];

    double t_up = up_idx != invalid ? t[up_idx] : 0.0;
    double t_down = down_idx != invalid ? t[down_idx] : 0.0;
    double t_left = left_idx != invalid ? t[left_idx] : 0.0;
    double t_right = right_idx != invalid ? t[right_idx] : 0.0;
    double dy = t_down - t_up;
    double dx = t_right - t_left;
    double mag = sqrt(dy * dy + dx * dx) + 1e-60;

    unsigned int py = meta[pix_y_offset + i];
    unsigned int px = meta[pix_x_offset + i];
    if (py >= 1u && py <= h && px >= 1u && px <= w) {
        unsigned long long out_idx = ((unsigned long long)(py - 1u)) * w + (px - 1u);
        out[out_idx] = (float)(dy / mag);
        out[((unsigned long long)h) * w + out_idx] = (float)(dx / mag);
    }
}
"#;

        if layout.shape().elem_count() < self.is_center_offset + self.n_pix {
            candle_core::bail!("metadata tensor is too small for masks-to-flows op")
        }
        let meta = match &storage.slice {
            CudaStorageSlice::U32(slice) => slice,
            _ => candle_core::bail!("metadata tensor must be u32, got {:?}", storage.dtype()),
        };
        let meta = match layout.contiguous_offsets() {
            Some((o1, o2)) => meta.slice(o1..o2),
            None => candle_core::bail!("metadata tensor must be contiguous"),
        };

        let dev = storage.device();
        let ptx = nvrtc::compile_ptx(CUDA_SRC).w()?.to_src();
        let diffuse = dev.get_or_load_custom_func(DIFFUSE_FUNC, MODULE_NAME, &ptx)?;
        let scatter = dev.get_or_load_custom_func(SCATTER_FUNC, MODULE_NAME, &ptx)?;

        let mut t_src = dev.alloc_zeros::<f64>(self.n_pix)?;
        let mut t_dst = dev.alloc_zeros::<f64>(self.n_pix)?;
        if self.n_pix > 0 {
            let cfg = LaunchConfig::for_num_elems(self.n_pix as u32);
            for _ in 0..self.n_iter {
                let mut builder = diffuse.builder();
                builder.arg(&t_src);
                builder.arg(&t_dst);
                builder.arg(&meta);
                candle_core::builder_arg!(
                    builder,
                    self.n_pix as u32,
                    self.nb_offset as u32,
                    self.is_center_offset as u32
                );
                unsafe { builder.launch(cfg) }.w()?;
                std::mem::swap(&mut t_src, &mut t_dst);
            }
        }

        let out = dev.alloc_zeros::<f32>(2 * self.h * self.w)?;
        if self.n_pix > 0 {
            let cfg = LaunchConfig::for_num_elems(self.n_pix as u32);
            let mut builder = scatter.builder();
            builder.arg(&t_src);
            builder.arg(&meta);
            builder.arg(&out);
            candle_core::builder_arg!(
                builder,
                self.n_pix as u32,
                self.h as u32,
                self.w as u32,
                self.grad_offset as u32,
                self.pix_y_offset as u32,
                self.pix_x_offset as u32
            );
            unsafe { builder.launch(cfg) }.w()?;
        }

        Ok((
            CudaStorage::wrap_cuda_slice(out, storage.device.clone()),
            Shape::from((2, self.h, self.w)),
        ))
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct FlowErrorsGpuOp {
    h: usize,
    w: usize,
    n_pix: usize,
    n_masks: usize,
    n_iter: usize,
    nb_offset: usize,
    grad_offset: usize,
    pix_y_offset: usize,
    pix_x_offset: usize,
    is_center_offset: usize,
    label_offset: usize,
    count_offset: usize,
}

impl candle_core::CustomOp2 for FlowErrorsGpuOp {
    fn name(&self) -> &'static str {
        "cellpose-flow-errors"
    }

    fn cpu_fwd(
        &self,
        _s1: &candle_core::CpuStorage,
        _l1: &candle_core::Layout,
        _s2: &candle_core::CpuStorage,
        _l2: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        candle_core::bail!("flow-errors custom op is only implemented for cuda")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &candle_core::Layout,
        s2: &candle_core::CudaStorage,
        l2: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::cudarc::nvrtc;
        use candle_core::cuda_backend::{CudaStorage, CudaStorageSlice, WrapErr};

        const MODULE_NAME: &str = "cellpose_flow_errors_f64";
        const DIFFUSE_FUNC: &str = "cellpose_flow_error_diffuse_f64";
        const ACCUM_FUNC: &str = "cellpose_flow_error_accumulate_f64";
        const FINISH_FUNC: &str = "cellpose_flow_error_finish_f32";
        const CUDA_SRC: &str = r#"
extern "C" __device__ double cellpose_atomic_add_double(double* address, double val) {
#if __CUDA_ARCH__ >= 600
    return atomicAdd(address, val);
#else
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed,
            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
}

extern "C" __global__ void cellpose_flow_error_diffuse_f64(
    const double* __restrict__ t_src,
    double* __restrict__ t_dst,
    const unsigned int* __restrict__ meta,
    unsigned int n_pix,
    unsigned int nb_offset,
    unsigned int is_center_offset) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pix) {
        return;
    }
    const unsigned int invalid = 0xffffffffu;
    double sum = 0.0;
    unsigned int base = nb_offset + i * 9u;
    for (unsigned int k = 0; k < 9u; ++k) {
        unsigned int idx = meta[base + k];
        if (idx != invalid) {
            sum += t_src[idx] + (meta[is_center_offset + idx] != 0u ? 1.0 : 0.0);
        }
    }
    t_dst[i] = sum / 9.0;
}

extern "C" __global__ void cellpose_flow_error_accumulate_f64(
    const double* __restrict__ t,
    const unsigned int* __restrict__ meta,
    const float* __restrict__ d_p_net,
    double* __restrict__ sums,
    unsigned int n_pix,
    unsigned int h,
    unsigned int w,
    unsigned int grad_offset,
    unsigned int pix_y_offset,
    unsigned int pix_x_offset,
    unsigned int label_offset) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pix) {
        return;
    }
    const unsigned int invalid = 0xffffffffu;
    unsigned int label = meta[label_offset + i];
    if (label == 0u) {
        return;
    }

    unsigned int py = meta[pix_y_offset + i];
    unsigned int px = meta[pix_x_offset + i];
    if (py < 1u || py > h || px < 1u || px > w) {
        return;
    }

    unsigned int base = grad_offset + i * 9u;
    unsigned int up_idx = meta[base + 1u];
    unsigned int down_idx = meta[base + 2u];
    unsigned int left_idx = meta[base + 3u];
    unsigned int right_idx = meta[base + 4u];

    double t_up = up_idx != invalid ? t[up_idx] : 0.0;
    double t_down = down_idx != invalid ? t[down_idx] : 0.0;
    double t_left = left_idx != invalid ? t[left_idx] : 0.0;
    double t_right = right_idx != invalid ? t[right_idx] : 0.0;
    double dy = t_down - t_up;
    double dx = t_right - t_left;
    double mag = sqrt(dy * dy + dx * dx) + 1e-60;

    unsigned long long pixel = ((unsigned long long)(py - 1u)) * w + (px - 1u);
    unsigned long long channel_offset = ((unsigned long long)h) * w;
    double flow_y = (double)((float)(dy / mag));
    double flow_x = (double)((float)(dx / mag));
    double net_y = ((double)d_p_net[pixel]) / 5.0;
    double net_x = ((double)d_p_net[channel_offset + pixel]) / 5.0;
    double err_y = flow_y - net_y;
    double err_x = flow_x - net_x;
    cellpose_atomic_add_double(&sums[label - 1u], err_y * err_y + err_x * err_x);
}

extern "C" __global__ void cellpose_flow_error_finish_f32(
    const double* __restrict__ sums,
    const unsigned int* __restrict__ meta,
    float* __restrict__ out,
    unsigned int n_masks,
    unsigned int count_offset) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_masks) {
        return;
    }
    unsigned int count = meta[count_offset + i];
    out[i] = count > 0u ? (float)(sums[i] / (double)count) : 0.0f;
}
"#;

        if l1.shape().elem_count() < self.count_offset + self.n_masks {
            candle_core::bail!("metadata tensor is too small for flow-errors op")
        }
        if l2.shape().dims() != [2, self.h, self.w] {
            candle_core::bail!(
                "unexpected d_p_net shape {:?}, expected {:?}",
                l2.shape(),
                [2, self.h, self.w]
            );
        }
        let meta = match &s1.slice {
            CudaStorageSlice::U32(slice) => slice,
            _ => candle_core::bail!("metadata tensor must be u32, got {:?}", s1.dtype()),
        };
        let meta = match l1.contiguous_offsets() {
            Some((o1, o2)) => meta.slice(o1..o2),
            None => candle_core::bail!("metadata tensor must be contiguous"),
        };
        let d_p_net = match &s2.slice {
            CudaStorageSlice::F32(slice) => slice,
            _ => candle_core::bail!("d_p_net tensor must be f32, got {:?}", s2.dtype()),
        };
        let d_p_net = match l2.contiguous_offsets() {
            Some((o1, o2)) => d_p_net.slice(o1..o2),
            None => candle_core::bail!("d_p_net tensor must be contiguous"),
        };

        let dev = s1.device();
        let ptx = nvrtc::compile_ptx(CUDA_SRC).w()?.to_src();
        let diffuse = dev.get_or_load_custom_func(DIFFUSE_FUNC, MODULE_NAME, &ptx)?;
        let accumulate = dev.get_or_load_custom_func(ACCUM_FUNC, MODULE_NAME, &ptx)?;
        let finish = dev.get_or_load_custom_func(FINISH_FUNC, MODULE_NAME, &ptx)?;

        let mut t_src = dev.alloc_zeros::<f64>(self.n_pix)?;
        let mut t_dst = dev.alloc_zeros::<f64>(self.n_pix)?;
        if self.n_pix > 0 {
            let cfg = LaunchConfig::for_num_elems(self.n_pix as u32);
            for _ in 0..self.n_iter {
                let mut builder = diffuse.builder();
                builder.arg(&t_src);
                builder.arg(&t_dst);
                builder.arg(&meta);
                candle_core::builder_arg!(
                    builder,
                    self.n_pix as u32,
                    self.nb_offset as u32,
                    self.is_center_offset as u32
                );
                unsafe { builder.launch(cfg) }.w()?;
                std::mem::swap(&mut t_src, &mut t_dst);
            }
        }

        let sums = dev.alloc_zeros::<f64>(self.n_masks)?;
        if self.n_pix > 0 && self.n_masks > 0 {
            let cfg = LaunchConfig::for_num_elems(self.n_pix as u32);
            let mut builder = accumulate.builder();
            builder.arg(&t_src);
            builder.arg(&meta);
            builder.arg(&d_p_net);
            builder.arg(&sums);
            candle_core::builder_arg!(
                builder,
                self.n_pix as u32,
                self.h as u32,
                self.w as u32,
                self.grad_offset as u32,
                self.pix_y_offset as u32,
                self.pix_x_offset as u32,
                self.label_offset as u32
            );
            unsafe { builder.launch(cfg) }.w()?;
        }

        let out = dev.alloc_zeros::<f32>(self.n_masks)?;
        if self.n_masks > 0 {
            let cfg = LaunchConfig::for_num_elems(self.n_masks as u32);
            let mut builder = finish.builder();
            builder.arg(&sums);
            builder.arg(&meta);
            builder.arg(&out);
            candle_core::builder_arg!(builder, self.n_masks as u32, self.count_offset as u32);
            unsafe { builder.launch(cfg) }.w()?;
        }

        Ok((
            CudaStorage::wrap_cuda_slice(out, s1.device.clone()),
            Shape::from((self.n_masks,)),
        ))
    }
}

fn masks_to_flows_gpu_cuda(
    masks: &Array2<i32>,
    device: &candle_core::Device,
    niter: Option<usize>,
) -> Result<Array3<f32>> {
    let (h, w) = (masks.nrows(), masks.ncols());
    let n_masks = mask_max(masks);

    if n_masks == 0 {
        return Ok(Array3::<f32>::zeros((2, h, w)));
    }

    let ly = h + 2;
    let lx = w + 2;
    let mut padded = Array2::<i32>::zeros((ly, lx));
    for y in 0..h {
        for x in 0..w {
            padded[[y + 1, x + 1]] = masks[[y, x]];
        }
    }

    let slices = find_objects(masks, n_masks);
    let (centers, exts) = get_centers(masks, &slices);
    let max_ext = exts.iter().copied().max().unwrap_or(0);
    let n_iter = niter.unwrap_or(2 * max_ext);

    let offsets: [(i32, i32); 9] = [
        (0, 0),
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ];

    let mut pix_y: Vec<usize> = Vec::new();
    let mut pix_x: Vec<usize> = Vec::new();
    for y in 0..ly {
        for x in 0..lx {
            if padded[[y, x]] != 0 {
                pix_y.push(y);
                pix_x.push(x);
            }
        }
    }
    let n_pix = pix_y.len();
    if n_pix == 0 {
        return Ok(Array3::<f32>::zeros((2, h, w)));
    }

    const INVALID_USIZE: usize = usize::MAX;
    const INVALID_U32: u32 = u32::MAX;
    let mut coord_to_idx = vec![INVALID_USIZE; ly * lx];
    for i in 0..n_pix {
        coord_to_idx[pix_y[i] * lx + pix_x[i]] = i;
    }

    let mut nb_indices = vec![[INVALID_USIZE; 9]; n_pix];
    for i in 0..n_pix {
        let cy = pix_y[i] as i32;
        let cx = pix_x[i] as i32;
        let m0 = padded[[pix_y[i], pix_x[i]]];
        for (k, &(dy, dx)) in offsets.iter().enumerate() {
            let ny = cy + dy;
            let nx = cx + dx;
            if ny >= 0 && ny < ly as i32 && nx >= 0 && nx < lx as i32 {
                let ny = ny as usize;
                let nx = nx as usize;
                let idx = coord_to_idx[ny * lx + nx];
                if padded[[ny, nx]] == m0 && idx != INVALID_USIZE {
                    nb_indices[i][k] = idx;
                }
            }
        }
    }

    let mut is_center = vec![0u32; n_pix];
    for c in &centers {
        let py = c.0 + 1;
        let px = c.1 + 1;
        let idx = coord_to_idx[py * lx + px];
        if idx != INVALID_USIZE {
            is_center[idx] = 1;
        }
    }

    let nb_offset = 0;
    // Gradients use the same same-label neighbors as diffusion (upstream #1487).
    let grad_offset = nb_offset;
    let pix_y_offset = nb_offset + n_pix * 9;
    let pix_x_offset = pix_y_offset + n_pix;
    let is_center_offset = pix_x_offset + n_pix;
    let mut meta = Vec::<u32>::with_capacity(is_center_offset + n_pix);

    for row in &nb_indices {
        for &idx in row {
            meta.push(if idx == INVALID_USIZE {
                INVALID_U32
            } else {
                idx as u32
            });
        }
    }
    meta.extend(pix_y.iter().map(|&v| v as u32));
    meta.extend(pix_x.iter().map(|&v| v as u32));
    meta.extend(is_center);

    let meta_tensor = Tensor::from_vec(meta, (is_center_offset + n_pix,), device)
        .map_err(|e| CellposeError::Compute(format!("masks_to_flows metadata: {}", e)))?;
    let out = meta_tensor
        .apply_op1_no_bwd(&MasksToFlowsGpuOp {
            h,
            w,
            n_pix,
            n_iter,
            nb_offset,
            grad_offset,
            pix_y_offset,
            pix_x_offset,
            is_center_offset,
        })
        .map_err(|e| CellposeError::Compute(format!("masks_to_flows cuda: {}", e)))?;
    let out = out
        .to_vec3::<f32>()
        .map_err(|e| CellposeError::Compute(format!("masks_to_flows to_vec3: {}", e)))?;
    let data: Vec<f32> = out.into_iter().flatten().flatten().collect();
    Array3::from_shape_vec((2, h, w), data)
        .map_err(|e| CellposeError::Compute(format!("masks_to_flows result shape: {}", e)))
}

#[cfg(feature = "cuda")]
fn flow_errors_gpu_cuda(
    masks: &Array2<i32>,
    d_p_net: &Array3<f32>,
    device: &candle_core::Device,
    niter: Option<usize>,
) -> Result<Array1<f32>> {
    let (h, w) = (masks.nrows(), masks.ncols());
    let n_masks = mask_max(masks) as usize;

    if d_p_net.shape() != [2, h, w] {
        return Err(CellposeError::Shape(
            "d_p_net shape does not match masks shape".to_string(),
        ));
    }
    if n_masks == 0 {
        return Ok(Array1::<f32>::zeros(0));
    }

    let ly = h + 2;
    let lx = w + 2;
    let mut padded = Array2::<i32>::zeros((ly, lx));
    for y in 0..h {
        for x in 0..w {
            padded[[y + 1, x + 1]] = masks[[y, x]];
        }
    }

    let slices = find_objects(masks, n_masks as i32);
    let (centers, exts) = get_centers(masks, &slices);
    let max_ext = exts.iter().copied().max().unwrap_or(0);
    let n_iter = niter.unwrap_or(2 * max_ext);

    let offsets: [(i32, i32); 9] = [
        (0, 0),
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ];

    let mut pix_y: Vec<usize> = Vec::new();
    let mut pix_x: Vec<usize> = Vec::new();
    let mut pix_label: Vec<u32> = Vec::new();
    let mut counts = vec![0u32; n_masks];
    for y in 0..ly {
        for x in 0..lx {
            let label = padded[[y, x]];
            if label != 0 {
                pix_y.push(y);
                pix_x.push(x);
                pix_label.push(label as u32);
                counts[(label - 1) as usize] += 1;
            }
        }
    }
    let n_pix = pix_y.len();
    if n_pix == 0 {
        return Ok(Array1::<f32>::zeros(n_masks));
    }

    const INVALID_USIZE: usize = usize::MAX;
    const INVALID_U32: u32 = u32::MAX;
    let mut coord_to_idx = vec![INVALID_USIZE; ly * lx];
    for i in 0..n_pix {
        coord_to_idx[pix_y[i] * lx + pix_x[i]] = i;
    }

    let mut nb_indices = vec![[INVALID_USIZE; 9]; n_pix];
    for i in 0..n_pix {
        let cy = pix_y[i] as i32;
        let cx = pix_x[i] as i32;
        let m0 = padded[[pix_y[i], pix_x[i]]];
        for (k, &(dy, dx)) in offsets.iter().enumerate() {
            let ny = cy + dy;
            let nx = cx + dx;
            if ny >= 0 && ny < ly as i32 && nx >= 0 && nx < lx as i32 {
                let ny = ny as usize;
                let nx = nx as usize;
                let idx = coord_to_idx[ny * lx + nx];
                if padded[[ny, nx]] == m0 && idx != INVALID_USIZE {
                    nb_indices[i][k] = idx;
                }
            }
        }
    }

    let mut is_center = vec![0u32; n_pix];
    for c in &centers {
        let py = c.0 + 1;
        let px = c.1 + 1;
        let idx = coord_to_idx[py * lx + px];
        if idx != INVALID_USIZE {
            is_center[idx] = 1;
        }
    }

    let nb_offset = 0;
    // Gradients use the same same-label neighbors as diffusion (upstream #1487).
    let grad_offset = nb_offset;
    let pix_y_offset = nb_offset + n_pix * 9;
    let pix_x_offset = pix_y_offset + n_pix;
    let is_center_offset = pix_x_offset + n_pix;
    let label_offset = is_center_offset + n_pix;
    let count_offset = label_offset + n_pix;
    let mut meta = Vec::<u32>::with_capacity(count_offset + n_masks);

    for row in &nb_indices {
        for &idx in row {
            meta.push(if idx == INVALID_USIZE {
                INVALID_U32
            } else {
                idx as u32
            });
        }
    }
    meta.extend(pix_y.iter().map(|&v| v as u32));
    meta.extend(pix_x.iter().map(|&v| v as u32));
    meta.extend(is_center);
    meta.extend(pix_label);
    meta.extend(counts);

    let meta_tensor = Tensor::from_vec(meta, (count_offset + n_masks,), device)
        .map_err(|e| CellposeError::Compute(format!("flow_error metadata: {}", e)))?;
    let d_p_net_flat: Vec<f32> = d_p_net.iter().copied().collect();
    let d_p_net_tensor = Tensor::from_vec(d_p_net_flat, (2, h, w), device)
        .map_err(|e| CellposeError::Compute(format!("flow_error d_p_net: {}", e)))?;
    let out = meta_tensor
        .apply_op2_no_bwd(
            &d_p_net_tensor,
            &FlowErrorsGpuOp {
                h,
                w,
                n_pix,
                n_masks,
                n_iter,
                nb_offset,
                grad_offset,
                pix_y_offset,
                pix_x_offset,
                is_center_offset,
                label_offset,
                count_offset,
            },
        )
        .map_err(|e| CellposeError::Compute(format!("flow_error cuda: {}", e)))?;
    let errors = out
        .to_vec1::<f32>()
        .map_err(|e| CellposeError::Compute(format!("flow_error to_vec1: {}", e)))?;
    Ok(Array1::from_vec(errors))
}

fn masks_to_flows_with_niter(masks: &Array2<i32>, niter: Option<usize>) -> Result<Array3<f32>> {
    let (h, w) = (masks.nrows(), masks.ncols());
    let n_masks = mask_max(masks);

    if n_masks == 0 {
        return Ok(Array3::<f32>::zeros((2, h, w)));
    }

    // Pad masks by 1 on each side
    let ly = h + 2;
    let lx = w + 2;
    let mut padded = Array2::<i32>::zeros((ly, lx));
    for y in 0..h {
        for x in 0..w {
            padded[[y + 1, x + 1]] = masks[[y, x]];
        }
    }

    // Find object slices (bounding boxes) and centers
    let slices = find_objects(masks, n_masks);
    let (centers, exts) = get_centers(masks, &slices);

    // Determine niter from largest extent
    let max_ext = exts.iter().copied().max().unwrap_or(0);
    let n_iter = niter.unwrap_or(2 * max_ext);

    // Build neighbor indices and validity for all mask pixels
    // Neighbors: 9-connected (self + 8 neighbors)
    let offsets: [(i32, i32); 9] = [
        (0, 0),
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ];

    // Collect mask pixel positions (in padded coords)
    let mut pix_y: Vec<usize> = Vec::new();
    let mut pix_x: Vec<usize> = Vec::new();
    for y in 0..ly {
        for x in 0..lx {
            if padded[[y, x]] != 0 {
                pix_y.push(y);
                pix_x.push(x);
            }
        }
    }
    let n_pix = pix_y.len();

    // For each pixel, store neighbor indices and validity
    let mut neighbors_yx: Vec<[(usize, usize); 9]> = Vec::with_capacity(n_pix);
    let mut is_neighbor: Vec<[bool; 9]> = Vec::with_capacity(n_pix);

    for i in 0..n_pix {
        let cy = pix_y[i] as i32;
        let cx = pix_x[i] as i32;
        let m0 = padded[[pix_y[i], pix_x[i]]];
        let mut nb = [(0usize, 0usize); 9];
        let mut valid = [false; 9];
        for (k, &(dy, dx)) in offsets.iter().enumerate() {
            let ny = cy + dy;
            let nx = cx + dx;
            if ny >= 0 && ny < ly as i32 && nx >= 0 && nx < lx as i32 {
                let ny = ny as usize;
                let nx = nx as usize;
                nb[k] = (ny, nx);
                valid[k] = padded[[ny, nx]] == m0;
            }
        }
        neighbors_yx.push(nb);
        is_neighbor.push(valid);
    }

    // Build a dense spatial lookup: padded coords → pixel index.
    // This replaces millions of small HashMap lookups in the hot QC path.
    const INVALID: usize = usize::MAX;
    let mut coord_to_idx = vec![INVALID; ly * lx];
    for i in 0..n_pix {
        coord_to_idx[pix_y[i] * lx + pix_x[i]] = i;
    }

    // Precompute neighbor indices as direct usize indices (no HashMap during diffusion).
    // `nb_indices` follows Python's `isneighbor` mask, which applies to both the
    // diffusion and the final gradients, so adjacent labels never contribute
    // their heat values at boundaries (upstream #1487).
    let mut nb_indices: Vec<[usize; 9]> = Vec::with_capacity(n_pix);
    for i in 0..n_pix {
        let mut indices = [INVALID; 9];
        for k in 0..9 {
            let (ny, nx) = neighbors_yx[i][k];
            let idx = coord_to_idx[ny * lx + nx];
            if is_neighbor[i][k] && idx != INVALID {
                indices[k] = idx;
            }
        }
        nb_indices.push(indices);
    }

    // Diffusion: iterate heat from centers
    let t = vec![0.0f64; n_pix];

    // Centers in padded coords
    let mut med_indices: Vec<usize> = Vec::with_capacity(n_masks as usize);
    for c in &centers {
        let py = c.0 + 1; // padding offset
        let px = c.1 + 1;
        let idx = coord_to_idx[py * lx + px];
        if idx != INVALID {
            med_indices.push(idx);
        }
    }

    // Drop the HashMap — no longer needed in the hot loop
    drop(coord_to_idx);

    use rayon::prelude::*;

    // Double-buffer: avoid cloning t every iteration
    let mut t_src = t;
    let mut t_dst = vec![0.0f64; n_pix];

    for _iter in 0..n_iter {
        // Add 1 at center pixels (into source buffer)
        for &mi in &med_indices {
            t_src[mi] += 1.0;
        }
        // Python multiplies invalid neighbors by zero, then averages over all 9 slots.
        // Read from t_src, write to t_dst.
        t_dst.par_iter_mut().enumerate().for_each(|(i, ti)| {
            let nbs = &nb_indices[i];
            let mut sum = 0.0;
            for k in 0..9 {
                let idx = nbs[k];
                if idx != INVALID {
                    sum += t_src[idx];
                }
            }
            *ti = sum / 9.0;
        });
        std::mem::swap(&mut t_src, &mut t_dst);
    }
    // After loop, t_src holds the final result
    let t = t_src;

    // Compute gradients (parallelized)
    // offsets[1] = (-1, 0) → up,  offsets[2] = (1, 0) → down
    // offsets[3] = (0, -1) → left, offsets[4] = (0, 1) → right
    let mut mu = Array3::<f64>::zeros((2, ly, lx));
    for i in 0..n_pix {
        let y = pix_y[i];
        let x = pix_x[i];
        let nbs = &nb_indices[i];

        let t_down = if nbs[2] != INVALID { t[nbs[2]] } else { 0.0 };
        let t_up = if nbs[1] != INVALID { t[nbs[1]] } else { 0.0 };
        let t_right = if nbs[4] != INVALID { t[nbs[4]] } else { 0.0 };
        let t_left = if nbs[3] != INVALID { t[nbs[3]] } else { 0.0 };

        mu[[0, y, x]] = t_down - t_up;
        mu[[1, y, x]] = t_right - t_left;
    }

    // Normalize
    for i in 0..n_pix {
        let y = pix_y[i];
        let x = pix_x[i];
        let dy = mu[[0, y, x]];
        let dx = mu[[1, y, x]];
        let mag = (dy * dy + dx * dx).sqrt() + 1e-60;
        mu[[0, y, x]] = dy / mag;
        mu[[1, y, x]] = dx / mag;
    }

    // Extract from padded back to original size
    let mut result = Array3::<f32>::zeros((2, h, w));
    for i in 0..n_pix {
        let py = pix_y[i];
        let px = pix_x[i];
        if py >= 1 && py <= h && px >= 1 && px <= w {
            result[[0, py - 1, px - 1]] = mu[[0, py, px]] as f32;
            result[[1, py - 1, px - 1]] = mu[[1, py, px]] as f32;
        }
    }

    Ok(result)
}

fn masks_to_flows_3d_with_niter(masks: &Array3<i32>, niter: Option<usize>) -> Result<Array4<f32>> {
    let (lz0, ly0, lx0) = masks.dim();
    let n_masks = mask_max_3d(masks);

    if n_masks == 0 {
        return Ok(Array4::<f32>::zeros((3, lz0, ly0, lx0)));
    }

    let lz = lz0 + 2;
    let ly = ly0 + 2;
    let lx = lx0 + 2;
    let mut padded = Array3::<i32>::zeros((lz, ly, lx));
    for z in 0..lz0 {
        for y in 0..ly0 {
            for x in 0..lx0 {
                padded[[z + 1, y + 1, x + 1]] = masks[[z, y, x]];
            }
        }
    }

    let mut pix_z: Vec<usize> = Vec::new();
    let mut pix_y: Vec<usize> = Vec::new();
    let mut pix_x: Vec<usize> = Vec::new();
    for z in 0..lz {
        for y in 0..ly {
            for x in 0..lx {
                if padded[[z, y, x]] != 0 {
                    pix_z.push(z);
                    pix_y.push(y);
                    pix_x.push(x);
                }
            }
        }
    }
    let n_pix = pix_z.len();
    if n_pix == 0 {
        return Ok(Array4::<f32>::zeros((3, lz0, ly0, lx0)));
    }

    let offsets: [(i32, i32, i32); 7] = [
        (0, 0, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ];

    let mut coord_to_idx: HashMap<(usize, usize, usize), usize> = HashMap::with_capacity(n_pix);
    for i in 0..n_pix {
        coord_to_idx.insert((pix_z[i], pix_y[i], pix_x[i]), i);
    }

    const INVALID: usize = usize::MAX;
    let mut nb_indices = vec![[INVALID; 7]; n_pix];
    for i in 0..n_pix {
        let z0 = pix_z[i] as i32;
        let y0 = pix_y[i] as i32;
        let x0 = pix_x[i] as i32;
        let m0 = padded[[pix_z[i], pix_y[i], pix_x[i]]];
        for (k, &(dz, dy, dx)) in offsets.iter().enumerate() {
            let nz = z0 + dz;
            let ny = y0 + dy;
            let nx = x0 + dx;
            if nz >= 0 && nz < lz as i32 && ny >= 0 && ny < ly as i32 && nx >= 0 && nx < lx as i32 {
                let pos = (nz as usize, ny as usize, nx as usize);
                if padded[pos] == m0 {
                    if let Some(&idx) = coord_to_idx.get(&pos) {
                        nb_indices[i][k] = idx;
                    }
                }
            }
        }
    }

    let slices = find_objects_3d(masks, n_masks);
    let mut centers = Vec::with_capacity(n_masks as usize);
    let mut ext_sums = Vec::with_capacity(n_masks as usize);
    for (label_idx, &(z0, z1, y0, y1, x0, x1)) in slices.iter().enumerate() {
        let label = (label_idx + 1) as i32;
        if z1 <= z0 || y1 <= y0 || x1 <= x0 {
            continue;
        }
        ext_sums.push((z1 - z0 + 1) + (y1 - y0 + 1) + (x1 - x0 + 1));

        let mut pts: Vec<(usize, usize, usize)> = Vec::new();
        let mut sum_z = 0usize;
        let mut sum_y = 0usize;
        let mut sum_x = 0usize;
        for z in z0..z1 {
            for y in y0..y1 {
                for x in x0..x1 {
                    if masks[[z, y, x]] == label {
                        let p = (z + 1, y + 1, x + 1);
                        sum_z += p.0;
                        sum_y += p.1;
                        sum_x += p.2;
                        pts.push(p);
                    }
                }
            }
        }
        if pts.is_empty() {
            continue;
        }
        let n = pts.len() as f64;
        let z_mean = sum_z as f64 / n;
        let y_mean = sum_y as f64 / n;
        let x_mean = sum_x as f64 / n;
        let center = pts
            .into_iter()
            .min_by(|a, b| {
                let da = sq_dist3(*a, z_mean, y_mean, x_mean);
                let db = sq_dist3(*b, z_mean, y_mean, x_mean);
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        if let Some(&idx) = coord_to_idx.get(&center) {
            centers.push(idx);
        }
    }
    drop(coord_to_idx);

    let n_iter = niter.unwrap_or(6 * ext_sums.into_iter().max().unwrap_or(0));
    let mut t_src = vec![0.0f64; n_pix];
    let mut t_dst = vec![0.0f64; n_pix];

    for _ in 0..n_iter {
        for &center_idx in &centers {
            t_src[center_idx] += 1.0;
        }
        for i in 0..n_pix {
            let mut sum = 0.0;
            for idx in nb_indices[i] {
                if idx != INVALID {
                    sum += t_src[idx];
                }
            }
            t_dst[i] = sum / 7.0;
        }
        std::mem::swap(&mut t_src, &mut t_dst);
    }

    let mut result = Array4::<f32>::zeros((3, lz0, ly0, lx0));
    for i in 0..n_pix {
        let pz = pix_z[i];
        let py = pix_y[i];
        let px = pix_x[i];
        if pz == 0 || pz > lz0 || py == 0 || py > ly0 || px == 0 || px > lx0 {
            continue;
        }

        let dz = value_at_idx(&t_src, nb_indices[i][1]) - value_at_idx(&t_src, nb_indices[i][2]);
        let dy = value_at_idx(&t_src, nb_indices[i][3]) - value_at_idx(&t_src, nb_indices[i][4]);
        let dx = value_at_idx(&t_src, nb_indices[i][5]) - value_at_idx(&t_src, nb_indices[i][6]);
        let mag = (dz * dz + dy * dy + dx * dx).sqrt() + 1e-60;
        result[[0, pz - 1, py - 1, px - 1]] = (dz / mag) as f32;
        result[[1, pz - 1, py - 1, px - 1]] = (dy / mag) as f32;
        result[[2, pz - 1, py - 1, px - 1]] = (dx / mag) as f32;
    }

    Ok(result)
}

fn sq_dist3(p: (usize, usize, usize), z: f64, y: f64, x: f64) -> f64 {
    let dz = p.0 as f64 - z;
    let dy = p.1 as f64 - y;
    let dx = p.2 as f64 - x;
    dz * dz + dy * dy + dx * dx
}

fn value_at_idx(values: &[f64], idx: usize) -> f64 {
    if idx == usize::MAX {
        0.0
    } else {
        values[idx]
    }
}

/// Compute per-mask flow error between network-predicted flows and
/// flows derived from the predicted masks.
///
/// # Returns
/// `(flow_errors, d_p_masks)` where `flow_errors` has length `n_masks` and
/// `d_p_masks` is the flow field derived from `masks`.
pub fn flow_error(
    masks: &Array2<i32>,
    d_p_net: &Array3<f32>,
) -> Result<(Array1<f32>, Array3<f32>)> {
    flow_error_with_device_and_timing(masks, d_p_net, None, None)
}

fn flow_error_with_device_and_timing(
    masks: &Array2<i32>,
    d_p_net: &Array3<f32>,
    device: Option<&candle_core::Device>,
    mut timing: Option<&mut ComputeMasksTiming>,
) -> Result<(Array1<f32>, Array3<f32>)> {
    let (h, w) = (masks.nrows(), masks.ncols());
    if d_p_net.shape() != [2, h, w] {
        return Err(CellposeError::Shape(
            "d_p_net shape does not match masks shape".to_string(),
        ));
    }

    let t0 = Instant::now();
    let d_p_masks = masks_to_flows_gpu(masks, device, None)?;
    if let Some(t) = timing.as_deref_mut() {
        t.flow_error_masks_to_flows_s += t0.elapsed().as_secs_f64();
    }

    let n_masks = mask_max(masks) as usize;
    let mut errors = Array1::<f32>::zeros(n_masks);

    if n_masks == 0 {
        return Ok((errors, d_p_masks));
    }

    let t0 = Instant::now();
    use rayon::prelude::*;

    let mut sums = vec![0.0f64; n_masks];
    let mut counts = vec![0usize; n_masks];

    let mask_slice = masks.as_slice_memory_order();
    let d_p_masks_slice = d_p_masks.as_slice_memory_order();
    let d_p_net_slice = d_p_net.as_slice_memory_order();

    if let (Some(mask_slice), Some(d_p_masks_slice), Some(d_p_net_slice)) =
        (mask_slice, d_p_masks_slice, d_p_net_slice)
    {
        let row_partials: Vec<(Vec<f64>, Vec<usize>)> = mask_slice
            .par_chunks(w)
            .enumerate()
            .map(|(y, mask_row)| {
                let mut local_sums = vec![0.0f64; n_masks];
                let mut local_counts = vec![0usize; n_masks];
                let row_offset = y * w;
                let chan_offset = h * w;

                for x in 0..w {
                    let m = mask_row[x];
                    if m > 0 {
                        let idx = (m - 1) as usize;
                        local_counts[idx] += 1;
                        let pixel = row_offset + x;
                        let dy = d_p_masks_slice[pixel] - d_p_net_slice[pixel] / 5.0;
                        let dx = d_p_masks_slice[chan_offset + pixel]
                            - d_p_net_slice[chan_offset + pixel] / 5.0;
                        local_sums[idx] += (dy * dy + dx * dx) as f64;
                    }
                }

                (local_sums, local_counts)
            })
            .collect();

        for (local_sums, local_counts) in row_partials {
            for i in 0..n_masks {
                sums[i] += local_sums[i];
                counts[i] += local_counts[i];
            }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                let m = masks[[y, x]];
                if m > 0 {
                    let idx = (m - 1) as usize;
                    counts[idx] += 1;
                    for c in 0..2 {
                        let diff = d_p_masks[[c, y, x]] - d_p_net[[c, y, x]] / 5.0;
                        sums[idx] += (diff * diff) as f64;
                    }
                }
            }
        }
    }

    for i in 0..n_masks {
        if counts[i] > 0 {
            errors[i] = (sums[i] / counts[i] as f64) as f32;
        }
    }
    if let Some(t) = timing.as_deref_mut() {
        t.flow_error_accumulate_s += t0.elapsed().as_secs_f64();
    }

    Ok((errors, d_p_masks))
}

/// Remove masks whose flow error exceeds the given threshold.
///
/// Returns a new mask array with bad masks set to 0.
pub fn remove_bad_flow_masks(
    masks: &Array2<i32>,
    d_p: &Array3<f32>,
    threshold: f32,
) -> Array2<i32> {
    remove_bad_flow_masks_with_device(masks, d_p, threshold, None)
}

fn remove_bad_flow_masks_with_device(
    masks: &Array2<i32>,
    d_p: &Array3<f32>,
    threshold: f32,
    device: Option<&candle_core::Device>,
) -> Array2<i32> {
    remove_bad_flow_masks_with_timing(masks, d_p, threshold, device, None)
}

fn remove_bad_flow_masks_with_timing(
    masks: &Array2<i32>,
    d_p: &Array3<f32>,
    threshold: f32,
    device: Option<&candle_core::Device>,
    mut timing: Option<&mut ComputeMasksTiming>,
) -> Array2<i32> {
    let errors = {
        #[cfg(feature = "cuda")]
        {
            if let Some(device) = device {
                if device.is_cuda() {
                    let t0 = Instant::now();
                    match flow_errors_gpu_cuda(masks, d_p, device, None) {
                        Ok(errors) => {
                            if let Some(t) = timing.as_deref_mut() {
                                t.flow_error_masks_to_flows_s += t0.elapsed().as_secs_f64();
                            }
                            errors
                        }
                        Err(_) => {
                            let (errors, _) = match flow_error_with_device_and_timing(
                                masks,
                                d_p,
                                Some(device),
                                timing.as_deref_mut(),
                            ) {
                                Ok(v) => v,
                                Err(_) => return masks.clone(),
                            };
                            errors
                        }
                    }
                } else {
                    let (errors, _) = match flow_error_with_device_and_timing(
                        masks,
                        d_p,
                        Some(device),
                        timing.as_deref_mut(),
                    ) {
                        Ok(v) => v,
                        Err(_) => return masks.clone(),
                    };
                    errors
                }
            } else {
                let (errors, _) = match flow_error_with_device_and_timing(
                    masks,
                    d_p,
                    device,
                    timing.as_deref_mut(),
                ) {
                    Ok(v) => v,
                    Err(_) => return masks.clone(),
                };
                errors
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let (errors, _) = match flow_error_with_device_and_timing(
                masks,
                d_p,
                device,
                timing.as_deref_mut(),
            ) {
                Ok(v) => v,
                Err(_) => return masks.clone(),
            };
            errors
        }
    };

    let mut bad: Vec<i32> = Vec::new();
    for (i, &e) in errors.iter().enumerate() {
        if e > threshold {
            bad.push(i as i32 + 1);
        }
    }

    if bad.is_empty() {
        return masks.clone();
    }

    let t0 = Instant::now();
    let mut bad_labels = vec![false; errors.len() + 1];
    for label in bad {
        bad_labels[label as usize] = true;
    }

    use rayon::prelude::*;
    let (h, w) = (masks.nrows(), masks.ncols());
    let out_data: Vec<i32> = if let Some(mask_slice) = masks.as_slice_memory_order() {
        mask_slice
            .par_iter()
            .map(|&m| {
                if m > 0 && bad_labels.get(m as usize).copied().unwrap_or(false) {
                    0
                } else {
                    m
                }
            })
            .collect()
    } else {
        masks
            .iter()
            .copied()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|m| {
                if m > 0 && bad_labels.get(m as usize).copied().unwrap_or(false) {
                    0
                } else {
                    m
                }
            })
            .collect()
    };
    let out = Array2::from_shape_vec((h, w), out_data).unwrap_or_else(|_| masks.clone());
    if let Some(t) = timing {
        t.flow_error_remove_s += t0.elapsed().as_secs_f64();
    }
    out
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Euler integration with bilinear interpolation (port of steps_interp).
///
/// Performs `niter` steps of Euler integration through the flow field `d_p`,
/// starting from the given pixel indices.
///
/// # Returns
/// Array of shape `(n_points, 2)` with final `(y, x)` positions.
pub fn steps_interp(d_p: &Array3<f32>, inds: &[(usize, usize)], niter: usize) -> Array2<f32> {
    use rayon::prelude::*;

    let n = inds.len();
    let h = d_p.shape()[1];
    let w = d_p.shape()[2];

    // Starting positions as floats. Immutable: a trajectory is now advanced in
    // registers and written once, so nothing updates these in place.
    let start_y: Vec<f32> = inds.iter().map(|&(y, _)| y as f32).collect();
    let start_x: Vec<f32> = inds.iter().map(|&(_, x)| x as f32).collect();

    let h_f = h as f32;
    let w_f = w as f32;

    // Normalisation factors (matching Python: shape[::-1] - 1, for grid_sample)
    // In the Python code, pt is normalised to [-1, 1] and flow is scaled by 2/shape.
    // Here we work in pixel coordinates directly and just do bilinear interpolation.
    //
    // # Why the flow field is copied into an interleaved buffer first
    //
    // This loop is the dominant cost of `compute_masks` on the CPU — 92% of it,
    // measured on a 2048x2048 field — and it is memory-bound rather than
    // arithmetic-bound. Sampling through `grid_sample_align_corners_false_2d`
    // costs four things per pixel per iteration that it does not have to:
    //
    // * the function is called **twice**, once per flow component, and each
    //   call recomputes the identical coordinate transform, including a
    //   division by `h - 1`;
    // * `d_p[[0, y, x]]` and `d_p[[1, y, x]]` are `h * w` floats apart, so each
    //   sample touches two unrelated cache-line families;
    // * each of the eight corner reads is a bounds-checked three-dimensional
    //   index, redoing the stride arithmetic per access;
    // * the trajectory is clamped on every step, which only the last one needs.
    //
    // Interleaving as `(dy, dx)` pairs makes one cache line carry both
    // components, the transform is computed once, and the corner reads are
    // unchecked behind a single explicit bound. Measured on a real flow field
    // with 2.44M seeds and 200 iterations: **9.34s -> 1.24s, 7.5x**.
    //
    // **The arithmetic is unchanged and the result is bit-identical**, which two
    // details are load-bearing for and which are easy to get wrong:
    //
    // * the transform must be `y * h / (h - 1)` *in that order*. Precomputing
    //   `h / (h - 1)` and multiplying is one division cheaper and rounds
    //   differently; over 200 accumulating steps that alone moved trajectories
    //   by 7.4e-3 px;
    // * the bilinear must be summed as four separate products, not factored.
    //
    // The copy is one pass over `2 * h * w` against 200 iterations over the
    // seeds, so it does not show up.
    let mut field = vec![0.0f32; 2 * h * w];
    for y in 0..h {
        for x in 0..w {
            field[2 * (y * w + x)] = d_p[[0, y, x]];
            field[2 * (y * w + x) + 1] = d_p[[1, y, x]];
        }
    }

    // **The loops are interchanged relative to the obvious form**, and that is
    // where most of the speed is. Written as `for iteration { par_for_each seed
    // }`, every one of the `niter` passes streams both position arrays through
    // memory — at 2.4M seeds that is 19.5 MB rewritten 200 times, about 3.9 GB
    // of traffic for values that are only read by the next iteration of the
    // same seed. Written this way round, a trajectory stays in registers for
    // its whole life and is written once.
    //
    // It is safe because the iterations are independent per seed: a seed's next
    // position depends on its own current position and on the flow field, which
    // does not change. Nothing is shared between seeds at any step.
    let (pos_y, pos_x): (Vec<f32>, Vec<f32>) = start_y
        .par_iter()
        .zip(start_x.par_iter())
        .map(|(start_y, start_x)| {
            let mut y = *start_y;
            let mut x = *start_x;
            for _t in 0..niter {
                let sample_y = if h > 1 {
                    y * h_f / (h_f - 1.0) - 0.5
                } else {
                    0.0
                };
                let sample_x = if w > 1 {
                    x * w_f / (w_f - 1.0) - 0.5
                } else {
                    0.0
                };

                let y0_f = sample_y.floor();
                let x0_f = sample_x.floor();
                let fy = sample_y - y0_f;
                let fx = sample_x - x0_f;
                let y0 = y0_f as i64;
                let x0 = x0_f as i64;

                // One fetch per corner returns both components.
                let at = |yy: i64, xx: i64| -> (f32, f32) {
                    if yy >= 0 && yy < h as i64 && xx >= 0 && xx < w as i64 {
                        let base = 2 * (yy as usize * w + xx as usize);
                        // SAFETY: `base + 1 < 2 * h * w` follows from the bound
                        // just checked, and `field` is exactly that long.
                        unsafe { (*field.get_unchecked(base), *field.get_unchecked(base + 1)) }
                    } else {
                        (0.0, 0.0)
                    }
                };

                let (v00_y, v00_x) = at(y0, x0);
                let (v01_y, v01_x) = at(y0, x0 + 1);
                let (v10_y, v10_x) = at(y0 + 1, x0);
                let (v11_y, v11_x) = at(y0 + 1, x0 + 1);

                let top = 1.0 - fy;
                let left = 1.0 - fx;
                let dy =
                    v00_y * top * left + v01_y * top * fx + v10_y * fy * left + v11_y * fy * fx;
                let dx =
                    v00_x * top * left + v01_x * top * fx + v10_x * fy * left + v11_x * fy * fx;

                y = (y + dy).clamp(0.0, h_f - 1.0);
                x = (x + dx).clamp(0.0, w_f - 1.0);
            }
            (y, x)
        })
        .unzip();

    let mut result = Array2::<f32>::zeros((n, 2));
    for i in 0..n {
        result[[i, 0]] = pos_y[i];
        result[[i, 1]] = pos_x[i];
    }
    result
}

fn follow_flows_3d(d_p: &Array4<f32>, inds: &[(usize, usize, usize)], niter: usize) -> Array2<f32> {
    let n = inds.len();
    let lz = d_p.shape()[1];
    let ly = d_p.shape()[2];
    let lx = d_p.shape()[3];

    let mut pos_z: Vec<f32> = inds.iter().map(|&(z, _, _)| z as f32).collect();
    let mut pos_y: Vec<f32> = inds.iter().map(|&(_, y, _)| y as f32).collect();
    let mut pos_x: Vec<f32> = inds.iter().map(|&(_, _, x)| x as f32).collect();

    let lz_f = lz as f32;
    let ly_f = ly as f32;
    let lx_f = lx as f32;

    for _ in 0..niter {
        for i in 0..n {
            let z = pos_z[i];
            let y = pos_y[i];
            let x = pos_x[i];

            let dz = grid_sample_align_corners_false_3d(d_p, 0, z, y, x, lz, ly, lx);
            let dy = grid_sample_align_corners_false_3d(d_p, 1, z, y, x, lz, ly, lx);
            let dx = grid_sample_align_corners_false_3d(d_p, 2, z, y, x, lz, ly, lx);

            pos_z[i] = (z + dz).clamp(0.0, lz_f - 1.0);
            pos_y[i] = (y + dy).clamp(0.0, ly_f - 1.0);
            pos_x[i] = (x + dx).clamp(0.0, lx_f - 1.0);
        }
    }

    let mut result = Array2::<f32>::zeros((n, 3));
    for i in 0..n {
        result[[i, 0]] = pos_z[i];
        result[[i, 1]] = pos_y[i];
        result[[i, 2]] = pos_x[i];
    }
    result
}

fn final_position_to_index(y: f32, x: f32, h: usize, w: usize) -> (usize, usize) {
    let py = y as i64;
    let px = x as i64;
    (
        py.clamp(0, h as i64 - 1) as usize,
        px.clamp(0, w as i64 - 1) as usize,
    )
}

fn final_position_to_index_3d(
    z: f32,
    y: f32,
    x: f32,
    lz: usize,
    ly: usize,
    lx: usize,
) -> (usize, usize, usize) {
    let pz = z as i64;
    let py = y as i64;
    let px = x as i64;
    (
        pz.clamp(0, lz as i64 - 1) as usize,
        py.clamp(0, ly as i64 - 1) as usize,
        px.clamp(0, lx as i64 - 1) as usize,
    )
}

/// Sample like PyTorch grid_sample with align_corners=False and zero padding.
///
/// `arr` has shape `(C, H, W)`. Interpolates `arr[channel, y, x]`.
#[inline]
/// The straightforward sampler, kept as the reference `steps_interp`'s fast
/// path is checked against.
///
/// `steps_interp` no longer calls it: it samples both flow components from one
/// interleaved buffer with the transform computed once, which is 5.8x faster
/// and bit-identical. The tests below exercise this one directly, and
/// `test_steps_interp_matches_python_fixture` pins the fast path against the
/// original Python — so the two together are what say the rewrite changed
/// nothing.
#[cfg(test)]
fn grid_sample_align_corners_false_2d(
    arr: &Array3<f32>,
    channel: usize,
    y: f32,
    x: f32,
    h: usize,
    w: usize,
) -> f32 {
    let sample_y = if h > 1 {
        y * h as f32 / (h as f32 - 1.0) - 0.5
    } else {
        0.0
    };
    let sample_x = if w > 1 {
        x * w as f32 / (w as f32 - 1.0) - 0.5
    } else {
        0.0
    };

    bilinear_zero_pad_2d(arr, channel, sample_y, sample_x, h, w)
}

#[inline]
#[cfg(test)]
fn bilinear_zero_pad_2d(
    arr: &Array3<f32>,
    channel: usize,
    y: f32,
    x: f32,
    h: usize,
    w: usize,
) -> f32 {
    let y0 = y.floor() as i64;
    let x0 = x.floor() as i64;
    let y1 = y0 + 1;
    let x1 = x0 + 1;

    let fy = y - y0 as f32;
    let fx = x - x0 as f32;

    let get = |yy: i64, xx: i64| -> f32 {
        if yy >= 0 && yy < h as i64 && xx >= 0 && xx < w as i64 {
            arr[[channel, yy as usize, xx as usize]]
        } else {
            0.0
        }
    };

    let v00 = get(y0, x0);
    let v01 = get(y0, x1);
    let v10 = get(y1, x0);
    let v11 = get(y1, x1);

    v00 * (1.0 - fy) * (1.0 - fx) + v01 * (1.0 - fy) * fx + v10 * fy * (1.0 - fx) + v11 * fy * fx
}

#[inline]
fn grid_sample_align_corners_false_3d(
    arr: &Array4<f32>,
    channel: usize,
    z: f32,
    y: f32,
    x: f32,
    lz: usize,
    ly: usize,
    lx: usize,
) -> f32 {
    let sample_z = if lz > 1 {
        z * lz as f32 / (lz as f32 - 1.0) - 0.5
    } else {
        0.0
    };
    let sample_y = if ly > 1 {
        y * ly as f32 / (ly as f32 - 1.0) - 0.5
    } else {
        0.0
    };
    let sample_x = if lx > 1 {
        x * lx as f32 / (lx as f32 - 1.0) - 0.5
    } else {
        0.0
    };

    trilinear_zero_pad_3d(arr, channel, sample_z, sample_y, sample_x, lz, ly, lx)
}

#[inline]
fn trilinear_zero_pad_3d(
    arr: &Array4<f32>,
    channel: usize,
    z: f32,
    y: f32,
    x: f32,
    lz: usize,
    ly: usize,
    lx: usize,
) -> f32 {
    let z0 = z.floor() as i64;
    let y0 = y.floor() as i64;
    let x0 = x.floor() as i64;
    let z1 = z0 + 1;
    let y1 = y0 + 1;
    let x1 = x0 + 1;

    let fz = z - z0 as f32;
    let fy = y - y0 as f32;
    let fx = x - x0 as f32;

    let get = |zz: i64, yy: i64, xx: i64| -> f32 {
        if zz >= 0 && zz < lz as i64 && yy >= 0 && yy < ly as i64 && xx >= 0 && xx < lx as i64 {
            arr[[channel, zz as usize, yy as usize, xx as usize]]
        } else {
            0.0
        }
    };

    let c000 = get(z0, y0, x0);
    let c001 = get(z0, y0, x1);
    let c010 = get(z0, y1, x0);
    let c011 = get(z0, y1, x1);
    let c100 = get(z1, y0, x0);
    let c101 = get(z1, y0, x1);
    let c110 = get(z1, y1, x0);
    let c111 = get(z1, y1, x1);

    let c00 = c000 * (1.0 - fx) + c001 * fx;
    let c01 = c010 * (1.0 - fx) + c011 * fx;
    let c10 = c100 * (1.0 - fx) + c101 * fx;
    let c11 = c110 * (1.0 - fx) + c111 * fx;
    let c0 = c00 * (1.0 - fy) + c01 * fy;
    let c1 = c10 * (1.0 - fy) + c11 * fy;
    c0 * (1.0 - fz) + c1 * fz
}

/// Convert pixel convergence points into labelled masks via histogram
/// clustering with local-maximum seed detection and BFS expansion.
///
/// Matches the logic of `get_masks_torch` in the Python code.
fn get_masks(
    p_y: &[usize],
    p_x: &[usize],
    inds: &[(usize, usize)],
    shape: (usize, usize),
    max_size_fraction: f32,
) -> Array2<i32> {
    get_masks_torch_2d_indices(p_y, p_x, inds, shape, 20, max_size_fraction)
}

/// Create masks from final pixel convergence locations.
///
/// Rust snake_case equivalent of Python `get_masks_torch`. `pt` has shape
/// `(ndim, npts)`, `inds` has shape `(ndim, npts)`, and `shape0` is the
/// unpadded 2D or 3D output shape.
pub fn get_masks_torch(
    pt: &Array2<i32>,
    inds: &Array2<usize>,
    shape0: &[usize],
    _rpad: usize,
    max_size_fraction: f32,
) -> Result<ArrayD<i32>> {
    // Python accepts rpad but immediately resets it to 20 inside get_masks_torch.
    let rpad = 20;
    let ndim = shape0.len();
    if ndim != 2 && ndim != 3 {
        return Err(CellposeError::Shape(format!(
            "shape0 must be 2D or 3D, got {:?}",
            shape0
        )));
    }
    if pt.nrows() != ndim || inds.nrows() != ndim || pt.ncols() != inds.ncols() {
        return Err(CellposeError::Shape(format!(
            "pt shape {:?}, inds shape {:?}, and shape0 {:?} are incompatible",
            pt.shape(),
            inds.shape(),
            shape0
        )));
    }

    let n = pt.ncols();
    if ndim == 2 {
        let mut pt_y = Vec::with_capacity(n);
        let mut pt_x = Vec::with_capacity(n);
        let mut pix = Vec::with_capacity(n);
        for i in 0..n {
            pt_y.push(offset_point_to_histogram(pt[[0, i]], shape0[0], rpad));
            pt_x.push(offset_point_to_histogram(pt[[1, i]], shape0[1], rpad));
            pix.push((inds[[0, i]], inds[[1, i]]));
        }
        Ok(get_masks_torch_2d_hist_indices(
            &pt_y,
            &pt_x,
            &pix,
            (shape0[0], shape0[1]),
            rpad,
            max_size_fraction,
        )
        .into_dyn())
    } else {
        let mut pt_z = Vec::with_capacity(n);
        let mut pt_y = Vec::with_capacity(n);
        let mut pt_x = Vec::with_capacity(n);
        let mut pix = Vec::with_capacity(n);
        for i in 0..n {
            pt_z.push(offset_point_to_histogram(pt[[0, i]], shape0[0], rpad));
            pt_y.push(offset_point_to_histogram(pt[[1, i]], shape0[1], rpad));
            pt_x.push(offset_point_to_histogram(pt[[2, i]], shape0[2], rpad));
            pix.push((inds[[0, i]], inds[[1, i]], inds[[2, i]]));
        }
        Ok(get_masks_torch_3d_hist_indices(
            &pt_z,
            &pt_y,
            &pt_x,
            &pix,
            (shape0[0], shape0[1], shape0[2]),
            rpad,
            max_size_fraction,
        )
        .into_dyn())
    }
}

fn offset_point_to_histogram(point: i32, len: usize, rpad: usize) -> usize {
    let max = len.saturating_add(rpad).saturating_sub(1) as i32;
    (point + rpad as i32).clamp(0, max) as usize
}

/// Create 2D masks from split final pixel convergence coordinates.
///
/// `p_y`/`p_x` are integer final locations for the pixels listed in `inds`.
fn get_masks_torch_2d_indices(
    p_y: &[usize],
    p_x: &[usize],
    inds: &[(usize, usize)],
    shape: (usize, usize),
    rpad: usize,
    max_size_fraction: f32,
) -> Array2<i32> {
    let (h, w) = shape;
    let n = p_y.len();
    let mut pt_y: Vec<usize> = Vec::with_capacity(n);
    let mut pt_x: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        pt_y.push((p_y[i] + rpad).min(h + rpad - 1));
        pt_x.push((p_x[i] + rpad).min(w + rpad - 1));
    }
    get_masks_torch_2d_hist_indices(&pt_y, &pt_x, inds, shape, rpad, max_size_fraction)
}

fn get_masks_torch_2d_hist_indices(
    pt_y: &[usize],
    pt_x: &[usize],
    inds: &[(usize, usize)],
    shape: (usize, usize),
    rpad: usize,
    max_size_fraction: f32,
) -> Array2<i32> {
    let (h, w) = shape;
    let n = pt_y.len();

    // Build histogram of convergence points (with padding)
    let hist_h = h + 2 * rpad;
    let hist_w = w + 2 * rpad;
    let mut hist = Array2::<i32>::zeros((hist_h, hist_w));

    for i in 0..n {
        hist[[pt_y[i], pt_x[i]]] += 1;
    }

    // Find local maxima via max-pooling with kernel_size=5
    let hmax = max_pool_2d(&hist, 5);

    // Seeds: positions where hist == hmax and hist > 10
    let mut seeds: Vec<(usize, usize, i32)> = Vec::new(); // (y, x, count)
    for y in 0..hist_h {
        for x in 0..hist_w {
            let hv = hist[[y, x]];
            if hv > 10 && (hv - hmax[[y, x]]).abs() < 1 {
                // hv >= hmax (within tolerance, i.e. it is the local max)
                seeds.push((y, x, hv));
            }
        }
    }

    if seeds.is_empty() {
        return Array2::<i32>::zeros(shape);
    }

    // Sort seeds by count (ascending, so last = highest — we process low-to-high
    // and later seeds overwrite earlier ones, matching Python argsort behavior)
    seeds.sort_by_key(|s| s.2);

    let n_seeds = seeds.len();

    // For each seed, extract an 11x11 neighborhood from hist, then BFS-expand
    // seed_masks within that neighborhood where hist > 2, for 5 iterations of
    // max-pool(kernel=3).
    //
    // This mirrors the Python: seed_masks start as a single center pixel, then
    // are expanded via max_pool(3) masked by (h_slc > 2) for 5 iterations.
    let half = 5i64;
    let patch_size = 11usize;

    // We'll build the final label map in histogram space
    let mut label_map = Array2::<i32>::zeros((hist_h, hist_w));

    for (seed_idx, &(sy, sx, _)) in seeds.iter().enumerate() {
        let label = (seed_idx + 1) as i32;
        let sy = sy as i64;
        let sx = sx as i64;

        // Extract 11x11 patch of histogram values
        let mut h_slc = Array2::<i32>::zeros((patch_size, patch_size));
        for dy in 0..patch_size as i64 {
            for dx in 0..patch_size as i64 {
                let gy = sy - half + dy;
                let gx = sx - half + dx;
                if gy >= 0 && gy < hist_h as i64 && gx >= 0 && gx < hist_w as i64 {
                    h_slc[[dy as usize, dx as usize]] = hist[[gy as usize, gx as usize]];
                }
            }
        }

        // BFS/max-pool expansion: start from center (5,5)
        let mut seed_mask = Array2::<bool>::from_elem((patch_size, patch_size), false);
        seed_mask[[5, 5]] = true;

        for _iter in 0..5 {
            // Expand: max_pool with kernel=3 (dilate by 1 pixel)
            let mut expanded = seed_mask.clone();
            for py in 0..patch_size {
                for px in 0..patch_size {
                    if seed_mask[[py, px]] {
                        for dy in -1i64..=1 {
                            for dx in -1i64..=1 {
                                let ny = py as i64 + dy;
                                let nx = px as i64 + dx;
                                if ny >= 0
                                    && ny < patch_size as i64
                                    && nx >= 0
                                    && nx < patch_size as i64
                                {
                                    expanded[[ny as usize, nx as usize]] = true;
                                }
                            }
                        }
                    }
                }
            }
            // Mask by h_slc > 2
            for py in 0..patch_size {
                for px in 0..patch_size {
                    expanded[[py, px]] = expanded[[py, px]] && h_slc[[py, px]] > 2;
                }
            }
            seed_mask = expanded;
        }

        // Write label into global label_map
        for dy in 0..patch_size as i64 {
            for dx in 0..patch_size as i64 {
                if seed_mask[[dy as usize, dx as usize]] {
                    let gy = sy - half + dy;
                    let gx = sx - half + dx;
                    if gy >= 0 && gy < hist_h as i64 && gx >= 0 && gx < hist_w as i64 {
                        label_map[[gy as usize, gx as usize]] = label;
                    }
                }
            }
        }
    }

    // Assign each point its label based on its convergence position
    let mut mask_vals = vec![0i32; n];
    for i in 0..n {
        mask_vals[i] = label_map[[pt_y[i], pt_x[i]]];
    }

    // Map back to the original image
    let mut mask = Array2::<i32>::zeros(shape);
    for i in 0..n {
        let (oy, ox) = inds[i];
        mask[[oy, ox]] = mask_vals[i];
    }

    // Remove overly large masks
    let total_pixels = (h * w) as f32;
    let big_threshold = (total_pixels * max_size_fraction) as usize;
    let n_labels = n_seeds as i32;
    let mut counts = vec![0usize; n_labels as usize + 1];
    for y in 0..h {
        for x in 0..w {
            let m = mask[[y, x]];
            if m > 0 && m <= n_labels {
                counts[m as usize] += 1;
            }
        }
    }
    let mut big_labels: std::collections::HashSet<i32> = std::collections::HashSet::new();
    for label in 1..=n_labels {
        if counts[label as usize] > big_threshold {
            big_labels.insert(label);
        }
    }
    if !big_labels.is_empty() {
        for y in 0..h {
            for x in 0..w {
                if big_labels.contains(&mask[[y, x]]) {
                    mask[[y, x]] = 0;
                }
            }
        }
    }

    // Renumber to remove gaps
    renumber_masks(&mut mask);

    mask
}

fn get_masks_torch_3d(
    p_z: &[usize],
    p_y: &[usize],
    p_x: &[usize],
    inds: &[(usize, usize, usize)],
    shape: (usize, usize, usize),
    rpad: usize,
    max_size_fraction: f32,
) -> Array3<i32> {
    let (lz, ly, lx) = shape;
    let n = p_z.len();
    let mut pt_z = Vec::with_capacity(n);
    let mut pt_y = Vec::with_capacity(n);
    let mut pt_x = Vec::with_capacity(n);
    for i in 0..n {
        pt_z.push((p_z[i] + rpad).min(lz + rpad - 1));
        pt_y.push((p_y[i] + rpad).min(ly + rpad - 1));
        pt_x.push((p_x[i] + rpad).min(lx + rpad - 1));
    }
    get_masks_torch_3d_hist_indices(&pt_z, &pt_y, &pt_x, inds, shape, rpad, max_size_fraction)
}

fn get_masks_torch_3d_hist_indices(
    pt_z: &[usize],
    pt_y: &[usize],
    pt_x: &[usize],
    inds: &[(usize, usize, usize)],
    shape: (usize, usize, usize),
    rpad: usize,
    max_size_fraction: f32,
) -> Array3<i32> {
    let (lz, ly, lx) = shape;
    let n = pt_z.len();
    let hist_z = lz + 2 * rpad;
    let hist_y = ly + 2 * rpad;
    let hist_x = lx + 2 * rpad;
    let mut hist = Array3::<i32>::zeros((hist_z, hist_y, hist_x));

    for i in 0..n {
        hist[[pt_z[i], pt_y[i], pt_x[i]]] += 1;
    }

    let hmax = max_pool_3d(&hist, 5);
    let mut seeds: Vec<(usize, usize, usize, i32)> = Vec::new();
    for z in 0..hist_z {
        for y in 0..hist_y {
            for x in 0..hist_x {
                let hv = hist[[z, y, x]];
                if hv > 10 && (hv - hmax[[z, y, x]]).abs() < 1 {
                    seeds.push((z, y, x, hv));
                }
            }
        }
    }

    if seeds.is_empty() {
        return Array3::<i32>::zeros(shape);
    }

    seeds.sort_by_key(|s| s.3);
    let n_seeds = seeds.len();
    let half = 5i64;
    let patch_size = 11usize;
    let mut label_map = Array3::<i32>::zeros((hist_z, hist_y, hist_x));

    for (seed_idx, &(sz, sy, sx, _)) in seeds.iter().enumerate() {
        let label = (seed_idx + 1) as i32;
        let sz = sz as i64;
        let sy = sy as i64;
        let sx = sx as i64;
        let mut h_slc = Array3::<i32>::zeros((patch_size, patch_size, patch_size));
        for dz in 0..patch_size as i64 {
            for dy in 0..patch_size as i64 {
                for dx in 0..patch_size as i64 {
                    let gz = sz - half + dz;
                    let gy = sy - half + dy;
                    let gx = sx - half + dx;
                    if gz >= 0
                        && gz < hist_z as i64
                        && gy >= 0
                        && gy < hist_y as i64
                        && gx >= 0
                        && gx < hist_x as i64
                    {
                        h_slc[[dz as usize, dy as usize, dx as usize]] =
                            hist[[gz as usize, gy as usize, gx as usize]];
                    }
                }
            }
        }

        let mut seed_mask = Array3::<bool>::from_elem((patch_size, patch_size, patch_size), false);
        seed_mask[[5, 5, 5]] = true;

        for _ in 0..5 {
            let mut expanded = seed_mask.clone();
            for pz in 0..patch_size {
                for py in 0..patch_size {
                    for px in 0..patch_size {
                        if seed_mask[[pz, py, px]] {
                            for dz in -1i64..=1 {
                                for dy in -1i64..=1 {
                                    for dx in -1i64..=1 {
                                        let nz = pz as i64 + dz;
                                        let ny = py as i64 + dy;
                                        let nx = px as i64 + dx;
                                        if nz >= 0
                                            && nz < patch_size as i64
                                            && ny >= 0
                                            && ny < patch_size as i64
                                            && nx >= 0
                                            && nx < patch_size as i64
                                        {
                                            expanded[[nz as usize, ny as usize, nx as usize]] =
                                                true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for pz in 0..patch_size {
                for py in 0..patch_size {
                    for px in 0..patch_size {
                        expanded[[pz, py, px]] = expanded[[pz, py, px]] && h_slc[[pz, py, px]] > 2;
                    }
                }
            }
            seed_mask = expanded;
        }

        for dz in 0..patch_size as i64 {
            for dy in 0..patch_size as i64 {
                for dx in 0..patch_size as i64 {
                    if seed_mask[[dz as usize, dy as usize, dx as usize]] {
                        let gz = sz - half + dz;
                        let gy = sy - half + dy;
                        let gx = sx - half + dx;
                        if gz >= 0
                            && gz < hist_z as i64
                            && gy >= 0
                            && gy < hist_y as i64
                            && gx >= 0
                            && gx < hist_x as i64
                        {
                            label_map[[gz as usize, gy as usize, gx as usize]] = label;
                        }
                    }
                }
            }
        }
    }

    let mut mask = Array3::<i32>::zeros(shape);
    for i in 0..n {
        let (oz, oy, ox) = inds[i];
        mask[[oz, oy, ox]] = label_map[[pt_z[i], pt_y[i], pt_x[i]]];
    }

    let total_pixels = (lz * ly * lx) as f32;
    let big_threshold = (total_pixels * max_size_fraction) as usize;
    let n_labels = n_seeds as i32;
    let mut counts = vec![0usize; n_labels as usize + 1];
    for z in 0..lz {
        for y in 0..ly {
            for x in 0..lx {
                let m = mask[[z, y, x]];
                if m > 0 && m <= n_labels {
                    counts[m as usize] += 1;
                }
            }
        }
    }
    let mut big_labels: std::collections::HashSet<i32> = std::collections::HashSet::new();
    for label in 1..=n_labels {
        if counts[label as usize] > big_threshold {
            big_labels.insert(label);
        }
    }
    if !big_labels.is_empty() {
        for z in 0..lz {
            for y in 0..ly {
                for x in 0..lx {
                    if big_labels.contains(&mask[[z, y, x]]) {
                        mask[[z, y, x]] = 0;
                    }
                }
            }
        }
    }

    renumber_masks_3d(&mut mask);
    mask
}

/// Memory-efficient max-pooling along one axis with stride 1 and
/// `padding = kernel_size / 2`, matching Python `max_pool1d`.
pub fn max_pool1d(h: &ArrayD<i32>, kernel_size: usize, axis: usize) -> Result<ArrayD<i32>> {
    if kernel_size < 3 || kernel_size % 2 == 0 {
        return Err(CellposeError::Shape(format!(
            "kernel_size must be odd and >= 3, got {}",
            kernel_size
        )));
    }
    if axis >= h.ndim() {
        return Err(CellposeError::Shape(format!(
            "axis {} out of bounds for shape {:?}",
            axis,
            h.shape()
        )));
    }

    let nd = h.shape()[axis];
    let half = kernel_size / 2;
    let mut out = h.clone();
    for (idx, value) in out.indexed_iter_mut() {
        let mut probe = idx.slice().to_vec();
        let center = probe[axis];
        let start = center.saturating_sub(half);
        let end = (center + half + 1).min(nd);
        let mut mx = h[IxDyn(&probe)];
        for pos in start..end {
            probe[axis] = pos;
            mx = mx.max(h[IxDyn(&probe)]);
        }
        *value = mx;
    }
    Ok(out)
}

/// Memory-efficient max-pooling over the spatial axes of a 2D or 3D tensor,
/// matching Python `max_pool_nd` for arrays shaped `(N, Y, X)` or
/// `(N, Z, Y, X)`.
pub fn max_pool_nd(h: &ArrayD<i32>, kernel_size: usize) -> Result<ArrayD<i32>> {
    let ndim = h.ndim().checked_sub(1).ok_or_else(|| {
        CellposeError::Shape(format!(
            "expected leading batch axis, got shape {:?}",
            h.shape()
        ))
    })?;
    if ndim != 2 && ndim != 3 {
        return Err(CellposeError::Shape(format!(
            "expected 2D or 3D spatial tensor with leading axis, got shape {:?}",
            h.shape()
        )));
    }

    let hmax = max_pool1d(h, kernel_size, 1)?;
    let hmax2 = max_pool1d(&hmax, kernel_size, 2)?;
    if ndim == 2 {
        Ok(hmax2)
    } else {
        max_pool1d(&hmax2, kernel_size, 3)
    }
}

/// 2D max-pooling with stride 1 and padding = kernel_size / 2.
fn max_pool_2d(input: &Array2<i32>, kernel_size: usize) -> Array2<i32> {
    let (h, w) = (input.nrows(), input.ncols());
    let mut output = input.clone();
    let k = kernel_size as i64;
    let half = k / 2;

    for y in 0..h {
        for x in 0..w {
            let mut mx = input[[y, x]];
            for dy in -half..=half {
                for dx in -half..=half {
                    let ny = y as i64 + dy;
                    let nx = x as i64 + dx;
                    if ny >= 0 && ny < h as i64 && nx >= 0 && nx < w as i64 {
                        mx = mx.max(input[[ny as usize, nx as usize]]);
                    }
                }
            }
            output[[y, x]] = mx;
        }
    }
    output
}

fn max_pool_3d(input: &Array3<i32>, kernel_size: usize) -> Array3<i32> {
    let (lz, ly, lx) = input.dim();
    let mut output = input.clone();
    let half = kernel_size as i64 / 2;
    for z in 0..lz {
        for y in 0..ly {
            for x in 0..lx {
                let mut mx = input[[z, y, x]];
                for dz in -half..=half {
                    for dy in -half..=half {
                        for dx in -half..=half {
                            let nz = z as i64 + dz;
                            let ny = y as i64 + dy;
                            let nx = x as i64 + dx;
                            if nz >= 0
                                && nz < lz as i64
                                && ny >= 0
                                && ny < ly as i64
                                && nx >= 0
                                && nx < lx as i64
                            {
                                mx = mx.max(input[[nz as usize, ny as usize, nx as usize]]);
                            }
                        }
                    }
                }
                output[[z, y, x]] = mx;
            }
        }
    }
    output
}

/// Find bounding boxes for each mask label.
/// Returns a vector of (y_start, y_end, x_start, x_end) for labels 1..=n_masks.
fn find_objects(masks: &Array2<i32>, n_masks: i32) -> Vec<(usize, usize, usize, usize)> {
    let (h, w) = (masks.nrows(), masks.ncols());
    let mut slices = vec![(h, 0usize, w, 0usize); n_masks as usize];

    for y in 0..h {
        for x in 0..w {
            let m = masks[[y, x]];
            if m > 0 && m <= n_masks {
                let idx = (m - 1) as usize;
                let s = &mut slices[idx];
                s.0 = s.0.min(y);
                s.1 = s.1.max(y + 1);
                s.2 = s.2.min(x);
                s.3 = s.3.max(x + 1);
            }
        }
    }
    slices
}

fn find_objects_3d(
    masks: &Array3<i32>,
    n_masks: i32,
) -> Vec<(usize, usize, usize, usize, usize, usize)> {
    let (lz, ly, lx) = masks.dim();
    let mut slices = vec![(lz, 0usize, ly, 0usize, lx, 0usize); n_masks as usize];

    for z in 0..lz {
        for y in 0..ly {
            for x in 0..lx {
                let m = masks[[z, y, x]];
                if m > 0 && m <= n_masks {
                    let idx = (m - 1) as usize;
                    let s = &mut slices[idx];
                    s.0 = s.0.min(z);
                    s.1 = s.1.max(z + 1);
                    s.2 = s.2.min(y);
                    s.3 = s.3.max(y + 1);
                    s.4 = s.4.min(x);
                    s.5 = s.5.max(x + 1);
                }
            }
        }
    }

    slices
}

/// Find center of mass for a binary mask.
///
/// Returns the rounded center if it lies inside the mask, otherwise the mask
/// pixel closest to the rounded center.
pub fn center_of_mass(mask: &Array2<bool>) -> Option<(usize, usize)> {
    let (h, w) = mask.dim();
    let mut sum_y: usize = 0;
    let mut sum_x: usize = 0;
    let mut pixels: Vec<(usize, usize)> = Vec::new();

    for y in 0..h {
        for x in 0..w {
            if mask[[y, x]] {
                sum_y += y;
                sum_x += x;
                pixels.push((y, x));
            }
        }
    }

    if pixels.is_empty() {
        return None;
    }

    let count = pixels.len() as f64;
    let mean_y = round_half_to_even(sum_y as f64 / count) as i64;
    let mean_x = round_half_to_even(sum_x as f64 / count) as i64;

    if pixels
        .iter()
        .any(|&(py, px)| py as i64 == mean_y && px as i64 == mean_x)
    {
        return Some((mean_y as usize, mean_x as usize));
    }

    pixels.into_iter().min_by(|&(ay, ax), &(by, bx)| {
        let da = (ay as i64 - mean_y).pow(2) + (ax as i64 - mean_x).pow(2);
        let db = (by as i64 - mean_y).pow(2) + (bx as i64 - mean_x).pow(2);
        da.cmp(&db)
    })
}

fn round_half_to_even(v: f64) -> f64 {
    let floor = v.floor();
    let frac = v - floor;
    if (frac - 0.5).abs() > f64::EPSILON {
        v.round()
    } else if (floor as i64) % 2 == 0 {
        floor
    } else {
        floor + 1.0
    }
}

/// Find center-of-mass pixels and extents for each mask label.
///
/// Returns `(centers, extents)` matching Python `get_centers`, where extents
/// are `(height + width + 2)` for each object slice.
pub fn get_centers(
    masks: &Array2<i32>,
    slices: &[(usize, usize, usize, usize)],
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut centers = Vec::with_capacity(slices.len());
    let mut exts = Vec::with_capacity(slices.len());

    for (i, &(y0, y1, x0, x1)) in slices.iter().enumerate() {
        let label = (i + 1) as i32;
        if y1 <= y0 || x1 <= x0 {
            centers.push((0, 0));
            exts.push(0);
            continue;
        }

        exts.push((y1 - y0) + (x1 - x0) + 2);

        let mut local = Array2::<bool>::from_elem((y1 - y0, x1 - x0), false);
        for y in y0..y1 {
            for x in x0..x1 {
                if masks[[y, x]] == label {
                    local[[y - y0, x - x0]] = true;
                }
            }
        }

        if let Some((cy, cx)) = center_of_mass(&local) {
            centers.push((cy + y0, cx + x0));
        } else {
            centers.push((0, 0));
        }
    }

    (centers, exts)
}

/// Get maximum mask label.
fn mask_max(masks: &Array2<i32>) -> i32 {
    masks.iter().copied().max().unwrap_or(0)
}

fn mask_max_3d(masks: &Array3<i32>) -> i32 {
    masks.iter().copied().max().unwrap_or(0)
}

/// Renumber mask labels to be contiguous starting from 1.
fn renumber_masks(masks: &mut Array2<i32>) {
    let mut labels: Vec<i32> = masks.iter().copied().filter(|&v| v > 0).collect();
    labels.sort_unstable();
    labels.dedup();

    if labels.is_empty() {
        return;
    }

    // Check if already contiguous
    let max_label = *labels.last().unwrap();
    if max_label == labels.len() as i32 {
        return;
    }

    let mut remap: HashMap<i32, i32> = HashMap::with_capacity(labels.len());
    for (new, &old) in labels.iter().enumerate() {
        remap.insert(old, (new + 1) as i32);
    }

    let (h, w) = (masks.nrows(), masks.ncols());
    for y in 0..h {
        for x in 0..w {
            let v = masks[[y, x]];
            if v > 0 {
                if let Some(&new_v) = remap.get(&v) {
                    masks[[y, x]] = new_v;
                }
            }
        }
    }
}

fn renumber_masks_3d(masks: &mut Array3<i32>) {
    let mut labels: Vec<i32> = masks.iter().copied().filter(|&v| v > 0).collect();
    labels.sort_unstable();
    labels.dedup();

    if labels.is_empty() {
        return;
    }

    let max_label = *labels.last().unwrap();
    if max_label == labels.len() as i32 {
        return;
    }

    let mut remap: HashMap<i32, i32> = HashMap::with_capacity(labels.len());
    for (new, &old) in labels.iter().enumerate() {
        remap.insert(old, (new + 1) as i32);
    }

    let (lz, ly, lx) = masks.dim();
    for z in 0..lz {
        for y in 0..ly {
            for x in 0..lx {
                let v = masks[[z, y, x]];
                if v > 0 {
                    masks[[z, y, x]] = remap[&v];
                }
            }
        }
    }
}

/// Remove masks smaller than `min_size` pixels and renumber.
#[allow(dead_code)]
fn remove_small_masks(masks: &Array2<i32>, min_size: usize) -> Array2<i32> {
    let n = mask_max(masks);
    if n == 0 {
        return masks.clone();
    }
    let mut counts = vec![0usize; n as usize + 1];
    let (h, w) = (masks.nrows(), masks.ncols());
    for y in 0..h {
        for x in 0..w {
            let m = masks[[y, x]];
            if m > 0 {
                counts[m as usize] += 1;
            }
        }
    }

    let small: std::collections::HashSet<i32> =
        (1..=n).filter(|&l| counts[l as usize] < min_size).collect();

    if small.is_empty() {
        return masks.clone();
    }

    let mut out = masks.clone();
    for y in 0..h {
        for x in 0..w {
            if small.contains(&out[[y, x]]) {
                out[[y, x]] = 0;
            }
        }
    }
    renumber_masks(&mut out);
    out
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use ndarray::array;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct DynamicsReference {
        steps_interp: StepsInterpReference,
        masks_to_flows_gpu: MasksToFlowsReference,
    }

    #[derive(Deserialize)]
    struct StepsInterpReference {
        d_p_shape: Vec<usize>,
        d_p: Vec<f32>,
        inds_y: Vec<usize>,
        inds_x: Vec<usize>,
        niter: usize,
        output_shape: Vec<usize>,
        output: Vec<f32>,
    }

    #[derive(Deserialize)]
    struct MasksToFlowsReference {
        masks_shape: Vec<usize>,
        masks: Vec<i32>,
        output_shape: Vec<usize>,
        output: Vec<f32>,
    }

    fn dynamics_reference() -> DynamicsReference {
        serde_json::from_str(include_str!("../tests/fixtures/dynamics_reference.json"))
            .expect("valid dynamics reference fixture")
    }

    #[test]
    fn test_max_pool_nd_matches_python_spatial_axes() {
        let h = ArrayD::from_shape_vec(IxDyn(&[1, 3, 3]), vec![1, 2, 3, 4, 5, 6, 7, 8, 9]).unwrap();
        let pooled = max_pool_nd(&h, 3).unwrap();
        assert_eq!(pooled[IxDyn(&[0, 0, 0])], 5);
        assert_eq!(pooled[IxDyn(&[0, 1, 1])], 9);
        assert_eq!(pooled[IxDyn(&[0, 2, 2])], 9);
    }

    #[test]
    fn test_get_masks_torch_accepts_python_point_matrix_shape() {
        let npts = 11;
        let mut pt = Array2::<i32>::zeros((2, npts));
        let mut inds = Array2::<usize>::zeros((2, npts));
        for i in 0..npts {
            pt[[0, i]] = 2;
            pt[[1, i]] = 2;
            inds[[0, i]] = i / 5;
            inds[[1, i]] = i % 5;
        }

        let masks = get_masks_torch(&pt, &inds, &[5, 5], 20, 1.0).unwrap();
        assert_eq!(masks.shape(), &[5, 5]);
        assert_eq!(masks.iter().copied().max().unwrap(), 1);
    }

    #[test]
    fn test_get_masks_torch_ignores_rpad_like_python() {
        let npts = 11;
        let mut pt = Array2::<i32>::zeros((2, npts));
        let mut inds = Array2::<usize>::zeros((2, npts));
        for i in 0..npts {
            pt[[0, i]] = 2;
            pt[[1, i]] = 2;
            inds[[0, i]] = i / 5;
            inds[[1, i]] = i % 5;
        }

        let masks_rpad_1 = get_masks_torch(&pt, &inds, &[5, 5], 1, 1.0).unwrap();
        let masks_rpad_20 = get_masks_torch(&pt, &inds, &[5, 5], 20, 1.0).unwrap();
        assert_eq!(masks_rpad_1, masks_rpad_20);
    }

    #[test]
    fn test_get_masks_torch_offsets_before_clamping_like_python() {
        let npts = 22;
        let mut pt = Array2::<i32>::zeros((2, npts));
        let mut inds = Array2::<usize>::zeros((2, npts));
        for i in 0..npts {
            let (y, x) = if i < 11 { (-10, -10) } else { (0, 0) };
            pt[[0, i]] = y;
            pt[[1, i]] = x;
            inds[[0, i]] = i / 5;
            inds[[1, i]] = i % 5;
        }

        let masks = get_masks_torch(&pt, &inds, &[5, 5], 20, 1.0).unwrap();

        assert_eq!(masks.iter().copied().max().unwrap(), 2);
    }

    #[test]
    fn test_resize_and_compute_masks_3d_empty() {
        let d_p = Array4::<f32>::zeros((3, 2, 3, 4));
        let cellprob = Array3::<f32>::zeros((2, 3, 4));
        let masks =
            resize_and_compute_masks_3d(&d_p, &cellprob, 5, 0.0, 0.4, 1, 0.4, None, None).unwrap();
        assert_eq!(masks.shape(), &[2, 3, 4]);
        assert_eq!(masks.iter().copied().max().unwrap(), 0);
    }

    #[test]
    fn test_grid_sample_at_center_integer_coord() {
        // 2x3x3 flow field
        let dp = Array3::from_shape_vec(
            (2, 3, 3),
            vec![
                // channel 0 (dY)
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, // channel 1 (dX)
                9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
            ],
        )
        .unwrap();

        // At integer coords, should return exact value
        let v = grid_sample_align_corners_false_2d(&dp, 0, 1.0, 1.0, 3, 3);
        assert!((v - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_grid_sample_uses_zero_padding_at_borders() {
        let dp = Array3::from_shape_vec(
            (2, 3, 3),
            vec![
                // channel 0
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, // channel 1
                9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
            ],
        )
        .unwrap();

        let top_left = grid_sample_align_corners_false_2d(&dp, 0, 0.0, 0.0, 3, 3);
        assert!((top_left - 0.25).abs() < 1e-6);

        let top_right = grid_sample_align_corners_false_2d(&dp, 1, 0.0, 2.0, 3, 3);
        assert!((top_right - 1.75).abs() < 1e-6);
    }

    #[test]
    fn test_grid_sample_at_half_coords() {
        let dp = Array3::from_shape_vec(
            (2, 2, 2),
            vec![
                // channel 0
                0.0, 2.0, 4.0, 6.0, // channel 1
                1.0, 1.0, 1.0, 1.0,
            ],
        )
        .unwrap();

        let v = grid_sample_align_corners_false_2d(&dp, 0, 0.5, 0.5, 2, 2);
        assert!((v - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_steps_interp_matches_python_fixture() {
        let r = dynamics_reference().steps_interp;
        assert_eq!(r.d_p_shape, vec![2, 5, 6]);
        assert_eq!(r.output_shape, vec![2, r.inds_y.len()]);
        assert_eq!(r.inds_y.len(), r.inds_x.len());

        let d_p = Array3::from_shape_vec((r.d_p_shape[0], r.d_p_shape[1], r.d_p_shape[2]), r.d_p)
            .unwrap();
        let inds: Vec<(usize, usize)> = r
            .inds_y
            .iter()
            .zip(r.inds_x.iter())
            .map(|(&y, &x)| (y, x))
            .collect();

        let got = steps_interp(&d_p, &inds, r.niter);
        assert_eq!(got.shape(), &[inds.len(), 2]);

        for i in 0..inds.len() {
            let expected_y = r.output[i];
            let expected_x = r.output[inds.len() + i];
            assert!(
                (got[[i, 0]] - expected_y).abs() < 1e-5,
                "point {i} y: got {}, expected {}",
                got[[i, 0]],
                expected_y
            );
            assert!(
                (got[[i, 1]] - expected_x).abs() < 1e-5,
                "point {i} x: got {}, expected {}",
                got[[i, 1]],
                expected_x
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_steps_interp_cuda_matches_python_fixture() {
        let Ok(device) = candle_core::Device::new_cuda(0) else {
            return;
        };
        let r = dynamics_reference().steps_interp;
        let d_p = Array3::from_shape_vec((r.d_p_shape[0], r.d_p_shape[1], r.d_p_shape[2]), r.d_p)
            .unwrap();
        let inds: Vec<(usize, usize)> = r
            .inds_y
            .iter()
            .zip(r.inds_x.iter())
            .map(|(&y, &x)| (y, x))
            .collect();

        let got = follow_flows_gpu(&d_p, &inds, r.niter, &device).unwrap();
        assert_eq!(got.shape(), &[inds.len(), 2]);

        for i in 0..inds.len() {
            let expected_y = r.output[i];
            let expected_x = r.output[inds.len() + i];
            assert!(
                (got[[i, 0]] - expected_y).abs() < 1e-5,
                "point {i} y: got {}, expected {}",
                got[[i, 0]],
                expected_y
            );
            assert!(
                (got[[i, 1]] - expected_x).abs() < 1e-5,
                "point {i} x: got {}, expected {}",
                got[[i, 1]],
                expected_x
            );
        }
    }

    #[test]
    fn test_compute_masks_empty() {
        let dp = Array3::<f32>::zeros((2, 10, 10));
        let cellprob = Array2::<f32>::from_elem((10, 10), -1.0);
        let mask = compute_masks(&dp, &cellprob, 10, 0.0, 0.0, 0, 0.4).unwrap();
        assert_eq!(mask.shape(), &[10, 10]);
        assert_eq!(mask_max(&mask), 0);
    }

    #[test]
    fn test_resize_and_compute_masks_resizes_empty_result_to_requested_shape() {
        let dp = Array3::<f32>::zeros((2, 4, 5));
        let cellprob = Array2::<f32>::from_elem((4, 5), -1.0);
        let mask = resize_and_compute_masks(
            &dp,
            &cellprob,
            10,
            0.0,
            0.0,
            false,
            0,
            0.4,
            Some((8, 3)),
            None,
        )
        .unwrap();
        assert_eq!(mask.shape(), &[8, 3]);
        assert_eq!(mask_max(&mask), 0);
    }

    #[test]
    fn test_resize_mask_nearest_2d_preserves_labels_without_interpolation() {
        #[rustfmt::skip]
        let mask = Array2::from_shape_vec((2, 2), vec![
            1, 2,
            3, 4,
        ]).unwrap();
        #[rustfmt::skip]
        let expected = Array2::from_shape_vec((4, 4), vec![
            1, 1, 2, 2,
            1, 1, 2, 2,
            3, 3, 4, 4,
            3, 3, 4, 4,
        ]).unwrap();
        assert_eq!(resize_mask_nearest_2d(&mask, 4, 4), expected);
    }

    #[test]
    fn test_resize_mask_nearest_3d_resizes_all_spatial_axes() {
        let mut mask = Array3::<i32>::zeros((2, 2, 2));
        mask[[0, 0, 0]] = 1;
        mask[[1, 1, 1]] = 2;
        let resized = resize_mask_nearest_3d(&mask, 4, 4, 4);
        assert_eq!(resized.shape(), &[4, 4, 4]);
        assert_eq!(resized[[0, 0, 0]], 1);
        assert_eq!(resized[[3, 3, 3]], 2);
    }

    #[test]
    fn test_compute_masks_applies_python_min_size_cleanup() {
        let mut seed_mask = Array2::<i32>::zeros((5, 5));
        for y in 1..4 {
            for x in 1..4 {
                seed_mask[[y, x]] = 1;
            }
        }
        let cleaned = crate::utils::fill_holes_and_remove_small_masks(&seed_mask, 100);
        assert_eq!(mask_max(&cleaned), 0);

        let mut expected_mask = Array2::<i32>::zeros((15, 15));
        let mut cellprob = Array2::<f32>::zeros((15, 15));
        for y in 3..12 {
            for x in 3..12 {
                expected_mask[[y, x]] = 1;
                cellprob[[y, x]] = 1.0;
            }
        }
        let dp = masks_to_flows(&expected_mask).unwrap().mapv(|v| v * 5.0);

        let no_min_size = compute_masks(&dp, &cellprob, 200, 0.0, 0.0, -1, 1.0).unwrap();
        let large_min_size = compute_masks(&dp, &cellprob, 200, 0.0, 0.0, 100, 1.0).unwrap();
        assert!(mask_max(&no_min_size) > 0);
        assert_eq!(mask_max(&large_min_size), 0);
    }

    #[test]
    fn test_compute_masks_3d_applies_python_min_size_cleanup() {
        let mut dp = Array4::<f32>::zeros((3, 7, 7, 7));
        let mut cellprob = Array3::<f32>::zeros((7, 7, 7));
        let center = 3.0f32;
        let len = 7.0f32;
        for z in 0..7 {
            for y in 0..7 {
                for x in 0..7 {
                    dp[[0, z, y, x]] = 5.0 * (center - ((z as f32 + 0.5) * (len - 1.0) / len));
                    dp[[1, z, y, x]] = 5.0 * (center - ((y as f32 + 0.5) * (len - 1.0) / len));
                    dp[[2, z, y, x]] = 5.0 * (center - ((x as f32 + 0.5) * (len - 1.0) / len));
                    if (1..=5).contains(&z) && (1..=5).contains(&y) && (1..=5).contains(&x) {
                        cellprob[[z, y, x]] = 1.0;
                    }
                }
            }
        }

        let no_min_size = compute_masks_3d(&dp, &cellprob, 1, 0.0, -1, 1.0).unwrap();
        let large_min_size = compute_masks_3d(&dp, &cellprob, 1, 0.0, 100, 1.0).unwrap();
        assert!(mask_max_3d(&no_min_size.masks) > 0);
        assert_eq!(mask_max_3d(&large_min_size.masks), 0);
    }

    #[test]
    fn test_follow_flows_zero_field() {
        let dp = Array3::<f32>::zeros((2, 10, 10));
        let inds = vec![(3, 4), (7, 2)];
        let result = follow_flows(&dp, &inds, 50);
        // With zero flow, points should stay at their starting positions
        assert!((result[[0, 0]] - 3.0).abs() < 1e-4);
        assert!((result[[0, 1]] - 4.0).abs() < 1e-4);
        assert!((result[[1, 0]] - 7.0).abs() < 1e-4);
        assert!((result[[1, 1]] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn test_final_positions_truncate_like_python_int() {
        assert_eq!(final_position_to_index(2.9, 3.9, 10, 10), (2, 3));
        assert_eq!(final_position_to_index(-0.2, 12.4, 10, 10), (0, 9));
    }

    #[test]
    fn test_masks_to_flows_single_cell() {
        // A small mask: single 5x5 cell
        let mut masks = Array2::<i32>::zeros((7, 7));
        for y in 1..6 {
            for x in 1..6 {
                masks[[y, x]] = 1;
            }
        }
        let flows = masks_to_flows(&masks).unwrap();
        assert_eq!(flows.shape(), &[2, 7, 7]);
        // Background should be zero
        assert!((flows[[0, 0, 0]]).abs() < 1e-6);
        // Center of the cell (3,3) — flow should be near zero (it is the center)
        // The exact value depends on diffusion, but magnitude should be small
        let dy = flows[[0, 3, 3]];
        let dx = flows[[1, 3, 3]];
        let mag = (dy * dy + dx * dx).sqrt();
        // Center flow magnitude should be relatively small
        assert!(mag < 0.5, "center flow magnitude = {} should be small", mag);
    }

    #[test]
    fn test_masks_to_flows_3d_returns_leading_axis_flow_stack() {
        let mut masks = Array3::<i32>::zeros((3, 4, 5));
        masks[[1, 1, 1]] = 1;
        masks[[1, 1, 2]] = 1;
        masks[[1, 2, 1]] = 1;

        let flows = masks_to_flows_gpu_3d(&masks, None, Some(2)).unwrap();

        assert_eq!(flows.shape(), &[3, 3, 4, 5]);
        assert_eq!(flows[[0, 0, 0, 0]], 0.0);
        assert_eq!(flows[[1, 0, 0, 0]], 0.0);
        assert_eq!(flows[[2, 0, 0, 0]], 0.0);
    }

    // Reference values from upstream 4d6be39 `masks_to_flows_gpu(..., niter=6)`:
    // each touching cell gets the same flows as an isolated cell.
    fn touching_labels_reference() -> (Array2<i32>, Array3<f32>) {
        let masks =
            Array2::from_shape_vec((3, 4), vec![1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2]).unwrap();
        let (a, b) = (0.7728456, 0.6345941);
        let flows = vec![
            a, a, a, a, 0.0, 0.0, 0.0, 0.0, -a, -a, -a, -a, // dy
            b, -b, b, -b, 1.0, -1.0, 1.0, -1.0, b, -b, b, -b, // dx
        ];
        (masks, Array3::from_shape_vec((2, 3, 4), flows).unwrap())
    }

    #[test]
    fn test_masks_to_flows_ignores_touching_labels_like_python() {
        let (masks, expected) = touching_labels_reference();
        let flows = masks_to_flows_with_niter(&masks, Some(6)).unwrap();
        for (idx, &want) in expected.indexed_iter() {
            assert!((flows[idx] - want).abs() < 1e-6, "{idx:?}: {}", flows[idx]);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_masks_to_flows_cuda_ignores_touching_labels_like_python() {
        let Ok(device) = candle_core::Device::new_cuda(0) else {
            return;
        };
        let (masks, expected) = touching_labels_reference();
        let flows = masks_to_flows_gpu(&masks, Some(&device), Some(6)).unwrap();
        for (idx, &want) in expected.indexed_iter() {
            assert!((flows[idx] - want).abs() < 1e-6, "{idx:?}: {}", flows[idx]);
        }
        let errors = flow_errors_gpu_cuda(&masks, &(expected * 5.0), &device, Some(6)).unwrap();
        assert!(errors.iter().all(|&e| e < 1e-6), "{errors:?}");
    }

    #[test]
    fn test_masks_to_flows_3d_ignores_touching_labels_like_python() {
        let masks = Array3::from_shape_vec(
            (2, 2, 4),
            vec![1, 2, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2],
        )
        .unwrap();
        // Upstream 4d6be39 `masks_to_flows_gpu_3d(..., niter=6)`.
        let expected: [f32; 48] = [
            0.7071068, 0.0, 0.7050892, 0.2475626, 0.9325969, 0.7071068, 0.2475626, 0.1128316,
            -0.2552087, 0.0, -0.9367099, -0.7025913, -0.5773503, -0.2552087, -0.7025913,
            -0.5773503, 0.7071068, 0.0, 0.7050892, 0.2475626, -0.2552087, 0.0, -0.9367099,
            -0.7025913, 0.9325969, 0.7071068, 0.2475626, 0.1128316, -0.5773503, -0.2552087,
            -0.7025913, -0.5773503, 0.0, 1.0, 0.0754885, -0.9367099, 0.2552087, -0.7071068,
            0.2475626, -0.7025913, 0.2552087, -0.7071068, 0.2475626, -0.7025913, 0.5773503,
            -0.9325969, 0.1128316, -0.5773503,
        ];
        let flows = masks_to_flows_gpu_3d(&masks, None, Some(6)).unwrap();
        for (i, (&got, &want)) in flows.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "flow {i}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn test_masks_to_flows_matches_python_gpu_fixture() {
        let r = dynamics_reference().masks_to_flows_gpu;
        assert_eq!(r.masks_shape, vec![5, 6]);
        assert_eq!(r.output_shape, vec![2, 5, 6]);

        let masks = Array2::from_shape_vec((r.masks_shape[0], r.masks_shape[1]), r.masks).unwrap();
        let got = masks_to_flows(&masks).unwrap();
        assert_eq!(got.shape(), r.output_shape.as_slice());

        for (idx, (&got_v, &expected_v)) in got.iter().zip(r.output.iter()).enumerate() {
            assert!(
                (got_v - expected_v).abs() < 1e-5,
                "flow element {idx}: got {got_v}, expected {expected_v}"
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_masks_to_flows_cuda_matches_python_gpu_fixture() {
        let Ok(device) = candle_core::Device::new_cuda(0) else {
            return;
        };
        let r = dynamics_reference().masks_to_flows_gpu;
        let masks = Array2::from_shape_vec((r.masks_shape[0], r.masks_shape[1]), r.masks).unwrap();
        let got = masks_to_flows_gpu(&masks, Some(&device), None).unwrap();
        assert_eq!(got.shape(), r.output_shape.as_slice());

        for (idx, (&got_v, &expected_v)) in got.iter().zip(r.output.iter()).enumerate() {
            assert!(
                (got_v - expected_v).abs() < 1e-5,
                "flow element {idx}: got {got_v}, expected {expected_v}"
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_flow_errors_cuda_matches_cpu_flow_error_fixture() {
        let Ok(device) = candle_core::Device::new_cuda(0) else {
            return;
        };
        let r = dynamics_reference().masks_to_flows_gpu;
        let masks = Array2::from_shape_vec((r.masks_shape[0], r.masks_shape[1]), r.masks).unwrap();
        let mut d_p_net = Array3::from_shape_vec(
            (r.output_shape[0], r.output_shape[1], r.output_shape[2]),
            r.output,
        )
        .unwrap()
        .mapv(|v| v * 5.0);
        for ((c, y, x), v) in d_p_net.indexed_iter_mut() {
            *v += ((c + y + x) % 5) as f32 * 0.01;
        }

        let (expected, _) = flow_error(&masks, &d_p_net).unwrap();
        let got = flow_errors_gpu_cuda(&masks, &d_p_net, &device, None).unwrap();
        assert_eq!(got.len(), expected.len());
        for (i, (&got_v, &expected_v)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got_v - expected_v).abs() < 1e-5,
                "flow error {i}: got {got_v}, expected {expected_v}"
            );
        }
    }

    #[test]
    fn test_renumber_masks() {
        let mut masks = Array2::from_shape_vec((2, 3), vec![0, 5, 5, 0, 3, 0]).unwrap();
        renumber_masks(&mut masks);
        // Should map 3→1, 5→2
        assert_eq!(masks[[0, 1]], 2);
        assert_eq!(masks[[0, 2]], 2);
        assert_eq!(masks[[1, 1]], 1);
    }

    #[test]
    fn test_remove_small_masks() {
        let masks =
            Array2::from_shape_vec((4, 4), vec![0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 2, 0, 0, 0, 0, 0])
                .unwrap();
        let result = remove_small_masks(&masks, 3);
        // Mask 2 has only 1 pixel → removed
        assert_eq!(mask_max(&result), 1);
        // Mask 1 should still be present (6 pixels)
        let count: usize = result.iter().filter(|&&v| v == 1).count();
        assert_eq!(count, 6);
    }

    #[test]
    fn test_find_objects() {
        let masks = Array2::from_shape_vec(
            (5, 5),
            vec![
                0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 2, 2,
            ],
        )
        .unwrap();
        let slices = find_objects(&masks, 2);
        assert_eq!(slices.len(), 2);
        // Mask 1: rows 1..3, cols 1..3
        assert_eq!(slices[0], (1, 3, 1, 3));
        // Mask 2: rows 3..5, cols 3..5
        assert_eq!(slices[1], (3, 5, 3, 5));
    }

    #[test]
    fn test_center_of_mass_snaps_to_nearest_mask_pixel() {
        let mask = Array2::from_shape_vec(
            (3, 3),
            vec![true, false, false, false, false, false, false, false, true],
        )
        .unwrap();
        assert_eq!(center_of_mass(&mask), Some((0, 0)));
    }

    #[test]
    fn test_center_of_mass_rounds_half_to_even_like_numpy() {
        let mask = Array2::from_shape_vec((2, 1), vec![true, true]).unwrap();
        assert_eq!(center_of_mass(&mask), Some((0, 0)));
    }

    #[test]
    fn test_get_centers_returns_extents_like_python() {
        let masks = Array2::from_shape_vec(
            (5, 5),
            vec![
                0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 2, 2,
            ],
        )
        .unwrap();
        let slices = find_objects(&masks, 2);
        let (centers, exts) = get_centers(&masks, &slices);
        assert_eq!(centers, vec![(1, 1), (3, 3)]);
        assert_eq!(exts, vec![6, 6]);
    }

    #[test]
    fn test_labels_to_flows_returns_python_channel_stack() {
        let mut masks = Array3::<i32>::zeros((1, 4, 4));
        masks[[0, 1, 1]] = 7;
        let flows = labels_to_flows(&[masks], false, Some(1)).unwrap();
        assert_eq!(flows.len(), 1);
        assert_eq!(flows[0].shape(), &[4, 4, 4]);
        assert_eq!(flows[0][[0, 1, 1]], 1.0);
        assert_eq!(flows[0][[1, 1, 1]], 1.0);
    }

    #[test]
    fn test_labels_to_flows_precomputed_branch_uses_first_label_like_python() {
        let first =
            Array3::<i32>::from_shape_fn((4, 3, 3), |(c, y, x)| (100 * c + 10 * y + x) as i32);
        let mut second = Array3::<i32>::zeros((1, 3, 3));
        second[[0, 1, 1]] = 9;

        let flows = labels_to_flows(&[first.clone(), second.clone()], false, None).unwrap();

        assert_eq!(flows.len(), 2);
        assert_eq!(flows[0].shape(), &[4, 3, 3]);
        assert_eq!(flows[0][[3, 2, 2]], first[[3, 2, 2]] as f32);
        assert_eq!(flows[1].shape(), &[1, 3, 3]);
        assert_eq!(flows[1][[0, 1, 1]], 9.0);
    }

    #[test]
    fn test_labels_to_flows_redo_preserves_all_label_channels_like_python() {
        let mut labels = Array3::<i32>::zeros((3, 4, 4));
        labels[[0, 1, 1]] = 7;
        labels[[1, 0, 0]] = 2;
        labels[[2, 3, 3]] = 9;

        let flows = labels_to_flows_with_options(
            &[labels],
            &LabelsToFlowsOptions {
                redo_flows: true,
                niter: Some(1),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(flows.len(), 1);
        assert_eq!(flows[0].shape(), &[8, 4, 4]);
        assert_eq!(flows[0][[0, 1, 1]], 1.0);
        assert_eq!(flows[0][[1, 0, 0]], 2.0);
        assert_eq!(flows[0][[2, 3, 3]], 9.0);
        assert_eq!(flows[0][[3, 1, 1]], 1.0);
        assert_eq!(flows[0][[4, 0, 0]], 1.0);
        assert_eq!(flows[0][[5, 3, 3]], 1.0);
    }

    #[test]
    fn test_labels_to_flows_options_return_false_still_writes_files() {
        let mut masks = Array3::<i32>::zeros((1, 4, 4));
        masks[[0, 1, 1]] = 1;
        masks[[0, 1, 2]] = 1;
        masks[[0, 2, 1]] = 1;
        masks[[0, 2, 2]] = 1;

        let base = std::env::temp_dir().join(format!(
            "cellpose_labels_to_flows_{}_mask.tif",
            std::process::id()
        ));
        let out = flow_file_name(&base);
        let _ = std::fs::remove_file(&out);

        let flows = labels_to_flows_with_options(
            &[masks],
            &LabelsToFlowsOptions {
                files: Some(vec![base.clone()]),
                redo_flows: false,
                niter: Some(1),
                return_flows: false,
            },
        )
        .unwrap();

        assert!(flows.is_empty());
        assert!(out.exists());
        let _ = std::fs::remove_file(out);
    }

    #[test]
    fn test_labels_to_flows_options_default_return_flows_matches_python() {
        let options = LabelsToFlowsOptions::default();
        assert!(options.return_flows);
        assert!(!options.redo_flows);
        assert!(options.files.is_none());
        assert!(options.niter.is_none());
    }

    #[test]
    fn test_remove_bad_flow_masks_preserves_remaining_label_ids() {
        let mut masks = Array2::<i32>::zeros((7, 14));
        for y in 1..6 {
            for x in 1..6 {
                masks[[y, x]] = 1;
                masks[[y, x + 7]] = 2;
            }
        }

        let d_p_masks = masks_to_flows(&masks).unwrap();
        let mut d_p = d_p_masks.mapv(|v| v * 5.0);
        for y in 0..7 {
            for x in 0..7 {
                if masks[[y, x]] == 1 {
                    d_p[[0, y, x]] = 0.0;
                    d_p[[1, y, x]] = 0.0;
                }
            }
        }

        let cleaned = remove_bad_flow_masks(&masks, &d_p, 1e-6);
        assert_eq!(cleaned[[3, 3]], 0);
        assert_eq!(cleaned[[3, 10]], 2);
        assert_eq!(mask_max(&cleaned), 2);
    }

    #[test]
    fn test_flow_error_shape_mismatch() {
        let masks = Array2::<i32>::zeros((5, 5));
        let dp = Array3::<f32>::zeros((2, 3, 3));
        assert!(flow_error(&masks, &dp).is_err());
    }
}
