//! Flow dynamics and mask computation.
//!
//! Port of cellpose/dynamics.py — Euler integration of flow fields,
//! histogram-based mask clustering, diffusion-based mask-to-flow conversion,
//! and flow error quality control.

use std::collections::HashMap;

use candle_core::{DType, Tensor};
use ndarray::{Array1, Array2, Array3};

use crate::error::{CellposeError, Result};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Main entry point: convert a flow field and cell probability map into
/// labelled instance masks.
///
/// # Arguments
/// * `dp` — flow field of shape `(2, H, W)` where `dp[0]` is dY and `dp[1]` is dX.
/// * `cellprob` — cell probability map of shape `(H, W)`.
/// * `niter` — number of Euler-integration steps.
/// * `cellprob_threshold` — pixels with probability below this are ignored.
/// * `flow_threshold` — masks whose flow error exceeds this are discarded.
///   Set to `0.0` to skip flow-error QC.
/// * `min_size` — masks smaller than this (in pixels) are removed.  Set to
///   `-1` or `0` to skip.
/// * `max_size_fraction` — masks larger than this fraction of the total image
///   area are removed.
pub fn compute_masks(
    dp: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
) -> Result<Array2<i32>> {
    let (h, w) = (cellprob.nrows(), cellprob.ncols());

    if dp.shape() != [2, h, w] {
        return Err(CellposeError::Shape(format!(
            "dp shape {:?} does not match cellprob shape ({}, {})",
            dp.shape(),
            h,
            w
        )));
    }

    // Find pixels above the cell probability threshold.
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

    if inds_y.is_empty() {
        return Ok(Array2::<i32>::zeros((h, w)));
    }

    // Mask the flow field: zero out flow for sub-threshold pixels and divide by 5
    // (matches Python: dP * (cellprob > thresh) / 5)
    let mut dp_masked = dp.clone();
    for y in 0..h {
        for x in 0..w {
            if cellprob[[y, x]] <= cellprob_threshold {
                dp_masked[[0, y, x]] = 0.0;
                dp_masked[[1, y, x]] = 0.0;
            } else {
                dp_masked[[0, y, x]] /= 5.0;
                dp_masked[[1, y, x]] /= 5.0;
            }
        }
    }

    // Euler integration: follow flows to convergence points
    let inds: Vec<(usize, usize)> = inds_y.iter().zip(inds_x.iter()).map(|(&y, &x)| (y, x)).collect();
    let p_final = follow_flows(&dp_masked, &inds, niter);

    // Convert final positions to integer pixel coordinates
    let n = inds.len();
    let mut p_int_y = Vec::with_capacity(n);
    let mut p_int_x = Vec::with_capacity(n);
    for i in 0..n {
        let py = p_final[[i, 0]].round() as i64;
        let px = p_final[[i, 1]].round() as i64;
        p_int_y.push(py.clamp(0, h as i64 - 1) as usize);
        p_int_x.push(px.clamp(0, w as i64 - 1) as usize);
    }

    // Histogram-based mask generation
    let mut mask = get_masks(
        &p_int_y,
        &p_int_x,
        &inds,
        (h, w),
        max_size_fraction,
    );

    // Flow-error quality control
    if flow_threshold > 0.0 && mask_max(&mask) > 0 {
        mask = remove_bad_flow_masks(&mask, dp, flow_threshold);
    }

    // Remove small masks
    if min_size > 0 {
        mask = remove_small_masks(&mask, min_size as usize);
    }

    Ok(mask)
}

/// GPU-accelerated version of `compute_masks`.
///
/// Same algorithm as `compute_masks`, but the expensive Euler integration
/// (`follow_flows`) runs on GPU using candle tensors, parallelizing across
/// all foreground pixels simultaneously.
///
/// Falls back to CPU `compute_masks` if `device` is CPU.
pub fn compute_masks_gpu(
    dp: &Array3<f32>,
    cellprob: &Array2<f32>,
    niter: usize,
    cellprob_threshold: f32,
    flow_threshold: f32,
    min_size: i32,
    max_size_fraction: f32,
    device: &candle_core::Device,
) -> Result<Array2<i32>> {
    // Fall back to CPU version if device is CPU
    if matches!(device, candle_core::Device::Cpu) {
        return compute_masks(dp, cellprob, niter, cellprob_threshold, flow_threshold, min_size, max_size_fraction);
    }

    let (h, w) = (cellprob.nrows(), cellprob.ncols());

    if dp.shape() != [2, h, w] {
        return Err(CellposeError::Shape(format!(
            "dp shape {:?} does not match cellprob shape ({}, {})",
            dp.shape(), h, w
        )));
    }

    // Find pixels above threshold
    let mut inds: Vec<(usize, usize)> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            if cellprob[[y, x]] > cellprob_threshold {
                inds.push((y, x));
            }
        }
    }

    if inds.is_empty() {
        return Ok(Array2::<i32>::zeros((h, w)));
    }

    // Mask the flow field
    let mut dp_masked = dp.clone();
    for y in 0..h {
        for x in 0..w {
            if cellprob[[y, x]] <= cellprob_threshold {
                dp_masked[[0, y, x]] = 0.0;
                dp_masked[[1, y, x]] = 0.0;
            } else {
                dp_masked[[0, y, x]] /= 5.0;
                dp_masked[[1, y, x]] /= 5.0;
            }
        }
    }

    // GPU Euler integration
    let t0 = std::time::Instant::now();
    let p_final = follow_flows_gpu(&dp_masked, &inds, niter, device)?;
    let euler_ms = t0.elapsed().as_millis();

    // Convert final positions to integer pixel coordinates
    let n = inds.len();
    let mut p_int_y = Vec::with_capacity(n);
    let mut p_int_x = Vec::with_capacity(n);
    for i in 0..n {
        let py = p_final[[i, 0]].round() as i64;
        let px = p_final[[i, 1]].round() as i64;
        p_int_y.push(py.clamp(0, h as i64 - 1) as usize);
        p_int_x.push(px.clamp(0, w as i64 - 1) as usize);
    }

    // Histogram-based mask generation (fast, stays on CPU)
    let mut mask = get_masks(&p_int_y, &p_int_x, &inds, (h, w), max_size_fraction);

    // Flow-error QC
    let t0 = std::time::Instant::now();
    if flow_threshold > 0.0 && mask_max(&mask) > 0 {
        mask = remove_bad_flow_masks(&mask, dp, flow_threshold);
    }
    let flow_qc_ms = t0.elapsed().as_millis();

    if min_size > 0 {
        mask = remove_small_masks(&mask, min_size as usize);
    }

    log::debug!("compute_masks_gpu: euler={}ms flow_qc={}ms fg_pixels={}", euler_ms, flow_qc_ms, inds.len());

    Ok(mask)
}

/// GPU-accelerated Euler integration of the flow field.
///
/// Uploads the flow field and starting positions to GPU, then iterates
/// with all N points updated in parallel per step.
fn follow_flows_gpu(
    dp: &Array3<f32>,
    inds: &[(usize, usize)],
    niter: usize,
    device: &candle_core::Device,
) -> Result<Array2<f32>> {
    let n = inds.len();
    if n == 0 {
        return Ok(Array2::<f32>::zeros((0, 2)));
    }

    let h = dp.shape()[1];
    let w = dp.shape()[2];

    // Upload flow field to GPU as (2, H*W) for flat indexing
    let dp_flat: Vec<f32> = dp.as_slice().unwrap_or(&dp.iter().copied().collect::<Vec<_>>()).to_vec();
    let dp_tensor = Tensor::from_vec(dp_flat, (2, h, w), device)
        .map_err(|e| CellposeError::Compute(format!("GPU tensor: {}", e)))?;
    // Reshape to (2, H*W) for gather
    let dp_flat_tensor = dp_tensor.reshape((2, h * w))
        .map_err(|e| CellposeError::Compute(format!("reshape: {}", e)))?;

    // Initial positions on GPU
    let pos_y_vec: Vec<f32> = inds.iter().map(|&(y, _)| y as f32).collect();
    let pos_x_vec: Vec<f32> = inds.iter().map(|&(_, x)| x as f32).collect();
    let mut pos_y = Tensor::from_vec(pos_y_vec, (n,), device)
        .map_err(|e| CellposeError::Compute(format!("pos_y: {}", e)))?;
    let mut pos_x = Tensor::from_vec(pos_x_vec, (n,), device)
        .map_err(|e| CellposeError::Compute(format!("pos_x: {}", e)))?;

    let h_max_f = (h as f32) - 1.0;
    let w_max_f = (w as f32) - 1.0;

    // Constants on GPU (all F32 to match positions)
    let zeros = Tensor::zeros((n,), DType::F32, device)
        .map_err(|e| CellposeError::Compute(format!("zeros: {}", e)))?;
    let h_max = Tensor::full(h_max_f, (n,), device)
        .map_err(|e| CellposeError::Compute(format!("h_max: {}", e)))?;
    let w_max = Tensor::full(w_max_f, (n,), device)
        .map_err(|e| CellposeError::Compute(format!("w_max: {}", e)))?;
    let ones_n = Tensor::ones((n,), DType::F32, device)
        .map_err(|e| CellposeError::Compute(format!("ones: {}", e)))?;

    // Extract flow channels once (outside loop)
    let dp_y = dp_flat_tensor.get(0)
        .map_err(|e| CellposeError::Compute(format!("get: {}", e)))?;
    let dp_x = dp_flat_tensor.get(1)
        .map_err(|e| CellposeError::Compute(format!("get: {}", e)))?;
    let w_scalar = w as f64;

    for _t in 0..niter {
        // Floor positions
        let y0 = pos_y.floor()
            .map_err(|e| CellposeError::Compute(format!("floor: {}", e)))?;
        let x0 = pos_x.floor()
            .map_err(|e| CellposeError::Compute(format!("floor: {}", e)))?;

        // Fractional parts
        let fy = (&pos_y - &y0)
            .map_err(|e| CellposeError::Compute(format!("sub: {}", e)))?;
        let fx = (&pos_x - &x0)
            .map_err(|e| CellposeError::Compute(format!("sub: {}", e)))?;

        // Clamp corner indices
        let y0c = y0.clamp(&zeros, &h_max)
            .map_err(|e| CellposeError::Compute(format!("clamp: {}", e)))?
            .to_dtype(DType::U32)
            .map_err(|e| CellposeError::Compute(format!("u32: {}", e)))?;
        let x0c = x0.clamp(&zeros, &w_max)
            .map_err(|e| CellposeError::Compute(format!("clamp: {}", e)))?
            .to_dtype(DType::U32)
            .map_err(|e| CellposeError::Compute(format!("u32: {}", e)))?;
        let y1c = (&y0 + 1.0f64)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
            .clamp(&zeros, &h_max)
            .map_err(|e| CellposeError::Compute(format!("clamp: {}", e)))?
            .to_dtype(DType::U32)
            .map_err(|e| CellposeError::Compute(format!("u32: {}", e)))?;
        let x1c = (&x0 + 1.0f64)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
            .clamp(&zeros, &w_max)
            .map_err(|e| CellposeError::Compute(format!("clamp: {}", e)))?
            .to_dtype(DType::U32)
            .map_err(|e| CellposeError::Compute(format!("u32: {}", e)))?;

        // Linear indices for the 4 corners: idx = y * W + x
        let y0f = y0c.to_dtype(DType::F32).map_err(|e| CellposeError::Compute(format!("f32: {}", e)))?;
        let x0f = x0c.to_dtype(DType::F32).map_err(|e| CellposeError::Compute(format!("f32: {}", e)))?;
        let y1f = y1c.to_dtype(DType::F32).map_err(|e| CellposeError::Compute(format!("f32: {}", e)))?;
        let x1f = x1c.to_dtype(DType::F32).map_err(|e| CellposeError::Compute(format!("f32: {}", e)))?;

        let idx00 = (y0f.affine(w_scalar, 0.0).map_err(|e| CellposeError::Compute(format!("affine: {}", e)))? + &x0f)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
            .to_dtype(DType::U32).map_err(|e| CellposeError::Compute(format!("u32: {}", e)))?;
        let idx01 = (y0f.affine(w_scalar, 0.0).map_err(|e| CellposeError::Compute(format!("affine: {}", e)))? + &x1f)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
            .to_dtype(DType::U32).map_err(|e| CellposeError::Compute(format!("u32: {}", e)))?;
        let idx10 = (y1f.affine(w_scalar, 0.0).map_err(|e| CellposeError::Compute(format!("affine: {}", e)))? + &x0f)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
            .to_dtype(DType::U32).map_err(|e| CellposeError::Compute(format!("u32: {}", e)))?;
        let idx11 = (y1f.affine(w_scalar, 0.0).map_err(|e| CellposeError::Compute(format!("affine: {}", e)))? + &x1f)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
            .to_dtype(DType::U32).map_err(|e| CellposeError::Compute(format!("u32: {}", e)))?;

        // Bilinear weights
        let w00 = ((&ones_n - &fy).map_err(|e| CellposeError::Compute(format!("sub: {}", e)))? * (&ones_n - &fx).map_err(|e| CellposeError::Compute(format!("sub: {}", e)))?)
            .map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?;
        let w01 = ((&ones_n - &fy).map_err(|e| CellposeError::Compute(format!("sub: {}", e)))? * &fx)
            .map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?;
        let w10 = (&fy * (&ones_n - &fx).map_err(|e| CellposeError::Compute(format!("sub: {}", e)))?)
            .map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?;
        let w11 = (&fy * &fx)
            .map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?;

        let dy = {
            let v00 = dp_y.index_select(&idx00, 0).map_err(|e| CellposeError::Compute(format!("gather: {}", e)))?;
            let v01 = dp_y.index_select(&idx01, 0).map_err(|e| CellposeError::Compute(format!("gather: {}", e)))?;
            let v10 = dp_y.index_select(&idx10, 0).map_err(|e| CellposeError::Compute(format!("gather: {}", e)))?;
            let v11 = dp_y.index_select(&idx11, 0).map_err(|e| CellposeError::Compute(format!("gather: {}", e)))?;
            ((&v00 * &w00).map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?
                + (&v01 * &w01).map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?
                + (&v10 * &w10).map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?
                + (&v11 * &w11).map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
        };

        let dx = {
            let v00 = dp_x.index_select(&idx00, 0).map_err(|e| CellposeError::Compute(format!("gather: {}", e)))?;
            let v01 = dp_x.index_select(&idx01, 0).map_err(|e| CellposeError::Compute(format!("gather: {}", e)))?;
            let v10 = dp_x.index_select(&idx10, 0).map_err(|e| CellposeError::Compute(format!("gather: {}", e)))?;
            let v11 = dp_x.index_select(&idx11, 0).map_err(|e| CellposeError::Compute(format!("gather: {}", e)))?;
            ((&v00 * &w00).map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?
                + (&v01 * &w01).map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?
                + (&v10 * &w10).map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?
                + (&v11 * &w11).map_err(|e| CellposeError::Compute(format!("mul: {}", e)))?)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
        };

        // Update positions and clamp
        pos_y = (&pos_y + &dy)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
            .clamp(&zeros, &h_max)
            .map_err(|e| CellposeError::Compute(format!("clamp: {}", e)))?;
        pos_x = (&pos_x + &dx)
            .map_err(|e| CellposeError::Compute(format!("add: {}", e)))?
            .clamp(&zeros, &w_max)
            .map_err(|e| CellposeError::Compute(format!("clamp: {}", e)))?;
    }

    // Copy results back to CPU
    let final_y: Vec<f32> = pos_y.to_vec1()
        .map_err(|e| CellposeError::Compute(format!("to_vec1: {}", e)))?;
    let final_x: Vec<f32> = pos_x.to_vec1()
        .map_err(|e| CellposeError::Compute(format!("to_vec1: {}", e)))?;

    let mut result = Array2::<f32>::zeros((n, 2));
    for i in 0..n {
        result[[i, 0]] = final_y[i];
        result[[i, 1]] = final_x[i];
    }
    Ok(result)
}

/// Euler integration of the flow field using bilinear interpolation.
///
/// Traces each starting pixel through `niter` steps of the vector field `dp`.
///
/// # Returns
/// An array of shape `(n_points, 2)` with final `(y, x)` positions.
pub fn follow_flows(
    dp: &Array3<f32>,
    inds: &[(usize, usize)],
    niter: usize,
) -> Array2<f32> {
    let n = inds.len();
    if n == 0 {
        return Array2::<f32>::zeros((0, 2));
    }
    steps_interp(dp, inds, niter)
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
    let centers = get_centers(masks, &slices);

    // Determine niter from largest extent
    let max_ext = slices.iter().map(|s| {
        let dy = s.1 - s.0;
        let dx = s.3 - s.2;
        dy + dx + 2
    }).max().unwrap_or(0);
    let n_iter = 2 * max_ext;

    // Build neighbor indices and validity for all mask pixels
    // Neighbors: 9-connected (self + 8 neighbors)
    let offsets: [(i32, i32); 9] = [
        (0, 0),
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1),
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

    // Build a spatial lookup: padded coords → pixel index
    let mut coord_to_idx: HashMap<(usize, usize), usize> = HashMap::with_capacity(n_pix);
    for i in 0..n_pix {
        coord_to_idx.insert((pix_y[i], pix_x[i]), i);
    }

    // Precompute neighbor indices as direct usize indices (no HashMap during diffusion)
    // For each pixel, store up to 9 neighbor indices. Use usize::MAX as sentinel for invalid.
    const INVALID: usize = usize::MAX;
    let mut nb_indices: Vec<[usize; 9]> = Vec::with_capacity(n_pix);
    let mut nb_counts: Vec<u32> = Vec::with_capacity(n_pix);
    for i in 0..n_pix {
        let mut indices = [INVALID; 9];
        let mut count = 0u32;
        for k in 0..9 {
            if is_neighbor[i][k] {
                if let Some(&idx) = coord_to_idx.get(&neighbors_yx[i][k]) {
                    indices[k] = idx;
                    count += 1;
                }
            }
        }
        nb_indices.push(indices);
        nb_counts.push(count);
    }

    // Diffusion: iterate heat from centers
    let t = vec![0.0f64; n_pix];

    // Centers in padded coords
    let mut med_indices: Vec<usize> = Vec::with_capacity(n_masks as usize);
    for c in &centers {
        let py = c.0 + 1; // padding offset
        let px = c.1 + 1;
        if let Some(&idx) = coord_to_idx.get(&(py, px)) {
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
        // Average over valid neighbors (parallelized with rayon)
        // Read from t_src, write to t_dst
        t_dst.par_iter_mut().enumerate().for_each(|(i, ti)| {
            let nbs = &nb_indices[i];
            let count = nb_counts[i];
            if count > 0 {
                let mut sum = 0.0;
                for k in 0..9 {
                    let idx = nbs[k];
                    if idx != INVALID {
                        sum += t_src[idx];
                    }
                }
                *ti = sum / count as f64;
            } else {
                *ti = t_src[i];
            }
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
        let t_up   = if nbs[1] != INVALID { t[nbs[1]] } else { 0.0 };
        let t_right= if nbs[4] != INVALID { t[nbs[4]] } else { 0.0 };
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

/// Compute per-mask flow error between network-predicted flows and
/// flows derived from the predicted masks.
///
/// # Returns
/// `(flow_errors, dp_masks)` where `flow_errors` has length `n_masks` and
/// `dp_masks` is the flow field derived from `masks`.
pub fn flow_error(
    masks: &Array2<i32>,
    dp_net: &Array3<f32>,
) -> Result<(Array1<f32>, Array3<f32>)> {
    let (h, w) = (masks.nrows(), masks.ncols());
    if dp_net.shape() != [2, h, w] {
        return Err(CellposeError::Shape(
            "dp_net shape does not match masks shape".to_string(),
        ));
    }

    let dp_masks = masks_to_flows(masks)?;
    let n_masks = mask_max(masks) as usize;
    let mut errors = Array1::<f32>::zeros(n_masks);

    if n_masks == 0 {
        return Ok((errors, dp_masks));
    }

    // Accumulate per-mask mean squared error
    let mut counts = vec![0usize; n_masks];

    for y in 0..h {
        for x in 0..w {
            let m = masks[[y, x]];
            if m > 0 {
                let idx = (m - 1) as usize;
                counts[idx] += 1;
                for c in 0..2 {
                    let diff = dp_masks[[c, y, x]] - dp_net[[c, y, x]] / 5.0;
                    errors[idx] += diff * diff;
                }
            }
        }
    }

    for i in 0..n_masks {
        if counts[i] > 0 {
            errors[i] /= counts[i] as f32;
        }
    }

    Ok((errors, dp_masks))
}

/// Remove masks whose flow error exceeds the given threshold.
///
/// Returns a new mask array with bad masks set to 0 and labels renumbered.
pub fn remove_bad_flow_masks(
    masks: &Array2<i32>,
    dp: &Array3<f32>,
    threshold: f32,
) -> Array2<i32> {
    let (errors, _) = match flow_error(masks, dp) {
        Ok(v) => v,
        Err(_) => return masks.clone(),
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

    let bad_set: std::collections::HashSet<i32> = bad.into_iter().collect();
    let (h, w) = (masks.nrows(), masks.ncols());
    let mut out = masks.clone();
    for y in 0..h {
        for x in 0..w {
            if bad_set.contains(&out[[y, x]]) {
                out[[y, x]] = 0;
            }
        }
    }

    renumber_masks(&mut out);
    out
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Euler integration with bilinear interpolation (port of steps_interp).
///
/// Performs `niter` steps of Euler integration through the flow field `dp`,
/// starting from the given pixel indices.
///
/// # Returns
/// Array of shape `(n_points, 2)` with final `(y, x)` positions.
fn steps_interp(
    dp: &Array3<f32>,
    inds: &[(usize, usize)],
    niter: usize,
) -> Array2<f32> {
    let n = inds.len();
    let h = dp.shape()[1];
    let w = dp.shape()[2];

    // Current positions as floats
    let mut pos_y: Vec<f32> = inds.iter().map(|&(y, _)| y as f32).collect();
    let mut pos_x: Vec<f32> = inds.iter().map(|&(_, x)| x as f32).collect();

    let h_f = h as f32;
    let w_f = w as f32;

    // Normalisation factors (matching Python: shape[::-1] - 1, for grid_sample)
    // In the Python code, pt is normalised to [-1, 1] and flow is scaled by 2/shape.
    // Here we work in pixel coordinates directly and just do bilinear interpolation.

    for _t in 0..niter {
        for i in 0..n {
            let y = pos_y[i];
            let x = pos_x[i];

            // Bilinear interpolation of dp at (y, x)
            let dy = bilinear_interp_2d(dp, 0, y, x, h, w);
            let dx = bilinear_interp_2d(dp, 1, y, x, h, w);

            pos_y[i] = (y + dy).clamp(0.0, h_f - 1.0);
            pos_x[i] = (x + dx).clamp(0.0, w_f - 1.0);
        }
    }

    let mut result = Array2::<f32>::zeros((n, 2));
    for i in 0..n {
        result[[i, 0]] = pos_y[i];
        result[[i, 1]] = pos_x[i];
    }
    result
}

/// Bilinear interpolation of a 2D slice of a 3D array at sub-pixel position.
///
/// `arr` has shape `(C, H, W)`. Interpolates `arr[channel, y, x]`.
#[inline]
fn bilinear_interp_2d(arr: &Array3<f32>, channel: usize, y: f32, x: f32, h: usize, w: usize) -> f32 {
    let y0 = y.floor() as i64;
    let x0 = x.floor() as i64;
    let y1 = y0 + 1;
    let x1 = x0 + 1;

    let fy = y - y0 as f32;
    let fx = x - x0 as f32;

    let y0c = y0.clamp(0, h as i64 - 1) as usize;
    let y1c = y1.clamp(0, h as i64 - 1) as usize;
    let x0c = x0.clamp(0, w as i64 - 1) as usize;
    let x1c = x1.clamp(0, w as i64 - 1) as usize;

    let v00 = arr[[channel, y0c, x0c]];
    let v01 = arr[[channel, y0c, x1c]];
    let v10 = arr[[channel, y1c, x0c]];
    let v11 = arr[[channel, y1c, x1c]];

    v00 * (1.0 - fy) * (1.0 - fx)
        + v01 * (1.0 - fy) * fx
        + v10 * fy * (1.0 - fx)
        + v11 * fy * fx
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
    let (h, w) = shape;
    let n = p_y.len();
    let rpad: usize = 20;

    // Build histogram of convergence points (with padding)
    let hist_h = h + 2 * rpad;
    let hist_w = w + 2 * rpad;
    let mut hist = Array2::<i32>::zeros((hist_h, hist_w));

    // Offset convergence points by rpad, clamp to histogram bounds
    let mut pt_y: Vec<usize> = Vec::with_capacity(n);
    let mut pt_x: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        let y = (p_y[i] + rpad).min(hist_h - 1);
        let x = (p_x[i] + rpad).min(hist_w - 1);
        pt_y.push(y);
        pt_x.push(x);
        hist[[y, x]] += 1;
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
                                if ny >= 0 && ny < patch_size as i64 && nx >= 0 && nx < patch_size as i64 {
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

/// Find center of mass for each mask (closest mask pixel to the mean position).
fn get_centers(
    masks: &Array2<i32>,
    slices: &[(usize, usize, usize, usize)],
) -> Vec<(usize, usize)> {
    let mut centers = Vec::with_capacity(slices.len());

    for (i, &(y0, y1, x0, x1)) in slices.iter().enumerate() {
        let label = (i + 1) as i32;

        let mut sum_y: f64 = 0.0;
        let mut sum_x: f64 = 0.0;
        let mut count: f64 = 0.0;
        let mut pixels: Vec<(usize, usize)> = Vec::new();

        for y in y0..y1 {
            for x in x0..x1 {
                if masks[[y, x]] == label {
                    sum_y += y as f64;
                    sum_x += x as f64;
                    count += 1.0;
                    pixels.push((y, x));
                }
            }
        }

        if count == 0.0 {
            centers.push((0, 0));
            continue;
        }

        let mean_y = (sum_y / count).round() as i64;
        let mean_x = (sum_x / count).round() as i64;

        // Check if the mean is inside the mask
        let on_mask = pixels
            .iter()
            .any(|&(py, px)| py as i64 == mean_y && px as i64 == mean_x);

        if on_mask {
            centers.push((mean_y as usize, mean_x as usize));
        } else {
            // Find closest mask pixel to the mean
            let mut min_dist = f64::MAX;
            let mut best = pixels[0];
            for &(py, px) in &pixels {
                let d = (py as f64 - mean_y as f64).powi(2) + (px as f64 - mean_x as f64).powi(2);
                if d < min_dist {
                    min_dist = d;
                    best = (py, px);
                }
            }
            centers.push(best);
        }
    }

    centers
}

/// Get maximum mask label.
fn mask_max(masks: &Array2<i32>) -> i32 {
    masks.iter().copied().max().unwrap_or(0)
}

/// Renumber mask labels to be contiguous starting from 1.
fn renumber_masks(masks: &mut Array2<i32>) {
    let mut labels: Vec<i32> = masks
        .iter()
        .copied()
        .filter(|&v| v > 0)
        .collect();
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

/// Remove masks smaller than `min_size` pixels and renumber.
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

    let small: std::collections::HashSet<i32> = (1..=n)
        .filter(|&l| counts[l as usize] < min_size)
        .collect();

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

    #[test]
    fn test_bilinear_interp_at_integer_coords() {
        // 2x3x3 flow field
        let dp = Array3::from_shape_vec(
            (2, 3, 3),
            vec![
                // channel 0 (dY)
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
                // channel 1 (dX)
                9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
            ],
        )
        .unwrap();

        // At integer coords, should return exact value
        let v = bilinear_interp_2d(&dp, 0, 1.0, 1.0, 3, 3);
        assert!((v - 5.0).abs() < 1e-6);

        let v = bilinear_interp_2d(&dp, 1, 0.0, 2.0, 3, 3);
        assert!((v - 7.0).abs() < 1e-6);
    }

    #[test]
    fn test_bilinear_interp_at_half_coords() {
        let dp = Array3::from_shape_vec(
            (2, 2, 2),
            vec![
                // channel 0
                0.0, 2.0, 4.0, 6.0, // channel 1
                1.0, 1.0, 1.0, 1.0,
            ],
        )
        .unwrap();

        // Center of 2x2: average of all 4 values = (0+2+4+6)/4 = 3.0
        let v = bilinear_interp_2d(&dp, 0, 0.5, 0.5, 2, 2);
        assert!((v - 3.0).abs() < 1e-6);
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
    fn test_renumber_masks() {
        let mut masks = Array2::from_shape_vec(
            (2, 3),
            vec![0, 5, 5, 0, 3, 0],
        )
        .unwrap();
        renumber_masks(&mut masks);
        // Should map 3→1, 5→2
        assert_eq!(masks[[0, 1]], 2);
        assert_eq!(masks[[0, 2]], 2);
        assert_eq!(masks[[1, 1]], 1);
    }

    #[test]
    fn test_remove_small_masks() {
        let masks = Array2::from_shape_vec(
            (4, 4),
            vec![
                0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 2, 0, 0, 0, 0, 0,
            ],
        )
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
    fn test_flow_error_shape_mismatch() {
        let masks = Array2::<i32>::zeros((5, 5));
        let dp = Array3::<f32>::zeros((2, 3, 3));
        assert!(flow_error(&masks, &dp).is_err());
    }
}
