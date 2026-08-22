//! Image transformations: normalization, tiling, conversion, resizing.
//!
//! Port of cellpose/transforms.py

use ndarray::{s, Array1, Array2, Array3, Array5, ArrayD, Axis, Ix2, IxDyn};
use rustfft::{num_complex::Complex32, FftPlanner};

use crate::error::{CellposeError, Result};

/// Generate a taper mask for blending overlapping tiles.
///
/// Creates a 2D sigmoid-based mask that tapers to zero at edges,
/// used to smoothly blend overlapping tile predictions.
pub fn taper_mask(ly: usize, lx: usize, sig: f64) -> Array2<f64> {
    let bsize = 224.max(ly.max(lx));
    let xm: Array1<f64> = Array1::from_iter((0..bsize).map(|i| {
        let v = i as f64;
        (v - (bsize as f64 - 1.0) / 2.0).abs()
    }));
    // 1D sigmoid mask
    let mask_1d: Array1<f64> =
        xm.mapv(|x| 1.0 / (1.0 + ((x - (bsize as f64 / 2.0 - 20.0)) / sig).exp()));
    // Outer product for 2D
    let mut mask = Array2::<f64>::zeros((bsize, bsize));
    for i in 0..bsize {
        for j in 0..bsize {
            mask[[i, j]] = mask_1d[i] * mask_1d[j];
        }
    }
    // Crop to (ly, lx)
    let y0 = bsize / 2 - ly / 2;
    let x0 = bsize / 2 - lx / 2;
    mask.slice(s![y0..y0 + ly, x0..x0 + lx]).to_owned()
}

/// Reverse test-time augmentations for averaging.
///
/// Flips tiles back and negates flow channels as needed.
/// Input shape: (ntiles_y, ntiles_x, chan, Ly, Lx)
pub fn unaugment_tiles(y: &mut Array5<f32>) {
    let (ny, nx, _chan, ly, lx) = y.dim();
    for j in 0..ny {
        for i in 0..nx {
            if j % 2 == 0 && i % 2 == 1 {
                // flip Y axis, negate flowsY
                for c in 0..y.dim().2 {
                    for yi in 0..ly / 2 {
                        for xi in 0..lx {
                            let tmp = y[[j, i, c, yi, xi]];
                            y[[j, i, c, yi, xi]] = y[[j, i, c, ly - 1 - yi, xi]];
                            y[[j, i, c, ly - 1 - yi, xi]] = tmp;
                        }
                    }
                }
                for yi in 0..ly {
                    for xi in 0..lx {
                        y[[j, i, 0, yi, xi]] *= -1.0;
                    }
                }
            } else if j % 2 == 1 && i % 2 == 0 {
                // flip X axis, negate flowsX
                for c in 0..y.dim().2 {
                    for yi in 0..ly {
                        for xi in 0..lx / 2 {
                            let tmp = y[[j, i, c, yi, xi]];
                            y[[j, i, c, yi, xi]] = y[[j, i, c, yi, lx - 1 - xi]];
                            y[[j, i, c, yi, lx - 1 - xi]] = tmp;
                        }
                    }
                }
                for yi in 0..ly {
                    for xi in 0..lx {
                        y[[j, i, 1, yi, xi]] *= -1.0;
                    }
                }
            } else if j % 2 == 1 && i % 2 == 1 {
                // flip both axes, negate both flows
                for c in 0..y.dim().2 {
                    for yi in 0..ly / 2 {
                        for xi in 0..lx {
                            let tmp = y[[j, i, c, yi, xi]];
                            y[[j, i, c, yi, xi]] = y[[j, i, c, ly - 1 - yi, xi]];
                            y[[j, i, c, ly - 1 - yi, xi]] = tmp;
                        }
                    }
                    for yi in 0..ly {
                        for xi in 0..lx / 2 {
                            let tmp = y[[j, i, c, yi, xi]];
                            y[[j, i, c, yi, xi]] = y[[j, i, c, yi, lx - 1 - xi]];
                            y[[j, i, c, yi, lx - 1 - xi]] = tmp;
                        }
                    }
                }
                for yi in 0..ly {
                    for xi in 0..lx {
                        y[[j, i, 0, yi, xi]] *= -1.0;
                        y[[j, i, 1, yi, xi]] *= -1.0;
                    }
                }
            }
        }
    }
}

/// Average tile predictions with taper blending.
///
/// # Arguments
/// * `y` - Network output per tile, shape [ntiles, nclasses, bsize_y, bsize_x]
/// * `ysub` - Y start/end pairs for each tile
/// * `xsub` - X start/end pairs for each tile
/// * `ly` - Full image height
/// * `lx` - Full image width
///
/// # Returns
/// Averaged output of shape [nclasses, ly, lx]
pub fn average_tiles(
    y: &ndarray::Array4<f32>,
    ysub: &[[usize; 2]],
    xsub: &[[usize; 2]],
    ly: usize,
    lx: usize,
) -> Array3<f32> {
    let nclasses = y.dim().1;
    let tile_ly = y.dim().2;
    let tile_lx = y.dim().3;
    let mask = taper_mask(tile_ly, tile_lx, 7.5);

    let mut navg = Array2::<f64>::zeros((ly, lx));
    let mut yf = Array3::<f32>::zeros((nclasses, ly, lx));

    for j in 0..ysub.len() {
        let y0 = ysub[j][0];
        let y1 = ysub[j][1];
        let x0 = xsub[j][0];
        let x1 = xsub[j][1];
        for c in 0..nclasses {
            for yi in 0..(y1 - y0) {
                for xi in 0..(x1 - x0) {
                    yf[[c, y0 + yi, x0 + xi]] += y[[j, c, yi, xi]] * mask[[yi, xi]] as f32;
                }
            }
        }
        for yi in 0..(y1 - y0) {
            for xi in 0..(x1 - x0) {
                navg[[y0 + yi, x0 + xi]] += mask[[yi, xi]];
            }
        }
    }

    // Divide by accumulation weight
    for c in 0..nclasses {
        for yi in 0..ly {
            for xi in 0..lx {
                if navg[[yi, xi]] > 0.0 {
                    yf[[c, yi, xi]] /= navg[[yi, xi]] as f32;
                } else {
                    yf[[c, yi, xi]] = f32::NAN;
                }
            }
        }
    }

    yf
}

/// Result of make_tiles: tiles array plus coordinate mappings.
pub struct Tiles {
    /// Tile images, shape [ntiles_y, ntiles_x, nchan, bsize_y, bsize_x]
    pub img: Array5<f32>,
    /// Y start/end for each tile (flattened row-major)
    pub ysub: Vec<[usize; 2]>,
    /// X start/end for each tile (flattened row-major)
    pub xsub: Vec<[usize; 2]>,
    /// Padded image height
    pub ly: usize,
    /// Padded image width
    pub lx: usize,
}

impl Tiles {
    /// Return the Python tuple-compatible `(IMG, ysub, xsub, Ly, Lx)` shape.
    pub fn into_tuple(self) -> (Array5<f32>, Vec<[usize; 2]>, Vec<[usize; 2]>, usize, usize) {
        (self.img, self.ysub, self.xsub, self.ly, self.lx)
    }

    /// Borrow the Python tuple-compatible `(IMG, ysub, xsub, Ly, Lx)` shape.
    pub fn as_tuple(&self) -> (&Array5<f32>, &[[usize; 2]], &[[usize; 2]], usize, usize) {
        (&self.img, &self.ysub, &self.xsub, self.ly, self.lx)
    }
}

/// Create overlapping tiles from an image for inference.
///
/// # Arguments
/// * `imgi` - Input image of shape [nchan, Ly, Lx]
/// * `bsize` - Tile size (default 224)
/// * `augment` - Whether to flip tiles for test-time augmentation
/// * `tile_overlap` - Fraction of overlap between tiles (default 0.1)
pub fn make_tiles(imgi: &Array3<f32>, bsize: usize, augment: bool, tile_overlap: f64) -> Tiles {
    let nchan = imgi.dim().0;
    let mut ly = imgi.dim().1;
    let mut lx = imgi.dim().2;

    if augment {
        // Pad if image smaller than bsize
        let img_padded = if ly < bsize || lx < bsize {
            let new_ly = ly.max(bsize);
            let new_lx = lx.max(bsize);
            let mut padded = Array3::<f32>::zeros((nchan, new_ly, new_lx));
            padded.slice_mut(s![.., ..ly, ..lx]).assign(imgi);
            ly = new_ly;
            lx = new_lx;
            padded
        } else {
            imgi.clone()
        };

        let ny = 2.max((2.0 * ly as f64 / bsize as f64).ceil() as usize);
        let nx = 2.max((2.0 * lx as f64 / bsize as f64).ceil() as usize);
        let ystart = linspace_int(0, ly - bsize, ny);
        let xstart = linspace_int(0, lx - bsize, nx);

        let mut ysub = Vec::new();
        let mut xsub = Vec::new();
        let mut tiles = Array5::<f32>::zeros((ny, nx, nchan, bsize, bsize));

        for j in 0..ny {
            for i in 0..nx {
                let y0 = ystart[j];
                let x0 = xstart[i];
                ysub.push([y0, y0 + bsize]);
                xsub.push([x0, x0 + bsize]);

                tiles
                    .slice_mut(s![j, i, .., .., ..])
                    .assign(&img_padded.slice(s![.., y0..y0 + bsize, x0..x0 + bsize]));

                // Flip tiles for augmentation
                if j % 2 == 0 && i % 2 == 1 {
                    flip_axis2_inplace(&mut tiles, j, i, 3); // flip Y
                } else if j % 2 == 1 && i % 2 == 0 {
                    flip_axis2_inplace(&mut tiles, j, i, 4); // flip X
                } else if j % 2 == 1 && i % 2 == 1 {
                    flip_axis2_inplace(&mut tiles, j, i, 3); // flip Y
                    flip_axis2_inplace(&mut tiles, j, i, 4); // flip X
                }
            }
        }

        Tiles {
            img: tiles,
            ysub,
            xsub,
            ly,
            lx,
        }
    } else {
        let tile_overlap = tile_overlap.clamp(0.05, 0.5);
        let bsize_y = bsize.min(ly);
        let bsize_x = bsize.min(lx);

        let ny = if ly <= bsize {
            1
        } else {
            ((1.0 + 2.0 * tile_overlap) * ly as f64 / bsize as f64).ceil() as usize
        };
        let nx = if lx <= bsize {
            1
        } else {
            ((1.0 + 2.0 * tile_overlap) * lx as f64 / bsize as f64).ceil() as usize
        };

        let ystart = linspace_int(0, ly - bsize_y, ny);
        let xstart = linspace_int(0, lx - bsize_x, nx);

        let mut ysub = Vec::new();
        let mut xsub = Vec::new();
        let mut tiles = Array5::<f32>::zeros((ny, nx, nchan, bsize_y, bsize_x));

        for j in 0..ny {
            for i in 0..nx {
                let y0 = ystart[j];
                let x0 = xstart[i];
                ysub.push([y0, y0 + bsize_y]);
                xsub.push([x0, x0 + bsize_x]);
                tiles.slice_mut(s![j, i, .., .., ..]).assign(&imgi.slice(s![
                    ..,
                    y0..y0 + bsize_y,
                    x0..x0 + bsize_x
                ]));
            }
        }

        Tiles {
            img: tiles,
            ysub,
            xsub,
            ly,
            lx,
        }
    }
}

/// Normalize image so that `lower` percentile maps to 0.0 and `upper` percentile maps to 1.0.
///
/// # Arguments
/// * `y` - Input array (any shape)
/// * `lower` - Lower percentile (0-100), default 1.0
/// * `upper` - Upper percentile (0-100), default 99.0
///
/// # Returns
/// Normalized f32 array with same shape
pub fn normalize99(y: &ArrayD<f32>, lower: f64, upper: f64) -> ArrayD<f32> {
    normalize99_downsample(y, lower, upper, false)
}

/// Normalize image with Python `normalize99(..., downsample=...)` semantics.
///
/// Rust keeps `normalize99` as the common default wrapper and exposes this
/// helper for callers that need Python's large-array percentile downsampling
/// branch.
pub fn normalize99_downsample(
    y: &ArrayD<f32>,
    lower: f64,
    upper: f64,
    downsample: bool,
) -> ArrayD<f32> {
    let mut x = y.mapv(|v| v as f64);
    let mut sorted: Vec<f64> = if downsample && x.len() > 224usize.pow(3) {
        let mut step: Vec<usize> = x.shape().iter().map(|&dim| (dim / 224).max(1)).collect();
        if x.ndim() == 3 {
            step[0] = (x.shape()[0] / 50).max(1);
        }
        let mut values = Vec::new();
        collect_strided_values(&x, &step, 0, &mut Vec::with_capacity(x.ndim()), &mut values);
        values
    } else {
        x.iter().copied().collect()
    };
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let n = sorted.len();
    if n == 0 {
        return y.clone();
    }

    let x01 = percentile_sorted(&sorted, lower);
    let x99 = percentile_sorted(&sorted, upper);

    if x99 - x01 > 1e-3 {
        x.mapv_inplace(|v| (v - x01) / (x99 - x01));
    } else {
        x.fill(0.0);
    }

    x.mapv(|v| v as f32)
}

fn collect_strided_values(
    x: &ndarray::ArrayD<f64>,
    step: &[usize],
    axis: usize,
    index: &mut Vec<usize>,
    values: &mut Vec<f64>,
) {
    if axis == x.ndim() {
        values.push(x[IxDyn(index)]);
        return;
    }
    for i in (0..x.shape()[axis]).step_by(step[axis].max(1)) {
        index.push(i);
        collect_strided_values(x, step, axis + 1, index, values);
        index.pop();
    }
}

/// Normalize each channel of an image.
///
/// Expects input with channels as the last axis (or specified by `axis`).
/// At minimum 3 dimensions: [H, W, C] or [Z, H, W, C].
///
/// # Arguments
/// * `img` - Input image, ndim >= 3
/// * `params` - Normalization parameters
pub fn normalize_img(img: &ArrayD<f32>, params: &NormalizeParams) -> Result<ArrayD<f32>> {
    if img.ndim() < 3 {
        return Err(CellposeError::Normalization(
            "Image needs to have at least 3 dimensions".into(),
        ));
    }

    let ndim0 = img.ndim();
    let axis = normalize_axis(params.axis, ndim0)?;
    let move_axis_back = axis != ndim0 - 1;
    let mut img_norm = if move_axis_back {
        move_axis_to(img, axis, ndim0 - 1)
    } else {
        img.clone()
    };
    let nchan = img_norm.shape()[img_norm.ndim() - 1];
    let mut cgood = vec![false; nchan];

    // Validate percentile
    let (pct_lo, pct_hi) = params.percentile.unwrap_or((1.0, 99.0));
    if !(0.0..pct_hi).contains(&pct_lo) || pct_hi > 100.0 {
        return Err(CellposeError::Normalization(
            "Invalid percentile range".into(),
        ));
    }

    if let Some(ref lowhigh) = params.lowhigh {
        // Direct lowhigh normalization
        let bounds = if lowhigh.len() == 2 {
            vec![lowhigh.clone(); nchan]
        } else if lowhigh.len() == nchan * 2 {
            lowhigh.chunks(2).map(|c| c.to_vec()).collect()
        } else {
            return Err(CellposeError::Normalization(
                "lowhigh must have 2 or nchan*2 values".into(),
            ));
        };
        for c in 0..nchan {
            let lower = bounds[c][0] as f64;
            let upper = bounds[c][1] as f64;
            apply_to_last_channel(&mut img_norm, c, |v| {
                ((v as f64 - lower) / (upper - lower)) as f32
            });
            cgood[c] = true;
        }
    } else {
        if params.sharpen_radius > 0.0 || params.smooth_radius > 0.0 {
            img_norm = smooth_sharpen_img_channels_last(
                &img_norm,
                params.smooth_radius,
                params.sharpen_radius,
            )?;
        }

        if params.tile_norm_blocksize > 0 {
            img_norm = normalize99_tile(
                &img_norm,
                params.tile_norm_blocksize as usize,
                pct_lo,
                pct_hi,
                0.1,
                params.norm3d,
                params.tile_norm_smooth3d,
                false,
            )?;
            cgood.fill(true);
        } else if params.normalize {
            // Standard percentile normalization
            let ndim = img_norm.ndim();
            if ndim == 3 || params.norm3d {
                // YXC or ZYXC with norm3D=True: normalize per channel over entire volume
                for c in 0..nchan {
                    let channel_data = extract_last_channel(&img_norm, c);
                    let ptp = channel_ptp(&channel_data);
                    if ptp > 0.0 {
                        let normed = normalize99_downsample(&channel_data, pct_lo, pct_hi, true);
                        set_last_channel(&mut img_norm, c, &normed);
                        cgood[c] = true;
                    }
                }
            } else {
                // ZYXC with norm3D=False: normalize per Z-slice per channel
                let nz = img_norm.shape()[0];
                for z in 0..nz {
                    for c in 0..nchan {
                        let slice_data = extract_zslice_channel(&img_norm, z, c);
                        let ptp = channel_ptp(&slice_data);
                        if ptp > 0.0 {
                            let normed = normalize99_downsample(&slice_data, pct_lo, pct_hi, true);
                            set_zslice_channel(&mut img_norm, z, c, &normed);
                            cgood[c] = true;
                        }
                    }
                }
            }
        }
    }

    if params.invert {
        if params.lowhigh.is_some() || params.tile_norm_blocksize > 0 || params.normalize {
            for (c, &did_normalize) in cgood.iter().enumerate() {
                if did_normalize {
                    apply_to_last_channel(&mut img_norm, c, |v| 1.0 - v);
                }
            }
        } else {
            return Err(CellposeError::Normalization(
                "Cannot invert image without normalization".into(),
            ));
        }
    }

    for (c, &did_normalize) in cgood.iter().enumerate() {
        if !did_normalize {
            set_last_channel_to_value(&mut img_norm, c, 0.0);
        }
    }

    if move_axis_back {
        img_norm = move_axis_to(&img_norm, img_norm.ndim() - 1, axis);
    }

    Ok(img_norm)
}

/// Parameters for image normalization.
#[derive(Clone, Debug)]
pub struct NormalizeParams {
    /// Whether to perform normalization at all
    pub normalize: bool,
    /// Normalize 3D stacks as a whole (true) or per-slice (false)
    pub norm3d: bool,
    /// Invert image intensities after normalization
    pub invert: bool,
    /// Explicit lower/upper bounds. Shape: [lo, hi] or [lo0, hi0, lo1, hi1, ...]
    pub lowhigh: Option<Vec<f32>>,
    /// Percentile pair (lower, upper). `None` matches Python's default dict and
    /// is interpreted as (1.0, 99.0) by `normalize_img`.
    pub percentile: Option<(f64, f64)>,
    /// Sharpening radius (0 = disabled)
    pub sharpen_radius: f32,
    /// Smoothing radius (0 = disabled)
    pub smooth_radius: f32,
    /// Tile-based normalization block size (0 = disabled)
    pub tile_norm_blocksize: u32,
    /// Smoothing factor for tile normalization in 3D
    pub tile_norm_smooth3d: u32,
    /// Channel axis to normalize over; Python default is -1.
    pub axis: isize,
}

impl Default for NormalizeParams {
    fn default() -> Self {
        Self {
            normalize: true,
            norm3d: true,
            invert: false,
            lowhigh: None,
            percentile: None,
            sharpen_radius: 0.0,
            smooth_radius: 0.0,
            tile_norm_blocksize: 0,
            tile_norm_smooth3d: 1,
            axis: -1,
        }
    }
}

/// Convert an image to standard format with channels last.
///
/// Output keeps the provided channel count, truncating only when more than
/// three channels are supplied.
///
/// - 2D input (H, W) -> (H, W, 1)
/// - 3D input (H, W, C) or (C, H, W) -> (H, W, C.min(3))
/// - 3D do_3d with z_axis -> (Z, H, W, C.min(3)) via convert_image_3d
/// - 4D input (N, H, W, C) -> (N, H, W, C.min(3))
pub fn convert_image(
    x: &ArrayD<f32>,
    channel_axis: Option<usize>,
    z_axis: Option<usize>,
    do_3d: bool,
) -> Result<ArrayD<f32>> {
    let ndim = x.ndim();

    if do_3d {
        return convert_image_3d(x, channel_axis, z_axis);
    }

    if z_axis.is_some() && !do_3d {
        return Err(CellposeError::Shape(
            "z_axis specified but do_3D is false".into(),
        ));
    }

    if ndim < 2 || ndim > 4 {
        return Err(CellposeError::Shape(format!(
            "Input image must have 2, 3, or 4 dimensions, input shape: {:?}, ndim={ndim}",
            x.shape()
        )));
    }

    // If channel_axis is specified, put it last and truncate only if needed.
    if let Some(ch_ax) = channel_axis {
        if ndim == 2 {
            return Err(CellposeError::Shape(
                "2D image but channel_axis specified".into(),
            ));
        }
        return reorder_channel_last(x, checked_axis(ch_ax, ndim, "channel_axis")?);
    }

    match ndim {
        2 => {
            // Grayscale -> singleton channel.
            let (h, w) = (x.shape()[0], x.shape()[1]);
            let mut out = ArrayD::<f32>::zeros(IxDyn(&[h, w, 1]));
            out.slice_mut(s![.., .., 0]).assign(&x.slice(s![.., ..]));
            Ok(out)
        }
        3 => {
            // Guess channel axis: first vs last by size
            let shape = x.shape();
            let move_first = shape[0] < shape[2];
            let x_reordered = if move_first {
                // (C, H, W) → (H, W, C)
                x.clone().permuted_axes(IxDyn(&[1, 2, 0]))
            } else {
                x.clone()
            };
            truncate_channels(&x_reordered)
        }
        4 => truncate_channels(x),
        _ => unreachable!("ndim was validated above"),
    }
}

/// Move `m_axis` to the first or last position, matching Python `move_axis`.
pub fn move_axis(img: &ArrayD<f32>, m_axis: isize, first: bool) -> Result<ArrayD<f32>> {
    let ndim = img.ndim();
    if ndim == 0 {
        return Err(CellposeError::Shape(
            "cannot move axis of a scalar array".into(),
        ));
    }
    let mut m_axis = if m_axis == -1 {
        ndim - 1
    } else if m_axis < 0 {
        normalize_axis(m_axis, ndim)?
    } else {
        (m_axis as usize).min(ndim - 1)
    };
    m_axis = m_axis.min(ndim - 1);

    let mut axes: Vec<usize> = (0..ndim).collect();
    if first {
        for i in (1..=m_axis).rev() {
            axes[i] = axes[i - 1];
        }
        axes[0] = m_axis;
    } else {
        for i in m_axis..ndim - 1 {
            axes[i] = axes[i + 1];
        }
        axes[ndim - 1] = m_axis;
    }
    Ok(img.clone().permuted_axes(IxDyn(&axes)))
}

/// Move the minimum dimension last as channels if it is less than 10 or forced.
pub fn move_min_dim(img: &ArrayD<f32>, force: bool) -> Result<ArrayD<f32>> {
    if img.ndim() <= 2 {
        return Ok(img.clone());
    }
    let min_dim = img.shape().iter().copied().min().unwrap_or(0);
    if min_dim < 10 || force {
        let channel_axis = if img.shape()[img.ndim() - 1] == min_dim {
            img.ndim() - 1
        } else {
            img.shape()
                .iter()
                .position(|&s| s == min_dim)
                .unwrap_or(img.ndim() - 1)
        };
        move_axis(img, channel_axis as isize, false)
    } else {
        Ok(img.clone())
    }
}

/// Update an axis index after squeezing dimensions, matching Python `update_axis`.
pub fn update_axis(m_axis: isize, to_squeeze: &[usize], ndim: usize) -> Option<usize> {
    let m_axis = if m_axis == -1 {
        ndim.checked_sub(1)?
    } else if m_axis < 0 {
        let axis = m_axis + ndim as isize;
        if axis < 0 {
            return None;
        }
        axis as usize
    } else {
        m_axis as usize
    };
    if m_axis >= ndim || to_squeeze.contains(&m_axis) {
        return None;
    }

    let mut new_axis = 0;
    for axis in 0..ndim {
        if to_squeeze.contains(&axis) {
            continue;
        }
        if axis == m_axis {
            return Some(new_axis);
        }
        new_axis += 1;
    }
    None
}

/// Convert a 3D image to (Z, H, W, 3) format.
fn convert_image_3d(
    x: &ArrayD<f32>,
    channel_axis: Option<usize>,
    z_axis: Option<usize>,
) -> Result<ArrayD<f32>> {
    let ndim = x.ndim();
    if ndim < 3 || ndim > 4 {
        return Err(CellposeError::Shape(format!(
            "Input image must have 3 or 4 dimensions, input shape: {:?}, ndim={ndim}",
            x.shape()
        )));
    }

    let z_axis = z_axis
        .ok_or_else(|| CellposeError::Shape("z_axis must be specified for 3D images".into()))?;
    let z_axis = checked_axis(z_axis, ndim, "z_axis")?;

    if ndim == 3 {
        // Grayscale 3D: add singleton channel dim.
        let shape = x.shape();
        let nz = shape[z_axis];
        // Reorder so z is first
        let mut axes: Vec<usize> = (0..3).collect();
        axes.remove(z_axis);
        axes.insert(0, z_axis);
        let x = x.clone().permuted_axes(IxDyn(&axes));
        let (h, w) = (x.shape()[1], x.shape()[2]);
        let mut out = ArrayD::<f32>::zeros(IxDyn(&[nz, h, w, 1]));
        for z in 0..nz {
            out.slice_mut(s![z, .., .., 0])
                .assign(&x.slice(s![z, .., ..]));
        }
        Ok(out)
    } else if ndim == 4 {
        let channel_axis = channel_axis.ok_or_else(|| {
            CellposeError::Shape(
                "For 4D images, both channel_axis and z_axis must be specified".into(),
            )
        })?;
        let channel_axis = checked_axis(channel_axis, ndim, "channel_axis")?;
        if channel_axis == z_axis {
            return Err(CellposeError::Shape(
                "channel_axis and z_axis must be different".into(),
            ));
        }

        // Determine spatial axes
        let spatial: Vec<usize> = (0..4)
            .filter(|&a| a != z_axis && a != channel_axis)
            .collect();

        // Reorder to (Z, H, W, C)
        let perm = [z_axis, spatial[0], spatial[1], channel_axis];
        let x = x.clone().permuted_axes(IxDyn(&perm));
        truncate_channels(&x)
    } else {
        unreachable!("ndim was validated above")
    }
}

/// Compute padding needed to make dimensions divisible by `div`.
///
/// Returns (ypad1, ypad2, xpad1, xpad2).
pub fn get_pad_yx(
    ly: usize,
    lx: usize,
    div: usize,
    extra: usize,
    min_size: Option<[usize; 2]>,
) -> (usize, usize, usize, usize) {
    let lpad_y = if min_size.is_none() || ly >= min_size.unwrap()[0] {
        (div as f64 * (ly as f64 / div as f64).ceil()) as usize - ly
    } else {
        (min_size.unwrap()[0] - ly).saturating_sub(extra * div)
    };
    let ypad1 = extra * div / 2 + lpad_y / 2;
    let ypad2 = extra * div / 2 + lpad_y - lpad_y / 2;

    let lpad_x = if min_size.is_none() || lx >= min_size.unwrap()[1] {
        (div as f64 * (lx as f64 / div as f64).ceil()) as usize - lx
    } else {
        (min_size.unwrap()[1] - lx).saturating_sub(extra * div)
    };
    let xpad1 = extra * div / 2 + lpad_x / 2;
    let xpad2 = extra * div / 2 + lpad_x - lpad_x / 2;

    (ypad1, ypad2, xpad1, xpad2)
}

/// Pad image so spatial dimensions are multiples of `div`.
///
/// Input: [nchan, Ly, Lx] or [nchan, Lz, Ly, Lx]
/// Returns padded image and index ranges for the original data.
pub fn pad_image_nd(
    img0: &ArrayD<f32>,
    div: usize,
    extra: usize,
    min_size: Option<[usize; 2]>,
    zpad: bool,
) -> PadImageNd {
    pad_image_nd_impl(img0, div, extra, min_size, zpad)
}

/// Result of `pad_image_nd_with_zpad`, mirroring Python's tuple return.
pub struct PadImageNd {
    pub image: ArrayD<f32>,
    pub ysub: Vec<usize>,
    pub xsub: Vec<usize>,
    pub zsub: Option<Vec<usize>>,
}

impl PadImageNd {
    /// Borrow Python's `zpad=False` return shape: `(I, ysub, xsub)`.
    pub fn as_python_tuple(&self) -> (&ArrayD<f32>, &[usize], &[usize]) {
        (&self.image, &self.ysub, &self.xsub)
    }

    /// Borrow Python's `zpad=True` return shape: `(I, ysub, xsub, zsub)`.
    pub fn as_python_tuple_zpad(&self) -> Option<(&ArrayD<f32>, &[usize], &[usize], &[usize])> {
        self.zsub.as_ref().map(|zsub| {
            (
                &self.image,
                self.ysub.as_slice(),
                self.xsub.as_slice(),
                zsub.as_slice(),
            )
        })
    }

    /// Consume Python's `zpad=False` return shape: `(I, ysub, xsub)`.
    pub fn into_python_tuple(self) -> (ArrayD<f32>, Vec<usize>, Vec<usize>) {
        (self.image, self.ysub, self.xsub)
    }

    /// Consume Python's `zpad=True` return shape: `(I, ysub, xsub, zsub)`.
    pub fn into_python_tuple_zpad(
        self,
    ) -> Option<(ArrayD<f32>, Vec<usize>, Vec<usize>, Vec<usize>)> {
        match self.zsub {
            Some(zsub) => Some((self.image, self.ysub, self.xsub, zsub)),
            None => None,
        }
    }

    /// Rust-native shape preserving the optional z range.
    pub fn into_tuple(self) -> (ArrayD<f32>, Vec<usize>, Vec<usize>, Option<Vec<usize>>) {
        (self.image, self.ysub, self.xsub, self.zsub)
    }
}

fn pad_image_nd_impl(
    img0: &ArrayD<f32>,
    div: usize,
    extra: usize,
    min_size: Option<[usize; 2]>,
    zpad: bool,
) -> PadImageNd {
    let shape = img0.shape();
    let ly = shape[shape.len() - 2];
    let lx = shape[shape.len() - 1];
    let (ypad1, ypad2, xpad1, xpad2) = get_pad_yx(ly, lx, div, extra, min_size);

    let mut pad_widths: Vec<[usize; 2]> = shape.iter().map(|_| [0, 0]).collect();
    let ndim = shape.len();
    pad_widths[ndim - 2] = [ypad1, ypad2];
    pad_widths[ndim - 1] = [xpad1, xpad2];

    let zsub = if ndim > 3 {
        let lz = shape[ndim - 3];
        let (zpad1, zpad2) = if zpad {
            let lpad = (div as f64 * (lz as f64 / div as f64).ceil()) as usize - lz;
            (
                extra * div / 2 + lpad / 2,
                extra * div / 2 + lpad - lpad / 2,
            )
        } else {
            (0, 0)
        };
        pad_widths[ndim - 3] = [zpad1, zpad2];
        if zpad {
            Some((zpad1..zpad1 + lz).collect())
        } else {
            None
        }
    } else {
        None
    };

    PadImageNd {
        image: pad_array(img0, &pad_widths, 0.0),
        ysub: (ypad1..ypad1 + ly).collect(),
        xsub: (xpad1..xpad1 + lx).collect(),
        zsub,
    }
}

/// Bilinear image resize for 2D f32 images.
///
/// Matches OpenCV `INTER_LINEAR` center mapping used by Cellpose.
pub fn resize_image_2d(img: &Array2<f32>, new_h: usize, new_w: usize) -> Array2<f32> {
    let (h, w) = img.dim();
    if h == new_h && w == new_w {
        return img.clone();
    }
    let mut out = Array2::<f32>::zeros((new_h, new_w));
    let scale_y = h as f64 / new_h as f64;
    let scale_x = w as f64 / new_w as f64;

    for yi in 0..new_h {
        for xi in 0..new_w {
            let sy = (yi as f64 + 0.5) * scale_y - 0.5;
            let sx = (xi as f64 + 0.5) * scale_x - 0.5;
            let y0f = sy.floor();
            let x0f = sx.floor();
            let fy = sy - y0f;
            let fx = sx - x0f;
            let y0 = clamp_index(y0f as isize, h);
            let x0 = clamp_index(x0f as isize, w);
            let y1 = clamp_index(y0f as isize + 1, h);
            let x1 = clamp_index(x0f as isize + 1, w);
            let v = (1.0 - fy) * (1.0 - fx) * img[[y0, x0]] as f64
                + (1.0 - fy) * fx * img[[y0, x1]] as f64
                + fy * (1.0 - fx) * img[[y1, x0]] as f64
                + fy * fx * img[[y1, x1]] as f64;
            out[[yi, xi]] = v as f32;
        }
    }
    out
}

/// Resize a 2D or channel-last 3D image, matching Python `resize_safe` for f32 data.
pub fn resize_safe(img: &ArrayD<f32>, ly: usize, lx: usize) -> Result<ArrayD<f32>> {
    match img.ndim() {
        2 => {
            let plane = img
                .view()
                .into_dimensionality::<Ix2>()
                .map_err(|e| CellposeError::Shape(e.to_string()))?;
            Ok(resize_image_2d(&plane.to_owned(), ly, lx).into_dyn())
        }
        3 => {
            let nchan = img.shape()[2];
            let mut out = ArrayD::<f32>::zeros(IxDyn(&[ly, lx, nchan]));
            for c in 0..nchan {
                let plane = img.index_axis(Axis(2), c).to_owned();
                let resized = resize_image_2d(
                    &plane
                        .into_dimensionality::<Ix2>()
                        .map_err(|e| CellposeError::Shape(e.to_string()))?,
                    ly,
                    lx,
                );
                out.slice_mut(s![.., .., c]).assign(&resized);
            }
            Ok(out)
        }
        _ => Err(CellposeError::Shape(format!(
            "resize_safe expects 2D or channel-last 3D input, got {}D",
            img.ndim()
        ))),
    }
}

/// Resize image for flow computation/unresizing, matching Python `resize_image`.
pub fn resize_image(
    img0: &ArrayD<f32>,
    ly: Option<usize>,
    lx: Option<usize>,
    rsz: Option<[f64; 2]>,
    no_channels: bool,
) -> Result<ArrayD<f32>> {
    let (ly, lx) = match (ly, lx, rsz) {
        (Some(ly), Some(lx), _) => (ly, lx),
        (Some(_), None, _) => {
            return Err(CellposeError::Shape(
                "must give Lx when Ly is specified without rsz".into(),
            ));
        }
        (None, _, Some(rsz)) => {
            let shape = img0.shape();
            if no_channels {
                (
                    (shape[shape.len() - 2] as f64 * rsz[0]) as usize,
                    (shape[shape.len() - 1] as f64 * rsz[1]) as usize,
                )
            } else {
                (
                    (shape[shape.len() - 3] as f64 * rsz[0]) as usize,
                    (shape[shape.len() - 2] as f64 * rsz[1]) as usize,
                )
            }
        }
        (None, _, None) => {
            return Err(CellposeError::Shape(
                "must give size to resize to or factor to use for resizing".into(),
            ));
        }
    };

    if ly == 0 || lx == 0 {
        return Err(CellposeError::Shape(
            "anisotropy too high / low -- not enough pixels to resize to ratio".into(),
        ));
    }

    let ndim = img0.ndim();
    if (ndim == 3 && no_channels) || (ndim == 4 && !no_channels) {
        let n = img0.shape()[0];
        let mut resized: Option<ArrayD<f32>> = None;
        for i in 0..n {
            let img = img0.index_axis(Axis(0), i).to_owned().into_dyn();
            let imgi = resize_safe(&img, ly, lx)?;
            if resized.is_none() {
                let mut shape = if no_channels {
                    vec![n, ly, lx]
                } else {
                    vec![n, ly, lx, img0.shape()[ndim - 1]]
                };
                if imgi.ndim() == 2 && !no_channels {
                    shape = vec![n, ly, lx, 1];
                }
                resized = Some(ArrayD::<f32>::zeros(IxDyn(&shape)));
            }
            let out = resized.as_mut().unwrap();
            if imgi.ndim() == out.ndim() - 1 {
                out.index_axis_mut(Axis(0), i).assign(&imgi);
            } else {
                out.slice_mut(s![i, .., .., 0]).assign(
                    &imgi
                        .into_dimensionality::<Ix2>()
                        .map_err(|e| CellposeError::Shape(e.to_string()))?,
                );
            }
        }
        Ok(resized.unwrap_or_else(|| ArrayD::<f32>::zeros(IxDyn(&[0, ly, lx]))))
    } else {
        resize_safe(img0, ly, lx)
    }
}

/// Resize a 3D volume, optionally with a trailing channel axis.
pub fn resize_image_3d(
    img: &ArrayD<f32>,
    shape: [usize; 3],
    no_channels: bool,
) -> Result<ArrayD<f32>> {
    let [lz_out, ly_out, lx_out] = shape;
    let ndim = img.ndim();
    if (no_channels && ndim != 3) || (!no_channels && ndim != 4) {
        return Err(CellposeError::Shape(format!(
            "resize_image_3d expected {}D input, got {}D",
            if no_channels { 3 } else { 4 },
            ndim
        )));
    }

    let in_shape = img.shape();
    let (lz, ly, lx) = (in_shape[0], in_shape[1], in_shape[2]);
    let mut resized = if ly_out != ly || lx_out != lx {
        resize_image(img, Some(ly_out), Some(lx_out), None, no_channels)?
    } else {
        img.clone()
    };

    if lz_out != lz {
        let perm = if no_channels {
            vec![1, 0, 2]
        } else {
            vec![1, 0, 2, 3]
        };
        let transposed = resized.clone().permuted_axes(IxDyn(&perm));
        let z_resized = resize_image(&transposed, Some(lz_out), Some(lx_out), None, no_channels)?;
        resized = z_resized.permuted_axes(IxDyn(&perm));
    }

    Ok(resized)
}

// ─── Training augmentation ──────────────────────────────────────────────────

/// Parameters for Python `random_rotate_and_resize`.
#[derive(Clone, Debug)]
pub struct RandomRotateAndResizeParams {
    pub scale_range: Option<f64>,
    pub xy: (usize, usize),
    pub do_3d: bool,
    pub zcrop: usize,
    pub do_flip: bool,
    pub rotate: bool,
    pub rescale: Option<Vec<f32>>,
    pub unet: bool,
    pub random_per_image: bool,
}

impl Default for RandomRotateAndResizeParams {
    fn default() -> Self {
        Self {
            scale_range: Some(1.0),
            xy: (224, 224),
            do_3d: false,
            zcrop: 48,
            do_flip: true,
            rotate: true,
            rescale: None,
            unet: false,
            random_per_image: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct AugmentState {
    flip: bool,
    flip_z: bool,
    theta: f64,
    scale: f32,
    cc1_x: f64,
    cc1_y: f64,
    lz: usize,
    iz: usize,
}

/// Random rotate, scale, flip, and crop for training augmentation.
///
/// This mirrors Python cellpose's `random_rotate_and_resize(X, Y, ...)` list API:
/// `x` contains images shaped `[nchan, Ly, Lx]` or `[nchan, Lz, Ly, Lx]`,
/// optional `y` contains labels shaped `[nt, Ly, Lx]` or `[nt, Lz, Ly, Lx]`,
/// and the return is `(imgi, lbl, scale)` with batch axis first.
pub fn random_rotate_and_resize(
    x: &[ArrayD<f32>],
    y: Option<&[ArrayD<f32>]>,
    params: &RandomRotateAndResizeParams,
    rng: &mut impl rand::Rng,
) -> Result<(ArrayD<f32>, Option<ArrayD<f32>>, Vec<f32>)> {
    if x.is_empty() {
        return Err(CellposeError::Shape(
            "X must contain at least one image".into(),
        ));
    }
    if let Some(labels) = y {
        if labels.len() != x.len() {
            return Err(CellposeError::Shape(format!(
                "Y length {} does not match X length {}",
                labels.len(),
                x.len()
            )));
        }
    }
    if let Some(rescale) = &params.rescale {
        if rescale.len() != x.len() {
            return Err(CellposeError::Shape(format!(
                "rescale length {} does not match X length {}",
                rescale.len(),
                x.len()
            )));
        }
    }
    for (i, img) in x.iter().enumerate() {
        if img.ndim() > 3 && !params.do_3d {
            return Err(CellposeError::Shape(format!(
                "X[{i}] has {} dimensions; do_3D must be true for [nchan, z, y, x] images",
                img.ndim()
            )));
        }
    }
    if let Some(labels) = y {
        for (i, label) in labels.iter().enumerate() {
            if label.ndim() > 3 && !params.do_3d {
                return Err(CellposeError::Shape(format!(
                    "Y[{i}] has {} dimensions; do_3D must be true for [nlabels, z, y, x] labels",
                    label.ndim()
                )));
            }
        }
    }

    let nimg = x.len();
    let nchan = if x[0].ndim() > 2 { x[0].shape()[0] } else { 1 };
    let shape_3d = params.do_3d && x[0].ndim() > 3;
    let mut out_shape = if shape_3d {
        vec![nimg, nchan, params.zcrop, params.xy.0, params.xy.1]
    } else {
        vec![nimg, nchan, params.xy.0, params.xy.1]
    };
    let mut imgi = ArrayD::<f32>::zeros(IxDyn(&out_shape));

    let nt = y.map(|labels| {
        if labels[0].ndim() > 2 {
            labels[0].shape()[0]
        } else {
            1
        }
    });
    let mut lbl = nt.map(|nt| {
        out_shape[1] = nt;
        ArrayD::<f32>::zeros(IxDyn(&out_shape))
    });
    let mut scale = vec![1.0f32; nimg];
    let mut state = None;

    for n in 0..nimg {
        if params.random_per_image || n == 0 {
            state = Some(make_augment_state(&x[n], n, params, rng)?);
        }
        let st = state.expect("augmentation state initialized");
        if params.random_per_image || n == 0 {
            scale[n] = st.scale;
        }
        augment_one(
            &x[n],
            y.map(|labels| &labels[n]),
            &mut imgi,
            lbl.as_mut(),
            n,
            nt,
            params,
            st,
        )?;
    }

    Ok((imgi, lbl, scale))
}

fn make_augment_state(
    img: &ArrayD<f32>,
    n: usize,
    params: &RandomRotateAndResizeParams,
    rng: &mut impl rand::Rng,
) -> Result<AugmentState> {
    if img.ndim() < 2 {
        return Err(CellposeError::Shape(format!(
            "X[{n}] has {} dimensions, expected at least 2",
            img.ndim()
        )));
    }
    let ly = img.shape()[img.ndim() - 2];
    let lx = img.shape()[img.ndim() - 1];
    let flip = rng.random::<f64>() > 0.5;
    let theta = if params.rotate {
        rng.random::<f64>() * std::f64::consts::PI * 2.0
    } else {
        0.0
    };
    let rescale = params.rescale.as_ref().map(|r| r[n] as f64).unwrap_or(1.0);
    let scale = augmentation_scale_option(rng.random::<f64>(), params.scale_range, rescale) as f32;
    let dxy_x =
        (rng.random::<f64>() - 0.5) * (lx as f64 * scale as f64 - params.xy.1 as f64).max(0.0);
    let dxy_y =
        (rng.random::<f64>() - 0.5) * (ly as f64 * scale as f64 - params.xy.0 as f64).max(0.0);
    let cc_x = lx as f64 / 2.0;
    let cc_y = ly as f64 / 2.0;
    let cc1_x = cc_x - (lx as f64 - params.xy.1 as f64) / 2.0 + dxy_x;
    let cc1_y = cc_y - (ly as f64 - params.xy.0 as f64) / 2.0 + dxy_y;

    let mut flip_z = false;
    let mut lz = 0;
    let mut iz = 0;
    if params.do_3d {
        if img.ndim() <= 3 {
            return Err(CellposeError::Shape(
                "do_3D requires images shaped [nchan, Lz, Ly, Lx]".into(),
            ));
        }
        let lz_total = img.shape()[img.ndim() - 3];
        flip_z = rng.random::<f64>() > 0.5;
        lz = (params.zcrop as f32 / scale).round().max(1.0) as usize;
        if lz >= lz_total {
            return Err(CellposeError::Shape(format!(
                "zcrop/scale gives lz={lz}, but image z dimension is {lz_total}"
            )));
        }
        iz = rng.random_range(0..(lz_total - lz));
    }

    Ok(AugmentState {
        flip,
        flip_z,
        theta,
        scale,
        cc1_x,
        cc1_y,
        lz,
        iz,
    })
}

fn augment_one(
    img: &ArrayD<f32>,
    labels: Option<&ArrayD<f32>>,
    imgi: &mut ArrayD<f32>,
    mut lbl: Option<&mut ArrayD<f32>>,
    n: usize,
    nt: Option<usize>,
    params: &RandomRotateAndResizeParams,
    st: AugmentState,
) -> Result<()> {
    let nchan = if img.ndim() > 2 { img.shape()[0] } else { 1 };
    let shape_3d = params.do_3d && img.ndim() > 3;
    let z_out = if shape_3d { params.zcrop } else { 1 };
    let z_sample = if shape_3d { st.lz } else { 1 };

    for k in 0..nchan {
        if shape_3d {
            let mut img0 = Array3::<f32>::zeros((st.lz, params.xy.0, params.xy.1));
            for z in 0..st.lz {
                let src_z = if params.do_flip && st.flip_z {
                    st.iz + st.lz - 1 - z
                } else {
                    st.iz + z
                };
                warp_plane(
                    img,
                    k,
                    Some(src_z),
                    &mut img0.slice_mut(s![z, .., ..]),
                    params,
                    st,
                    false,
                    false,
                );
            }
            resize_zy(&img0, imgi, n, k, params.xy.1, z_out, params, false);
        } else {
            let mut out = imgi
                .slice_mut(s![n, k, .., ..])
                .into_dimensionality::<Ix2>()
                .expect("2D augmentation output slice");
            warp_plane(img, k, None, &mut out, params, st, false, false);
        }
    }

    if let (Some(labels), Some(lbl_out), Some(nt)) = (labels, lbl.as_mut(), nt) {
        for k in 0..nt {
            let nearest = k < nt.saturating_sub(2);
            if shape_3d {
                let mut lbl0 = Array3::<f32>::zeros((z_sample, params.xy.0, params.xy.1));
                for z in 0..z_sample {
                    let src_z = if params.do_flip && st.flip_z {
                        st.iz + z_sample - 1 - z
                    } else {
                        st.iz + z
                    };
                    warp_plane(
                        labels,
                        k,
                        Some(src_z),
                        &mut lbl0.slice_mut(s![z, .., ..]),
                        params,
                        st,
                        nearest,
                        k == nt - 1 && nt > 1 && !params.unet && params.do_flip && st.flip,
                    );
                }
                resize_zy(&lbl0, lbl_out, n, k, params.xy.1, z_out, params, nearest);
            } else {
                let mut out = lbl_out
                    .slice_mut(s![n, k, .., ..])
                    .into_dimensionality::<Ix2>()
                    .expect("2D label output slice");
                warp_plane(
                    labels,
                    k,
                    None,
                    &mut out,
                    params,
                    st,
                    nearest,
                    k == nt - 1 && nt > 1 && !params.unet && params.do_flip && st.flip,
                );
            }
        }
        if nt > 1 && !params.unet {
            if shape_3d && params.do_flip && st.flip_z {
                let flow_z = nt - 3;
                for z in 0..params.zcrop {
                    for yy in 0..params.xy.0 {
                        for xx in 0..params.xy.1 {
                            lbl_out[[n, flow_z, z, yy, xx]] = -lbl_out[[n, flow_z, z, yy, xx]];
                        }
                    }
                }
            }
            rotate_label_flows(lbl_out, n, nt, shape_3d, params, st);
        }
    }

    Ok(())
}

fn warp_plane(
    src: &ArrayD<f32>,
    channel: usize,
    z: Option<usize>,
    out: &mut ndarray::ArrayViewMut2<'_, f32>,
    params: &RandomRotateAndResizeParams,
    st: AugmentState,
    nearest: bool,
    negate: bool,
) {
    let ly = src.shape()[src.ndim() - 2];
    let lx = src.shape()[src.ndim() - 1];
    let cc_x = lx as f64 / 2.0;
    let cc_y = ly as f64 / 2.0;
    let cos_t = st.theta.cos();
    let sin_t = st.theta.sin();
    let scale = st.scale as f64;

    for oy in 0..params.xy.0 {
        for ox in 0..params.xy.1 {
            let dx = (ox as f64 - st.cc1_x) / scale;
            let dy = (oy as f64 - st.cc1_y) / scale;
            let mut sx = cc_x + cos_t * dx + sin_t * dy;
            let sy = cc_y - sin_t * dx + cos_t * dy;
            if params.do_flip && st.flip {
                sx = lx as f64 - 1.0 - sx;
            }
            let mut value = if nearest {
                sample_nearest(src, channel, z, sy, sx)
            } else {
                sample_bilinear(src, channel, z, sy, sx)
            };
            if negate {
                value = -value;
            }
            out[[oy, ox]] = value;
        }
    }
}

fn sample_nearest(src: &ArrayD<f32>, channel: usize, z: Option<usize>, y: f64, x: f64) -> f32 {
    let ly = src.shape()[src.ndim() - 2];
    let lx = src.shape()[src.ndim() - 1];
    let yy = y.round() as isize;
    let xx = x.round() as isize;
    if yy < 0 || yy >= ly as isize || xx < 0 || xx >= lx as isize {
        return 0.0;
    }
    let yy = yy as usize;
    let xx = xx as usize;
    match (src.ndim(), z) {
        (2, _) => src[[yy, xx]],
        (3, None) => src[[channel, yy, xx]],
        (_, Some(zz)) => src[[channel, zz, yy, xx]],
        _ => 0.0,
    }
}

fn sample_bilinear(src: &ArrayD<f32>, channel: usize, z: Option<usize>, y: f64, x: f64) -> f32 {
    let ly = src.shape()[src.ndim() - 2];
    let lx = src.shape()[src.ndim() - 1];
    if x <= -1.0 || x >= lx as f64 || y <= -1.0 || y >= ly as f64 {
        return 0.0;
    }
    let x0 = x.floor() as isize;
    let y0 = y.floor() as isize;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    let get = |yy: isize, xx: isize| {
        if yy < 0 || yy >= ly as isize || xx < 0 || xx >= lx as isize {
            return 0.0;
        }
        let yy = yy as usize;
        let xx = xx as usize;
        match (src.ndim(), z) {
            (2, _) => src[[yy, xx]],
            (3, None) => src[[channel, yy, xx]],
            (_, Some(zz)) => src[[channel, zz, yy, xx]],
            _ => 0.0,
        }
    };
    (1.0 - fy) * (1.0 - fx) * get(y0, x0)
        + (1.0 - fy) * fx * get(y0, x1)
        + fy * (1.0 - fx) * get(y1, x0)
        + fy * fx * get(y1, x1)
}

fn resize_zy(
    src: &Array3<f32>,
    dst: &mut ArrayD<f32>,
    n: usize,
    c: usize,
    width: usize,
    z_out: usize,
    params: &RandomRotateAndResizeParams,
    nearest: bool,
) {
    if src.dim().0 == z_out {
        for z in 0..z_out {
            dst.slice_mut(s![n, c, z, .., ..])
                .assign(&src.slice(s![z, .., ..]));
        }
        return;
    }
    let z_in = src.dim().0;
    for yy in 0..params.xy.0 {
        let plane = Array2::from_shape_fn((z_in, width), |(z, xx)| src[[z, yy, xx]]);
        let resized = if nearest {
            resize_nearest_2d(&plane, z_out, width)
        } else {
            resize_image_2d(&plane, z_out, width)
        };
        for z in 0..z_out {
            for xx in 0..width {
                dst[[n, c, z, yy, xx]] = resized[[z, xx]];
            }
        }
    }
}

fn resize_nearest_2d(img: &Array2<f32>, new_h: usize, new_w: usize) -> Array2<f32> {
    let (h, w) = img.dim();
    if h == new_h && w == new_w {
        return img.clone();
    }
    let scale_y = h as f64 / new_h as f64;
    let scale_x = w as f64 / new_w as f64;
    Array2::from_shape_fn((new_h, new_w), |(yi, xi)| {
        let sy = ((yi as f64 + 0.5) * scale_y - 0.5)
            .round()
            .clamp(0.0, (h - 1) as f64) as usize;
        let sx = ((xi as f64 + 0.5) * scale_x - 0.5)
            .round()
            .clamp(0.0, (w - 1) as f64) as usize;
        img[[sy, sx]]
    })
}

fn rotate_label_flows(
    lbl: &mut ArrayD<f32>,
    n: usize,
    nt: usize,
    shape_3d: bool,
    params: &RandomRotateAndResizeParams,
    st: AugmentState,
) {
    let flow_y = nt - 2;
    let flow_x = nt - 1;
    let cos_neg = (-st.theta).cos() as f32;
    let sin_neg = (-st.theta).sin() as f32;
    if shape_3d {
        for z in 0..params.zcrop {
            for yy in 0..params.xy.0 {
                for xx in 0..params.xy.1 {
                    let v1 = lbl[[n, flow_x, z, yy, xx]];
                    let v2 = lbl[[n, flow_y, z, yy, xx]];
                    lbl[[n, flow_y, z, yy, xx]] = -v1 * sin_neg + v2 * cos_neg;
                    lbl[[n, flow_x, z, yy, xx]] = v1 * cos_neg + v2 * sin_neg;
                }
            }
        }
    } else {
        for yy in 0..params.xy.0 {
            for xx in 0..params.xy.1 {
                let v1 = lbl[[n, flow_x, yy, xx]];
                let v2 = lbl[[n, flow_y, yy, xx]];
                lbl[[n, flow_y, yy, xx]] = -v1 * sin_neg + v2 * cos_neg;
                lbl[[n, flow_x, yy, xx]] = v1 * cos_neg + v2 * sin_neg;
            }
        }
    }
}

// ─── Helpers ────────────────────────────────────────────────────────────────

fn linspace_int(start: usize, end: usize, n: usize) -> Vec<usize> {
    if n <= 1 {
        return vec![start];
    }
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            (start as f64 + t * (end as f64 - start as f64)) as usize
        })
        .collect()
}

fn augmentation_scale_option(random_unit: f64, scale_range: Option<f64>, rescale: f64) -> f64 {
    let scale = if let Some(scale_range) = scale_range {
        let scale_range = scale_range.clamp(0.0, 2.0);
        (1.0 - scale_range / 2.0) + scale_range * random_unit
    } else {
        2.0f64.powf(4.0 * random_unit - 2.0)
    };
    if rescale != 0.0 {
        scale / rescale
    } else {
        scale
    }
}

fn flip_axis2_inplace(arr: &mut Array5<f32>, j: usize, i: usize, axis: usize) {
    let dim = arr.dim();
    let len = match axis {
        3 => dim.3,
        4 => dim.4,
        _ => return,
    };
    let nchan = dim.2;
    for c in 0..nchan {
        for a in 0..len / 2 {
            let b = len - 1 - a;
            match axis {
                3 => {
                    for x in 0..dim.4 {
                        let tmp = arr[[j, i, c, a, x]];
                        arr[[j, i, c, a, x]] = arr[[j, i, c, b, x]];
                        arr[[j, i, c, b, x]] = tmp;
                    }
                }
                4 => {
                    for y in 0..dim.3 {
                        let tmp = arr[[j, i, c, y, a]];
                        arr[[j, i, c, y, a]] = arr[[j, i, c, y, b]];
                        arr[[j, i, c, y, b]] = tmp;
                    }
                }
                _ => {}
            }
        }
    }
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (pct / 100.0 * (sorted.len() - 1) as f64).clamp(0.0, (sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn pad_array(arr: &ArrayD<f32>, pad_widths: &[[usize; 2]], value: f32) -> ArrayD<f32> {
    let old_shape = arr.shape();
    let new_shape: Vec<usize> = old_shape
        .iter()
        .zip(pad_widths)
        .map(|(s, p)| s + p[0] + p[1])
        .collect();
    let mut out = ArrayD::<f32>::from_elem(IxDyn(&new_shape), value);

    // Build slice info for the inner region
    let ranges: Vec<std::ops::Range<usize>> = pad_widths
        .iter()
        .zip(old_shape)
        .map(|(p, &s)| p[0]..p[0] + s)
        .collect();

    // Copy data using dynamic slicing
    let mut out_view = out.view_mut();
    for (ax, range) in ranges.iter().enumerate() {
        out_view.slice_axis_inplace(Axis(ax), ndarray::Slice::from(range.start..range.end));
    }
    out_view.assign(arr);

    out
}

fn normalize_axis(axis: isize, ndim: usize) -> Result<usize> {
    let axis = if axis < 0 { axis + ndim as isize } else { axis };
    if axis < 0 || axis as usize >= ndim {
        return Err(CellposeError::Shape(format!(
            "axis {} is out of bounds for input array with {} dimensions",
            axis, ndim
        )));
    }
    Ok(axis as usize)
}

fn checked_axis(axis: usize, ndim: usize, name: &str) -> Result<usize> {
    if axis >= ndim {
        return Err(CellposeError::Shape(format!(
            "{} {} is out of bounds for input array with {} dimensions",
            name, axis, ndim
        )));
    }
    Ok(axis)
}

fn move_axis_to(x: &ArrayD<f32>, from: usize, to: usize) -> ArrayD<f32> {
    let ndim = x.ndim();
    if from == to {
        return x.clone();
    }
    let mut axes: Vec<usize> = (0..ndim).collect();
    let axis = axes.remove(from);
    axes.insert(to, axis);
    x.clone().permuted_axes(IxDyn(&axes))
}

fn reorder_channel_last(x: &ArrayD<f32>, ch_ax: usize) -> Result<ArrayD<f32>> {
    let ndim = x.ndim();
    let mut perm: Vec<usize> = (0..ndim).collect();
    perm.remove(ch_ax);
    perm.push(ch_ax);
    let reordered = x.clone().permuted_axes(IxDyn(&perm));
    truncate_channels(&reordered)
}

fn truncate_channels(x: &ArrayD<f32>) -> Result<ArrayD<f32>> {
    let ndim = x.ndim();
    let nchan = x.shape()[ndim - 1];
    if nchan <= 3 {
        return Ok(x.clone());
    }

    let mut new_shape: Vec<usize> = x.shape().to_vec();
    new_shape[ndim - 1] = 3;
    let mut out = ArrayD::<f32>::zeros(IxDyn(&new_shape));

    for c in 0..3 {
        let src = x.index_axis(Axis(ndim - 1), c);
        let mut dst = out.index_axis_mut(Axis(ndim - 1), c);
        dst.assign(&src);
    }

    Ok(out)
}

fn channel_ptp(arr: &ArrayD<f32>) -> f32 {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &v in arr.iter() {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
    }
    max - min
}

fn extract_last_channel(arr: &ArrayD<f32>, c: usize) -> ArrayD<f32> {
    arr.index_axis(Axis(arr.ndim() - 1), c)
        .to_owned()
        .into_dyn()
}

fn set_last_channel(arr: &mut ArrayD<f32>, c: usize, data: &ArrayD<f32>) {
    let ndim = arr.ndim();
    let mut slice = arr.index_axis_mut(Axis(ndim - 1), c);
    slice.assign(data);
}

fn extract_zslice_channel(arr: &ArrayD<f32>, z: usize, c: usize) -> ArrayD<f32> {
    let ndim = arr.ndim();
    arr.index_axis(Axis(0), z)
        .index_axis(Axis(ndim - 2), c) // after removing axis 0, channel axis is ndim-2
        .to_owned()
        .into_dyn()
}

fn set_zslice_channel(arr: &mut ArrayD<f32>, z: usize, c: usize, data: &ArrayD<f32>) {
    let ndim = arr.ndim();
    let mut slice = arr.index_axis_mut(Axis(0), z);
    let mut ch_slice = slice.index_axis_mut(Axis(ndim - 2), c);
    ch_slice.assign(data);
}

fn apply_to_last_channel(arr: &mut ArrayD<f32>, c: usize, f: impl Fn(f32) -> f32) {
    let ndim = arr.ndim();
    arr.index_axis_mut(Axis(ndim - 1), c).mapv_inplace(|v| f(v));
}

/// Tile-wise percentile normalization, matching Python `normalize99_tile`.
pub fn normalize99_tile(
    img: &ArrayD<f32>,
    blocksize: usize,
    lower: f64,
    upper: f64,
    tile_overlap: f64,
    norm3d: bool,
    smooth3d: u32,
    is3d: bool,
) -> Result<ArrayD<f32>> {
    let is1c = img.ndim() == 2 || (is3d && img.ndim() == 3);
    let work = if img.ndim() == 2 {
        img.view().insert_axis(Axis(2)).to_owned().into_dyn()
    } else if is3d && img.ndim() == 3 {
        img.view().insert_axis(Axis(3)).to_owned().into_dyn()
    } else {
        img.clone()
    };

    let mut out = normalize99_tile_channels_last(
        &work,
        blocksize,
        lower,
        upper,
        tile_overlap,
        norm3d,
        smooth3d,
    )?;
    if is1c {
        let last = out.ndim() - 1;
        out = out.index_axis(Axis(last), 0).to_owned().into_dyn();
    }
    Ok(out)
}

fn normalize99_tile_channels_last(
    img: &ArrayD<f32>,
    blocksize: usize,
    lower: f64,
    upper: f64,
    tile_overlap: f64,
    norm3d: bool,
    smooth3d: u32,
) -> Result<ArrayD<f32>> {
    let shape = img.shape();
    let (lz, ly, lx, nchan, had_z) = match img.ndim() {
        3 => (1, shape[0], shape[1], shape[2], false),
        4 => (shape[0], shape[1], shape[2], shape[3], true),
        _ => {
            return Err(CellposeError::Normalization(
                "tile normalization requires YXC or ZYXC input".into(),
            ));
        }
    };

    let block_y = blocksize.min(ly);
    let block_x = blocksize.min(lx);
    let tile_overlap = tile_overlap.clamp(0.05, 0.5);
    let ny = if ly <= blocksize {
        1
    } else {
        ((1.0 + 2.0 * tile_overlap) * ly as f64 / blocksize as f64).ceil() as usize
    };
    let nx = if lx <= blocksize {
        1
    } else {
        ((1.0 + 2.0 * tile_overlap) * lx as f64 / blocksize as f64).ceil() as usize
    };
    let ystart = linspace_int(0, ly - block_y, ny);
    let xstart = linspace_int(0, lx - block_x, nx);

    let mut lo_tiles = vec![vec![vec![vec![0.0f32; nchan]; nx]; ny]; lz];
    let mut hi_tiles = lo_tiles.clone();
    for z in 0..lz {
        for j in 0..ny {
            for i in 0..nx {
                let y0 = ystart[j];
                let x0 = xstart[i];
                for c in 0..nchan {
                    let mut vals = Vec::with_capacity(block_y * block_x);
                    for y in y0..y0 + block_y {
                        for x in x0..x0 + block_x {
                            vals.push(if had_z {
                                img[IxDyn(&[z, y, x, c])]
                            } else {
                                img[IxDyn(&[y, x, c])]
                            } as f64);
                        }
                    }
                    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    lo_tiles[z][j][i][c] = percentile_sorted(&vals, lower) as f32;
                    hi_tiles[z][j][i][c] = percentile_sorted(&vals, upper) as f32;
                }
            }
        }
    }

    for z in 0..lz {
        for c in 0..nchan {
            fill_sparse_tiles(&mut lo_tiles[z], &mut hi_tiles[z], c);
        }
    }

    smooth_tile_grid_axis(&mut lo_tiles, 0, 1.0);
    smooth_tile_grid_axis(&mut hi_tiles, 0, 1.0);
    smooth_tile_grid_axis(&mut lo_tiles, 1, 1.0);
    smooth_tile_grid_axis(&mut hi_tiles, 1, 1.0);
    if norm3d {
        let sigma = if smooth3d == 0 { 1.0 } else { smooth3d as f32 };
        smooth_tile_grid_axis(&mut lo_tiles, 1, sigma);
        smooth_tile_grid_axis(&mut hi_tiles, 1, sigma);
    }

    let mut lo_maps = vec![vec![Array2::<f32>::zeros((ly, lx)); nchan]; lz];
    let mut hi_maps = lo_maps.clone();
    for z in 0..lz {
        for c in 0..nchan {
            let source_z = if norm3d || lz == 1 { None } else { Some(z) };
            let lo_tile = tile_plane(&lo_tiles, source_z, c, ny, nx);
            let hi_tile = tile_plane(&hi_tiles, source_z, c, ny, nx);
            lo_maps[z][c] = resize_image_2d(&lo_tile, ly, lx);
            hi_maps[z][c] = resize_image_2d(&hi_tile, ly, lx);
        }
    }

    if !norm3d && lz > 1 {
        if nchan > 1 {
            return Err(CellposeError::Normalization(
                "cannot use norm3D=False with tile_norm, sample is too sparse; set norm3D=True or tile_norm=0".into(),
            ));
        }
        let mut min_denom = f32::INFINITY;
        for z in 0..lz {
            for c in 0..nchan {
                for y in 0..ly {
                    for x in 0..lx {
                        min_denom = min_denom.min(hi_maps[z][c][[y, x]] - lo_maps[z][c][[y, x]]);
                    }
                }
            }
        }
        if min_denom < 1e-3 {
            return Err(CellposeError::Normalization(
                "cannot use norm3D=False with tile_norm, sample is too sparse; set norm3D=True or tile_norm=0".into(),
            ));
        }
    }

    let mut out = img.clone();
    for z in 0..lz {
        for y in 0..ly {
            for x in 0..lx {
                for c in 0..nchan {
                    let lo = lo_maps[z][c][[y, x]];
                    let hi = hi_maps[z][c][[y, x]];
                    let denom = hi - lo;
                    let v = if had_z {
                        img[IxDyn(&[z, y, x, c])]
                    } else {
                        img[IxDyn(&[y, x, c])]
                    };
                    let normalized = if denom.abs() > 1e-6 {
                        (v - lo) / denom
                    } else {
                        0.0
                    };
                    if had_z {
                        out[IxDyn(&[z, y, x, c])] = normalized;
                    } else {
                        out[IxDyn(&[y, x, c])] = normalized;
                    }
                }
            }
        }
    }
    Ok(out)
}

fn smooth_tile_grid_axis(tiles: &mut Vec<Vec<Vec<Vec<f32>>>>, axis: usize, sigma: f32) {
    if sigma <= 0.0 || tiles.is_empty() || tiles[0].is_empty() || tiles[0][0].is_empty() {
        return;
    }
    let lz = tiles.len();
    let ny = tiles[0].len();
    let nx = tiles[0][0].len();
    let nchan = tiles[0][0][0].len();
    let src = tiles.clone();
    let radius = (sigma * 3.0).ceil() as isize;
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

    for z in 0..lz {
        for y in 0..ny {
            for x in 0..nx {
                for c in 0..nchan {
                    let mut acc = 0.0f32;
                    for (ki, &kv) in kernel.iter().enumerate() {
                        let offset = ki as isize - radius;
                        let value = match axis {
                            0 => src[clamp_index(z as isize + offset, lz)][y][x][c],
                            1 => src[z][clamp_index(y as isize + offset, ny)][x][c],
                            2 => src[z][y][clamp_index(x as isize + offset, nx)][c],
                            _ => src[z][y][x][c],
                        };
                        acc += value * kv;
                    }
                    tiles[z][y][x][c] = acc;
                }
            }
        }
    }
}

fn fill_sparse_tiles(lo: &mut [Vec<Vec<f32>>], hi: &mut [Vec<Vec<f32>>], c: usize) {
    let ny = lo.len();
    let nx = lo[0].len();
    let valid: Vec<(usize, usize)> = (0..ny)
        .flat_map(|j| (0..nx).map(move |i| (j, i)))
        .filter(|&(j, i)| hi[j][i][c] - lo[j][i][c] >= 1e-3)
        .collect();
    if valid.is_empty() {
        for j in 0..ny {
            for i in 0..nx {
                lo[j][i][c] = 0.0;
                hi[j][i][c] = 1.0;
            }
        }
        return;
    }
    for j in 0..ny {
        for i in 0..nx {
            if hi[j][i][c] - lo[j][i][c] < 1e-3 {
                let &(bj, bi) = valid
                    .iter()
                    .min_by_key(|&&(vj, vi)| {
                        let dy = vj as isize - j as isize;
                        let dx = vi as isize - i as isize;
                        dy * dy + dx * dx
                    })
                    .unwrap();
                lo[j][i][c] = lo[bj][bi][c];
                hi[j][i][c] = hi[bj][bi][c];
            }
        }
    }
}

fn tile_plane(
    tiles: &[Vec<Vec<Vec<f32>>>],
    z: Option<usize>,
    c: usize,
    ny: usize,
    nx: usize,
) -> Array2<f32> {
    Array2::from_shape_fn((ny, nx), |(j, i)| {
        if let Some(z) = z {
            tiles[z][j][i][c]
        } else {
            let sum: f32 = tiles.iter().map(|zt| zt[j][i][c]).sum();
            sum / tiles.len() as f32
        }
    })
}

/// Generate a normalized 2D Gaussian kernel, matching Python `gaussian_kernel`.
pub fn gaussian_kernel(sigma: f32, ly: usize, lx: usize) -> Array2<f32> {
    if sigma <= 0.0 || ly == 0 || lx == 0 {
        return Array2::<f32>::zeros((ly, lx));
    }

    let y_coords = gaussian_kernel_coords(ly, ly);
    let x_coords = gaussian_kernel_coords(ly, lx);
    let mut kernel = Array2::from_shape_fn((ly, lx), |(y, x)| {
        let r2 = y_coords[y] * y_coords[y] + x_coords[x] * x_coords[x];
        (-(r2) / (2.0 * sigma * sigma)).exp()
    });
    let sum = kernel.sum();
    if sum > 0.0 {
        kernel.mapv_inplace(|v| v / sum);
    }
    kernel
}

/// Smooth and/or sharpen an image, matching Python `smooth_sharpen_img`.
pub fn smooth_sharpen_img(
    img: &ArrayD<f32>,
    smooth_radius: f32,
    sharpen_radius: f32,
    is3d: bool,
) -> Result<ArrayD<f32>> {
    let is1c = img.ndim() == 2 || (is3d && img.ndim() == 3);
    let work = if img.ndim() == 2 {
        img.view().insert_axis(Axis(2)).to_owned().into_dyn()
    } else if is3d && img.ndim() == 3 {
        img.view().insert_axis(Axis(3)).to_owned().into_dyn()
    } else {
        img.clone()
    };

    let mut out = smooth_sharpen_img_channels_last(&work, smooth_radius, sharpen_radius)?;
    if is1c {
        let last = out.ndim() - 1;
        out = out.index_axis(Axis(last), 0).to_owned().into_dyn();
    }
    Ok(out)
}

fn smooth_sharpen_img_channels_last(
    img: &ArrayD<f32>,
    smooth_radius: f32,
    sharpen_radius: f32,
) -> Result<ArrayD<f32>> {
    let shape = img.shape();
    let (lz, ly, lx, nchan, had_z) = match img.ndim() {
        3 => (1, shape[0], shape[1], shape[2], false),
        4 => (shape[0], shape[1], shape[2], shape[3], true),
        _ => {
            return Err(CellposeError::Normalization(
                "smooth/sharpen requires YXC or ZYXC input".into(),
            ));
        }
    };
    let mut out = img.clone();
    let kernel = smooth_sharpen_kernel(smooth_radius, sharpen_radius, ly, lx);
    for z in 0..lz {
        for c in 0..nchan {
            let plane = Array2::from_shape_fn((ly, lx), |(y, x)| {
                if had_z {
                    img[IxDyn(&[z, y, x, c])]
                } else {
                    img[IxDyn(&[y, x, c])]
                }
            });
            let filtered = circular_filter_fftshift(&plane, &kernel);
            for y in 0..ly {
                for x in 0..lx {
                    if had_z {
                        out[IxDyn(&[z, y, x, c])] = filtered[[y, x]];
                    } else {
                        out[IxDyn(&[y, x, c])] = filtered[[y, x]];
                    }
                }
            }
        }
    }
    Ok(out)
}

fn gaussian_kernel_coords(ly: usize, len: usize) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    if len == 1 {
        return vec![-(ly as f32) / 2.0];
    }
    (0..len)
        .map(|i| -(ly as f32) / 2.0 + (ly as f32 + 1.0) * i as f32 / (len - 1) as f32)
        .collect()
}

fn smooth_sharpen_kernel(
    smooth_radius: f32,
    sharpen_radius: f32,
    ly: usize,
    lx: usize,
) -> Array2<f32> {
    if smooth_radius > 0.0 {
        let mut kernel = gaussian_kernel(smooth_radius, ly, lx);
        if sharpen_radius > 0.0 {
            kernel -= &gaussian_kernel(sharpen_radius, ly, lx);
        }
        kernel
    } else if sharpen_radius > 0.0 {
        let mut kernel = gaussian_kernel(sharpen_radius, ly, lx).mapv(|v| -v);
        if ly > 0 && lx > 0 {
            kernel[[ly / 2, lx / 2]] = 1.0;
        }
        kernel
    } else {
        let mut kernel = Array2::<f32>::zeros((ly, lx));
        if ly > 0 && lx > 0 {
            kernel[[ly / 2, lx / 2]] = 1.0;
        }
        kernel
    }
}

fn circular_filter_fftshift(img: &Array2<f32>, kernel: &Array2<f32>) -> Array2<f32> {
    let (ly, lx) = img.dim();
    if ly == 0 || lx == 0 {
        return img.clone();
    }

    let mut img_freq = Array2::from_shape_fn((ly, lx), |(y, x)| Complex32::new(img[[y, x]], 0.0));
    let mut kernel_freq =
        Array2::from_shape_fn((ly, lx), |(y, x)| Complex32::new(kernel[[y, x]], 0.0));
    fft2_inplace(&mut img_freq, false);
    fft2_inplace(&mut kernel_freq, false);
    for (a, b) in img_freq.iter_mut().zip(kernel_freq.iter()) {
        *a *= b.conj();
    }
    fft2_inplace(&mut img_freq, true);

    Array2::from_shape_fn((ly, lx), |(y, x)| {
        img_freq[[(y + ly - ly / 2) % ly, (x + lx - lx / 2) % lx]].re
    })
}

fn fft2_inplace(data: &mut Array2<Complex32>, inverse: bool) {
    let (ly, lx) = data.dim();
    let mut planner = FftPlanner::<f32>::new();
    let fft_x = if inverse {
        planner.plan_fft_inverse(lx)
    } else {
        planner.plan_fft_forward(lx)
    };
    for mut row in data.rows_mut() {
        let row_slice = row.as_slice_mut().expect("ndarray rows are contiguous");
        fft_x.process(row_slice);
    }

    let fft_y = if inverse {
        planner.plan_fft_inverse(ly)
    } else {
        planner.plan_fft_forward(ly)
    };
    let mut column = vec![Complex32::ZERO; ly];
    for x in 0..lx {
        for y in 0..ly {
            column[y] = data[[y, x]];
        }
        fft_y.process(&mut column);
        for y in 0..ly {
            data[[y, x]] = column[y];
        }
    }

    if inverse {
        let scale = (ly * lx) as f32;
        data.mapv_inplace(|v| v / scale);
    }
}

fn set_last_channel_to_value(arr: &mut ArrayD<f32>, c: usize, value: f32) {
    let ndim = arr.ndim();
    arr.index_axis_mut(Axis(ndim - 1), c).fill(value);
}

fn clamp_index(idx: isize, len: usize) -> usize {
    idx.clamp(0, len.saturating_sub(1) as isize) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    #[test]
    fn test_normalize99_basic() {
        let data =
            ArrayD::from_shape_vec(IxDyn(&[10]), (0..10).map(|i| i as f32).collect()).unwrap();
        let normed = normalize99(&data, 0.0, 100.0);
        // Min should be ~0, max should be ~1
        assert!(normed.iter().copied().reduce(f32::min).unwrap().abs() < 0.01);
        assert!((normed.iter().copied().reduce(f32::max).unwrap() - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_normalize99_downsample_exposes_python_downsample_parameter() {
        let data =
            ArrayD::from_shape_vec(IxDyn(&[4, 5]), (0..20).map(|i| i as f32).collect()).unwrap();

        assert_eq!(
            normalize99_downsample(&data, 1.0, 99.0, false),
            normalize99(&data, 1.0, 99.0)
        );
        assert_eq!(
            normalize99_downsample(&data, 1.0, 99.0, true),
            normalize99(&data, 1.0, 99.0)
        );
    }

    #[test]
    fn test_normalize99_flat() {
        let data = ArrayD::from_elem(IxDyn(&[10]), 5.0f32);
        let normed = normalize99(&data, 1.0, 99.0);
        // Flat input → all zeros
        assert!(normed.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_taper_mask_shape() {
        let mask = taper_mask(224, 224, 7.5);
        assert_eq!(mask.dim(), (224, 224));
        // Center should be close to 1, edges close to 0
        assert!(mask[[112, 112]] > 0.9);
        assert!(mask[[0, 0]] < 0.1);
    }

    #[test]
    fn test_convert_image_2d() {
        let img = ArrayD::from_elem(IxDyn(&[64, 64]), 1.0f32);
        let out = convert_image(&img, None, None, false).unwrap();
        assert_eq!(out.shape(), &[64, 64, 1]);
    }

    #[test]
    fn test_convert_image_3chan() {
        let img = ArrayD::from_elem(IxDyn(&[64, 64, 3]), 1.0f32);
        let out = convert_image(&img, Some(2), None, false).unwrap();
        assert_eq!(out.shape(), &[64, 64, 3]);
    }

    #[test]
    fn test_convert_image_chan_first() {
        let img = ArrayD::from_elem(IxDyn(&[2, 64, 64]), 1.0f32);
        let out = convert_image(&img, None, None, false).unwrap();
        assert_eq!(out.shape(), &[64, 64, 2]);
    }

    #[test]
    fn test_convert_image_truncates_only_extra_channels() {
        let img = ArrayD::from_shape_vec(
            IxDyn(&[2, 2, 4]),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        )
        .unwrap();
        let out = convert_image(&img, Some(2), None, false).unwrap();
        assert_eq!(out.shape(), &[2, 2, 3]);
        assert_eq!(out[IxDyn(&[0, 0, 0])], 1.0);
        assert_eq!(out[IxDyn(&[0, 0, 2])], 3.0);
    }

    #[test]
    fn test_convert_image_3d_requires_explicit_z_axis() {
        let img = ArrayD::from_elem(IxDyn(&[3, 4, 5]), 1.0f32);
        let err = convert_image(&img, None, None, true).unwrap_err();
        assert!(err.to_string().contains("z_axis must be specified"));

        let out = convert_image(&img, None, Some(0), true).unwrap();
        assert_eq!(out.shape(), &[3, 4, 5, 1]);
    }

    #[test]
    fn test_normalize_img_zeroes_flat_channels_before_invert() {
        let img = ArrayD::from_shape_vec(
            IxDyn(&[2, 2, 2]),
            vec![0.0, 5.0, 1.0, 5.0, 2.0, 5.0, 3.0, 5.0],
        )
        .unwrap();
        let params = NormalizeParams {
            invert: true,
            percentile: Some((0.0, 100.0)),
            ..Default::default()
        };
        let out = normalize_img(&img, &params).unwrap();
        assert_eq!(out[IxDyn(&[0, 0, 0])], 1.0);
        assert_eq!(out[IxDyn(&[1, 1, 0])], 0.0);
        for y in 0..2 {
            for x in 0..2 {
                assert_eq!(out[IxDyn(&[y, x, 1])], 0.0);
            }
        }
    }

    #[test]
    fn test_normalize_img_tile_norm_uses_local_percentiles() {
        let img =
            ArrayD::from_shape_vec(IxDyn(&[4, 4, 1]), (0..16).map(|v| v as f32).collect()).unwrap();
        let params = NormalizeParams {
            tile_norm_blocksize: 2,
            percentile: Some((0.0, 100.0)),
            ..Default::default()
        };
        let out = normalize_img(&img, &params).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn test_normalize_img_respects_non_last_channel_axis() {
        let img = ArrayD::from_shape_vec(
            IxDyn(&[2, 2, 2]),
            vec![0.0, 1.0, 2.0, 3.0, 5.0, 5.0, 5.0, 5.0],
        )
        .unwrap();
        let params = NormalizeParams {
            axis: 0,
            percentile: Some((0.0, 100.0)),
            ..Default::default()
        };
        let out = normalize_img(&img, &params).unwrap();
        assert_eq!(out.shape(), &[2, 2, 2]);
        assert_eq!(out[IxDyn(&[0, 0, 0])], 0.0);
        assert_eq!(out[IxDyn(&[0, 1, 1])], 1.0);
        assert_eq!(out[IxDyn(&[1, 0, 0])], 0.0);
    }

    #[test]
    fn test_make_tiles_no_augment() {
        let img = Array3::<f32>::zeros((3, 100, 100));
        let tiles = make_tiles(&img, 224, false, 0.1);
        // Image smaller than bsize → single tile
        assert_eq!(tiles.ysub.len(), 1);
        assert_eq!(tiles.xsub.len(), 1);
    }

    #[test]
    fn test_make_tiles_uses_numpy_truncating_linspace() {
        let img = Array3::<f32>::zeros((1, 700, 700));
        let tiles = make_tiles(&img, 224, false, 0.1);
        assert_eq!(
            tiles.ysub,
            vec![
                [0, 224],
                [0, 224],
                [0, 224],
                [0, 224],
                [158, 382],
                [158, 382],
                [158, 382],
                [158, 382],
                [317, 541],
                [317, 541],
                [317, 541],
                [317, 541],
                [476, 700],
                [476, 700],
                [476, 700],
                [476, 700],
            ]
        );
        assert_eq!(
            tiles.xsub,
            vec![
                [0, 224],
                [158, 382],
                [317, 541],
                [476, 700],
                [0, 224],
                [158, 382],
                [317, 541],
                [476, 700],
                [0, 224],
                [158, 382],
                [317, 541],
                [476, 700],
                [0, 224],
                [158, 382],
                [317, 541],
                [476, 700],
            ]
        );
    }

    #[test]
    fn test_make_tiles_augment_flip_axes_match_python() {
        let img = Array3::from_shape_fn((1, 8, 8), |(_, y, x)| (10 * y + x) as f32);
        let tiles = make_tiles(&img, 4, true, 0.1);

        // j even, i odd: Python uses IMG[j, i, :, ::-1, :] (flip Y).
        assert_eq!(tiles.img[[0, 1, 0, 0, 0]], img[[0, 3, 1]]);
        assert_eq!(tiles.img[[0, 1, 0, 3, 0]], img[[0, 0, 1]]);

        // j odd, i even: Python uses IMG[j, i, :, :, ::-1] (flip X).
        assert_eq!(tiles.img[[1, 0, 0, 0, 0]], img[[0, 1, 3]]);
        assert_eq!(tiles.img[[1, 0, 0, 0, 3]], img[[0, 1, 0]]);
    }

    #[test]
    fn test_average_tiles_uncovered_pixels_are_nan_like_python_divide() {
        let y = ndarray::Array4::<f32>::from_elem((1, 1, 1, 1), 2.0);
        let out = average_tiles(&y, &[[0, 1]], &[[0, 1]], 2, 2);

        assert!(out[[0, 0, 0]].is_finite());
        assert!(out[[0, 0, 1]].is_nan());
        assert!(out[[0, 1, 0]].is_nan());
        assert!(out[[0, 1, 1]].is_nan());
    }

    #[test]
    fn test_random_rotate_resize_scale_divides_by_rescale_like_python() {
        let scale = augmentation_scale_option(0.25, Some(0.5), 2.0);
        let expected = ((1.0 - 0.5 / 2.0) + 0.5 * 0.25) / 2.0;
        assert!((scale - expected).abs() < 1e-12);
    }

    #[test]
    fn test_random_rotate_and_resize_returns_python_batch_shapes_and_scale() {
        let x = vec![
            Array3::from_elem((2, 8, 9), 1.0).into_dyn(),
            Array3::from_elem((2, 8, 9), 2.0).into_dyn(),
        ];
        let y = vec![
            Array3::from_elem((3, 8, 9), 0.5).into_dyn(),
            Array3::from_elem((3, 8, 9), 1.5).into_dyn(),
        ];
        let params = RandomRotateAndResizeParams {
            scale_range: Some(0.0),
            xy: (6, 7),
            do_flip: false,
            rotate: false,
            rescale: Some(vec![2.0, 4.0]),
            ..Default::default()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let (imgi, lbl, scale) = random_rotate_and_resize(&x, Some(&y), &params, &mut rng).unwrap();

        assert_eq!(imgi.shape(), &[2, 2, 6, 7]);
        assert_eq!(lbl.unwrap().shape(), &[2, 3, 6, 7]);
        assert_eq!(scale, vec![0.5, 0.25]);
    }

    #[test]
    fn test_random_rotate_and_resize_accepts_no_labels() {
        let x = vec![Array3::from_elem((1, 8, 8), 1.0).into_dyn()];
        let params = RandomRotateAndResizeParams {
            scale_range: Some(0.0),
            xy: (4, 4),
            do_flip: false,
            rotate: false,
            ..Default::default()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        let (imgi, lbl, scale) = random_rotate_and_resize(&x, None, &params, &mut rng).unwrap();

        assert_eq!(imgi.shape(), &[1, 1, 4, 4]);
        assert!(lbl.is_none());
        assert_eq!(scale, vec![1.0]);
    }

    #[test]
    fn test_random_rotate_and_resize_rejects_4d_without_do_3d() {
        let x = vec![ArrayD::from_elem(IxDyn(&[3, 1, 4, 5]), 1.0)];
        let params = RandomRotateAndResizeParams {
            scale_range: Some(0.0),
            xy: (4, 5),
            do_flip: false,
            rotate: false,
            ..Default::default()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);

        let err = random_rotate_and_resize(&x, None, &params, &mut rng).unwrap_err();

        assert!(err.to_string().contains("do_3D must be true"));
    }

    #[test]
    fn test_random_rotate_and_resize_identity_preserves_bilinear_borders() {
        let img = Array3::from_shape_fn((1, 3, 4), |(_, y, x)| (10 * y + x) as f32);
        let labels = Array3::from_shape_fn((3, 3, 4), |(c, y, x)| (100 * c + 10 * y + x) as f32);
        let params = RandomRotateAndResizeParams {
            scale_range: Some(0.0),
            xy: (3, 4),
            do_flip: false,
            rotate: false,
            ..Default::default()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let (imgi, lbl, _) = random_rotate_and_resize(
            &[img.clone().into_dyn()],
            Some(&[labels.clone().into_dyn()]),
            &params,
            &mut rng,
        )
        .unwrap();
        let lbl = lbl.unwrap();

        assert_eq!(imgi[[0, 0, 0, 0]], img[[0, 0, 0]]);
        assert_eq!(imgi[[0, 0, 2, 3]], img[[0, 2, 3]]);
        assert_eq!(lbl[[0, 1, 2, 3]], labels[[1, 2, 3]]);
        assert_eq!(lbl[[0, 2, 2, 3]], labels[[2, 2, 3]]);
    }

    #[test]
    fn test_augmentation_sampling_uses_opencv_constant_border() {
        let img = ndarray::array![[1.0f32, 2.0], [3.0, 4.0]].into_dyn();

        // cv2.remap(..., INTER_LINEAR, BORDER_CONSTANT) for these coordinates:
        // x=1.25,y=0.0 -> 1.5; x=-0.25,y=0.0 -> 0.75;
        // x=0.5,y=1.25 -> 2.625.
        assert!((sample_bilinear(&img, 0, None, 0.0, 1.25) - 1.5).abs() < 1e-6);
        assert!((sample_bilinear(&img, 0, None, 0.0, -0.25) - 0.75).abs() < 1e-6);
        assert!((sample_bilinear(&img, 0, None, 1.25, 0.5) - 2.625).abs() < 1e-6);

        // cv2.remap(..., INTER_NEAREST, BORDER_CONSTANT) rounds before checking
        // the border: x=1.25 is still the edge pixel, while x=1.75 is outside.
        assert_eq!(sample_nearest(&img, 0, None, 0.0, 1.25), 2.0);
        assert_eq!(sample_nearest(&img, 0, None, 0.0, 1.75), 0.0);
    }

    #[test]
    fn test_random_rotate_and_resize_keeps_python_scale_return_when_random_per_image_false() {
        let x = vec![
            Array3::from_elem((1, 8, 8), 1.0).into_dyn(),
            Array3::from_elem((1, 8, 8), 2.0).into_dyn(),
        ];
        let params = RandomRotateAndResizeParams {
            scale_range: Some(1.0),
            xy: (4, 4),
            do_flip: false,
            rotate: false,
            random_per_image: false,
            ..Default::default()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let (_, _, scale) = random_rotate_and_resize(&x, None, &params, &mut rng).unwrap();

        assert_ne!(scale[0], 1.0);
        assert_eq!(scale[1], 1.0);
    }

    #[test]
    fn test_random_rotate_and_resize_do_3d_uses_zcrop_shape() {
        let x = vec![ArrayD::from_elem(IxDyn(&[1, 8, 6, 6]), 1.0)];
        let y = vec![ArrayD::from_elem(IxDyn(&[3, 8, 6, 6]), 0.0)];
        let params = RandomRotateAndResizeParams {
            scale_range: Some(0.0),
            xy: (4, 5),
            do_3d: true,
            zcrop: 3,
            do_flip: false,
            rotate: false,
            ..Default::default()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(4);
        let (imgi, lbl, _) = random_rotate_and_resize(&x, Some(&y), &params, &mut rng).unwrap();

        assert_eq!(imgi.shape(), &[1, 1, 3, 4, 5]);
        assert_eq!(lbl.unwrap().shape(), &[1, 3, 3, 4, 5]);
    }

    #[test]
    fn test_pad_image_nd() {
        let img = ArrayD::from_elem(IxDyn(&[3, 100, 100]), 1.0f32);
        let out = pad_image_nd(&img, 16, 1, None, false);
        let (padded_ref, ysub_ref, xsub_ref) = out.as_python_tuple();
        assert_eq!(ysub_ref.len(), 100);
        assert_eq!(xsub_ref.len(), 100);
        assert_eq!(padded_ref.shape()[0], 3);
        assert!(out.as_python_tuple_zpad().is_none());

        let (padded, ysub, xsub, zsub) = out.into_tuple();
        // Padded dims should be multiples of 16 (plus extra)
        assert_eq!(ysub.len(), 100);
        assert_eq!(xsub.len(), 100);
        assert!(zsub.is_none());
        assert!(padded.shape()[1] >= 100);
        assert!(padded.shape()[2] >= 100);
    }

    #[test]
    fn test_pad_image_nd_zpad_python_tuple() {
        let img = ArrayD::from_elem(IxDyn(&[3, 5, 20, 21]), 1.0f32);
        let out = pad_image_nd(&img, 16, 1, None, true);
        let (padded, ysub, xsub, zsub) = out.as_python_tuple_zpad().unwrap();
        assert_eq!(ysub.len(), 20);
        assert_eq!(xsub.len(), 21);
        assert_eq!(zsub.len(), 5);
        assert_eq!(padded.ndim(), 4);
    }

    #[test]
    fn test_pad_image_nd_4d_without_zpad_omits_zsub() {
        let img = ArrayD::from_elem(IxDyn(&[3, 5, 20, 21]), 1.0f32);
        let out = pad_image_nd(&img, 16, 1, None, false);
        assert!(out.as_python_tuple_zpad().is_none());
        let (_, _, _, zsub) = out.into_tuple();
        assert!(zsub.is_none());
    }

    #[test]
    fn test_get_pad_yx() {
        let (y1, y2, _x1, _x2) = get_pad_yx(100, 100, 16, 1, None);
        // After padding: 100 + y1 + y2 should be multiple of 16 + extra*div
        let total_y = 100 + y1 + y2;
        assert!(total_y % 16 == 0 || y1 + y2 >= 16); // at least extra padding
    }

    #[test]
    fn test_resize_image_2d() {
        let img = Array2::from_elem((10, 10), 1.0f32);
        let resized = resize_image_2d(&img, 20, 20);
        assert_eq!(resized.dim(), (20, 20));
        // All values should be ~1.0 since input is uniform
        assert!((resized[[10, 10]] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_resize_image_2d_matches_opencv_center_mapping() {
        let img = Array2::from_shape_vec((2, 2), vec![0.0, 10.0, 20.0, 30.0]).unwrap();
        let resized = resize_image_2d(&img, 4, 4);
        assert_eq!(resized[[0, 0]], 0.0);
        assert!((resized[[1, 1]] - 7.5).abs() < 1e-6);
        assert!((resized[[2, 2]] - 22.5).abs() < 1e-6);
        assert_eq!(resized[[3, 3]], 30.0);
    }

    #[test]
    fn test_normalize99_tile_multichannel_stack_norm3d_false_errors_like_python() {
        let img = ArrayD::from_shape_fn(IxDyn(&[2, 4, 4, 2]), |idx| {
            (idx[0] * 100 + idx[1] * 10 + idx[2] + idx[3]) as f32
        });
        let err = normalize99_tile(&img, 2, 1.0, 99.0, 0.1, false, 1, true).unwrap_err();
        assert!(err
            .to_string()
            .contains("cannot use norm3D=False with tile_norm"));
    }

    #[test]
    fn test_move_axis_matches_python_ordering() {
        let img =
            ArrayD::from_shape_vec(IxDyn(&[2, 3, 4]), (0..24).map(|v| v as f32).collect()).unwrap();
        let first = move_axis(&img, 2, true).unwrap();
        assert_eq!(first.shape(), &[4, 2, 3]);
        assert_eq!(first[IxDyn(&[1, 0, 0])], img[IxDyn(&[0, 0, 1])]);

        let last = move_axis(&img, 0, false).unwrap();
        assert_eq!(last.shape(), &[3, 4, 2]);
        assert_eq!(last[IxDyn(&[0, 0, 1])], img[IxDyn(&[1, 0, 0])]);
    }

    #[test]
    fn test_move_min_dim_and_update_axis() {
        let img = ArrayD::from_elem(IxDyn(&[3, 20, 30]), 1.0f32);
        let moved = move_min_dim(&img, false).unwrap();
        assert_eq!(moved.shape(), &[20, 30, 3]);
        assert_eq!(update_axis(3, &[1], 4), Some(2));
        assert_eq!(update_axis(1, &[1], 4), None);
    }

    #[test]
    fn test_resize_image_channel_last_and_stack_no_channels() {
        let img = ArrayD::from_elem(IxDyn(&[4, 5, 2]), 7.0f32);
        let resized = resize_image(&img, Some(8), Some(10), None, false).unwrap();
        assert_eq!(resized.shape(), &[8, 10, 2]);
        assert_eq!(resized[IxDyn(&[4, 5, 1])], 7.0);

        let stack = ArrayD::from_elem(IxDyn(&[3, 4, 5]), 2.0f32);
        let resized = resize_image(&stack, Some(8), Some(10), None, true).unwrap();
        assert_eq!(resized.shape(), &[3, 8, 10]);
        assert_eq!(resized[IxDyn(&[2, 4, 5])], 2.0);
    }

    #[test]
    fn test_resize_image_3d_resizes_yx_then_z_with_channels() {
        let img = ArrayD::from_elem(IxDyn(&[2, 3, 4, 2]), 5.0f32);
        let resized = resize_image_3d(&img, [4, 6, 8], false).unwrap();
        assert_eq!(resized.shape(), &[4, 6, 8, 2]);
        assert_eq!(resized[IxDyn(&[3, 5, 7, 1])], 5.0);
    }

    #[test]
    fn test_resize_image_3d_resizes_no_channel_volume() {
        let img = ArrayD::from_elem(IxDyn(&[2, 3, 4]), 7.0f32);
        let resized = resize_image_3d(&img, [4, 6, 8], true).unwrap();
        assert_eq!(resized.shape(), &[4, 6, 8]);
        assert_eq!(resized[IxDyn(&[3, 5, 7])], 7.0);
    }

    #[test]
    fn test_resize_image_requires_lx_without_rsz_like_python() {
        let img = ArrayD::from_elem(IxDyn(&[4, 5, 2]), 7.0f32);
        let err = resize_image(&img, Some(8), None, None, false)
            .expect_err("Python requires either Ly/Lx or rsz");
        assert!(err.to_string().contains("must give Lx"));
    }
}
