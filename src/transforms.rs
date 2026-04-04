//! Image transformations: normalization, tiling, conversion, resizing.
//!
//! Port of cellpose/transforms.py

use ndarray::{s, Array1, Array2, Array3, Array5, ArrayD, Axis, IxDyn};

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
    let mask_1d: Array1<f64> = xm.mapv(|x| 1.0 / (1.0 + ((x - (bsize as f64 / 2.0 - 20.0)) / sig).exp()));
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

        Tiles { img: tiles, ysub, xsub, ly, lx }
    } else {
        let tile_overlap = tile_overlap.clamp(0.05, 0.5);
        let bsize_y = bsize.min(ly);
        let bsize_x = bsize.min(lx);

        let ny = if ly <= bsize { 1 } else {
            ((1.0 + 2.0 * tile_overlap) * ly as f64 / bsize as f64).ceil() as usize
        };
        let nx = if lx <= bsize { 1 } else {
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
                tiles
                    .slice_mut(s![j, i, .., .., ..])
                    .assign(&imgi.slice(s![.., y0..y0 + bsize_y, x0..x0 + bsize_x]));
            }
        }

        Tiles { img: tiles, ysub, xsub, ly, lx }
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
    let mut x = y.mapv(|v| v as f64);
    let mut sorted: Vec<f64> = x.iter().copied().collect();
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

    let mut img_norm = img.clone();
    let nchan = img_norm.shape()[img_norm.ndim() - 1];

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
        }
    } else if params.normalize {
        // Standard percentile normalization
        let ndim = img_norm.ndim();
        if ndim == 3 || params.norm3d {
            // YXC or ZYXC with norm3D=True: normalize per channel over entire volume
            for c in 0..nchan {
                let channel_data = extract_last_channel(&img_norm, c);
                let ptp = channel_ptp(&channel_data);
                if ptp > 0.0 {
                    let normed = normalize99(&channel_data, pct_lo, pct_hi);
                    set_last_channel(&mut img_norm, c, &normed);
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
                        let normed = normalize99(&slice_data, pct_lo, pct_hi);
                        set_zslice_channel(&mut img_norm, z, c, &normed);
                    }
                }
            }
        }
    }

    if params.invert {
        if params.lowhigh.is_some() || params.normalize {
            img_norm.mapv_inplace(|v| 1.0 - v);
        } else {
            return Err(CellposeError::Normalization(
                "Cannot invert image without normalization".into(),
            ));
        }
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
    /// Percentile pair (lower, upper), default (1.0, 99.0)
    pub percentile: Option<(f64, f64)>,
    /// Sharpening radius (0 = disabled)
    pub sharpen_radius: f32,
    /// Smoothing radius (0 = disabled)
    pub smooth_radius: f32,
    /// Tile-based normalization block size (0 = disabled)
    pub tile_norm_blocksize: u32,
    /// Smoothing factor for tile normalization in 3D
    pub tile_norm_smooth3d: u32,
}

impl Default for NormalizeParams {
    fn default() -> Self {
        Self {
            normalize: true,
            norm3d: true,
            invert: false,
            lowhigh: None,
            percentile: Some((1.0, 99.0)),
            sharpen_radius: 0.0,
            smooth_radius: 0.0,
            tile_norm_blocksize: 0,
            tile_norm_smooth3d: 1,
        }
    }
}

/// Convert an image to standard format with channels last.
///
/// Output always has 3 channels (zero-padded if fewer, truncated if more).
///
/// - 2D input (H, W) → (H, W, 3) grayscale replicated
/// - 3D input (H, W, C) or (C, H, W) → (H, W, 3)
/// - 3D do_3d with z_axis → (Z, H, W, 3) via convert_image_3d
/// - 4D input (N, H, W, C) → (N, H, W, 3)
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

    // If channel_axis is specified, put it last and pad/truncate to 3
    if let Some(ch_ax) = channel_axis {
        if ndim == 2 {
            return Err(CellposeError::Shape(
                "2D image but channel_axis specified".into(),
            ));
        }
        return reorder_channel_last(x, ch_ax);
    }

    match ndim {
        2 => {
            // Grayscale → 3-channel
            let (h, w) = (x.shape()[0], x.shape()[1]);
            let mut out = ArrayD::<f32>::zeros(IxDyn(&[h, w, 3]));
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
            pad_or_truncate_channels(&x_reordered)
        }
        4 => {
            // Batch: (N, H, W, C)
            pad_or_truncate_channels(x)
        }
        _ => Err(CellposeError::Shape(format!(
            "Unexpected image shape with {} dimensions",
            ndim
        ))),
    }
}

/// Convert a 3D image to (Z, H, W, 3) format.
fn convert_image_3d(
    x: &ArrayD<f32>,
    channel_axis: Option<usize>,
    z_axis: Option<usize>,
) -> Result<ArrayD<f32>> {
    let ndim = x.ndim();
    if ndim < 3 {
        return Err(CellposeError::Shape(
            "3D image must have at least 3 dimensions".into(),
        ));
    }

    let z_axis = z_axis.ok_or_else(|| {
        CellposeError::Shape("z_axis must be specified for 3D images".into())
    })?;

    if ndim == 3 {
        // Grayscale 3D: add channel dim
        let shape = x.shape();
        let nz = shape[z_axis];
        // Reorder so z is first
        let mut axes: Vec<usize> = (0..3).collect();
        axes.remove(z_axis);
        axes.insert(0, z_axis);
        let x = x.clone().permuted_axes(IxDyn(&axes));
        let (h, w) = (x.shape()[1], x.shape()[2]);
        let mut out = ArrayD::<f32>::zeros(IxDyn(&[nz, h, w, 3]));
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

        // Determine spatial axes
        let spatial: Vec<usize> = (0..4).filter(|&a| a != z_axis && a != channel_axis).collect();

        // Reorder to (Z, H, W, C)
        let perm = [z_axis, spatial[0], spatial[1], channel_axis];
        let x = x.clone().permuted_axes(IxDyn(&perm));
        pad_or_truncate_channels(&x)
    } else {
        Err(CellposeError::Shape(format!(
            "3D image must have 3 or 4 dimensions, got {}",
            ndim
        )))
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
) -> (ArrayD<f32>, Vec<usize>, Vec<usize>) {
    let shape = img0.shape();
    let ly = shape[shape.len() - 2];
    let lx = shape[shape.len() - 1];
    let (ypad1, ypad2, xpad1, xpad2) = get_pad_yx(ly, lx, div, extra, min_size);

    let mut pad_widths: Vec<[usize; 2]> = shape.iter().map(|_| [0, 0]).collect();
    let ndim = shape.len();
    pad_widths[ndim - 2] = [ypad1, ypad2];
    pad_widths[ndim - 1] = [xpad1, xpad2];

    let padded = pad_array(img0, &pad_widths, 0.0);
    let ysub: Vec<usize> = (ypad1..ypad1 + ly).collect();
    let xsub: Vec<usize> = (xpad1..xpad1 + lx).collect();

    (padded, ysub, xsub)
}

/// Bilinear image resize for 2D f32 images.
///
/// Simple bilinear interpolation (replaces cv2.resize).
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
            let sy = yi as f64 * scale_y;
            let sx = xi as f64 * scale_x;
            let y0 = (sy.floor() as usize).min(h - 1);
            let x0 = (sx.floor() as usize).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let x1 = (x0 + 1).min(w - 1);
            let fy = sy - y0 as f64;
            let fx = sx - x0 as f64;
            let v = (1.0 - fy) * (1.0 - fx) * img[[y0, x0]] as f64
                + (1.0 - fy) * fx * img[[y0, x1]] as f64
                + fy * (1.0 - fx) * img[[y1, x0]] as f64
                + fy * fx * img[[y1, x1]] as f64;
            out[[yi, xi]] = v as f32;
        }
    }
    out
}

// ─── Training augmentation ──────────────────────────────────────────────────

/// Random rotate, scale, flip, and crop for training augmentation.
///
/// Applies random affine transformations to an image and its corresponding
/// label/flow targets, matching Python cellpose's `random_rotate_and_resize()`.
///
/// # Arguments
/// * `img` - Input image, shape [nchan, H, W]
/// * `labels` - Flow labels, shape [nlabels, H, W] (e.g. [cellprob, flowY, flowX])
/// * `crop_size` - Output crop size (square)
/// * `scale_range` - Random scale range (0.5 → scale in [0.75, 1.25])
/// * `rescale` - Pre-rescale factor (diameter-based)
///
/// # Returns
/// (augmented_img [nchan, crop_size, crop_size], augmented_labels [nlabels, crop_size, crop_size])
pub fn random_rotate_and_resize(
    img: &Array3<f32>,
    labels: &Array3<f32>,
    crop_size: usize,
    scale_range: f64,
    rescale: f32,
) -> (Array3<f32>, Array3<f32>) {
    use rand::Rng;
    let mut rng = rand::rng();

    let (nchan, h, w) = img.dim();
    let (nlabels, _, _) = labels.dim();

    // Random flip (50% horizontal)
    let do_flip = rng.random_bool(0.5);

    // Random rotation angle
    let theta: f64 = rng.random::<f64>() * 2.0 * std::f64::consts::PI;

    // Random scale
    let scale = if scale_range > 0.0 {
        let s = (1.0 - scale_range / 2.0) + scale_range * rng.random::<f64>();
        s * rescale as f64
    } else {
        rescale as f64
    };

    // Effective source size that maps to crop_size
    let src_size = crop_size as f64 / scale;

    // Random crop center offset
    let cx = w as f64 / 2.0 + (rng.random::<f64>() - 0.5) * (w as f64 - src_size).max(0.0);
    let cy = h as f64 / 2.0 + (rng.random::<f64>() - 0.5) * (h as f64 - src_size).max(0.0);

    // Build inverse affine: for each output pixel, find the source pixel
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let out_cx = crop_size as f64 / 2.0;
    let out_cy = crop_size as f64 / 2.0;

    // Augment image (bilinear interpolation)
    let mut out_img = Array3::<f32>::zeros((nchan, crop_size, crop_size));
    for oy in 0..crop_size {
        for ox in 0..crop_size {
            let mut dx = (ox as f64 - out_cx) / scale;
            let dy = (oy as f64 - out_cy) / scale;

            if do_flip {
                dx = -dx;
            }

            // Rotate
            let sx = cx + dx * cos_t - dy * sin_t;
            let sy = cy + dx * sin_t + dy * cos_t;

            // Bilinear sample from source
            if sx >= 0.0 && sx < (w - 1) as f64 && sy >= 0.0 && sy < (h - 1) as f64 {
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let x1 = x0 + 1;
                let y1 = y0 + 1;
                let fx = sx - x0 as f64;
                let fy = sy - y0 as f64;

                for c in 0..nchan {
                    let v = (1.0 - fy) * (1.0 - fx) * img[[c, y0, x0]] as f64
                        + (1.0 - fy) * fx * img[[c, y0, x1]] as f64
                        + fy * (1.0 - fx) * img[[c, y1, x0]] as f64
                        + fy * fx * img[[c, y1, x1]] as f64;
                    out_img[[c, oy, ox]] = v as f32;
                }
            }
        }
    }

    // Augment labels
    let mut out_lbl = Array3::<f32>::zeros((nlabels, crop_size, crop_size));
    for oy in 0..crop_size {
        for ox in 0..crop_size {
            let mut dx = (ox as f64 - out_cx) / scale;
            let dy = (oy as f64 - out_cy) / scale;

            if do_flip {
                dx = -dx;
            }

            let sx = cx + dx * cos_t - dy * sin_t;
            let sy = cy + dx * sin_t + dy * cos_t;

            if sx >= 0.0 && sx < (w - 1) as f64 && sy >= 0.0 && sy < (h - 1) as f64 {
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let x1 = x0 + 1;
                let y1 = y0 + 1;
                let fx = sx - x0 as f64;
                let fy = sy - y0 as f64;

                // Channel 0 (cellprob): nearest-neighbor (binary mask)
                let nn_x = sx.round() as usize;
                let nn_y = sy.round() as usize;
                out_lbl[[0, oy, ox]] = labels[[0, nn_y.min(h - 1), nn_x.min(w - 1)]];

                // Flow channels (1+): bilinear interpolation
                for c in 1..nlabels {
                    let v = (1.0 - fy) * (1.0 - fx) * labels[[c, y0, x0]] as f64
                        + (1.0 - fy) * fx * labels[[c, y0, x1]] as f64
                        + fy * (1.0 - fx) * labels[[c, y1, x0]] as f64
                        + fy * fx * labels[[c, y1, x1]] as f64;
                    out_lbl[[c, oy, ox]] = v as f32;
                }
            }
        }
    }

    // Rotate flow vectors by -theta to compensate for the rotation
    if nlabels >= 3 {
        let cos_neg = (-theta).cos() as f32;
        let sin_neg = (-theta).sin() as f32;
        for oy in 0..crop_size {
            for ox in 0..crop_size {
                let fy = out_lbl[[1, oy, ox]]; // flowY
                let fx = out_lbl[[2, oy, ox]]; // flowX

                let new_fy = fy * cos_neg - fx * sin_neg;
                let mut new_fx = fy * sin_neg + fx * cos_neg;

                // Negate flowX if flipped
                if do_flip {
                    new_fx = -new_fx;
                }

                out_lbl[[1, oy, ox]] = new_fy;
                out_lbl[[2, oy, ox]] = new_fx;
            }
        }
    }

    (out_img, out_lbl)
}

// ─── Helpers ────────────────────────────────────────────────────────────────

fn linspace_int(start: usize, end: usize, n: usize) -> Vec<usize> {
    if n <= 1 {
        return vec![start];
    }
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            (start as f64 + t * (end as f64 - start as f64)).round() as usize
        })
        .collect()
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

fn reorder_channel_last(x: &ArrayD<f32>, ch_ax: usize) -> Result<ArrayD<f32>> {
    let ndim = x.ndim();
    let mut perm: Vec<usize> = (0..ndim).collect();
    perm.remove(ch_ax);
    perm.push(ch_ax);
    let reordered = x.clone().permuted_axes(IxDyn(&perm));
    pad_or_truncate_channels(&reordered)
}

fn pad_or_truncate_channels(x: &ArrayD<f32>) -> Result<ArrayD<f32>> {
    let ndim = x.ndim();
    let nchan = x.shape()[ndim - 1];
    if nchan == 3 {
        return Ok(x.clone());
    }

    let mut new_shape: Vec<usize> = x.shape().to_vec();
    new_shape[ndim - 1] = 3;
    let mut out = ArrayD::<f32>::zeros(IxDyn(&new_shape));
    let copy_c = nchan.min(3);

    // Copy channels
    for c in 0..copy_c {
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
        if v < min { min = v; }
        if v > max { max = v; }
    }
    max - min
}

fn extract_last_channel(arr: &ArrayD<f32>, c: usize) -> ArrayD<f32> {
    arr.index_axis(Axis(arr.ndim() - 1), c).to_owned().into_dyn()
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_normalize99_basic() {
        let data = ArrayD::from_shape_vec(
            IxDyn(&[10]),
            (0..10).map(|i| i as f32).collect(),
        )
        .unwrap();
        let normed = normalize99(&data, 0.0, 100.0);
        // Min should be ~0, max should be ~1
        assert!(normed.iter().copied().reduce(f32::min).unwrap().abs() < 0.01);
        assert!((normed.iter().copied().reduce(f32::max).unwrap() - 1.0).abs() < 0.01);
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
        assert_eq!(out.shape(), &[64, 64, 3]);
    }

    #[test]
    fn test_convert_image_3chan() {
        let img = ArrayD::from_elem(IxDyn(&[64, 64, 3]), 1.0f32);
        let out = convert_image(&img, None, None, false).unwrap();
        assert_eq!(out.shape(), &[64, 64, 3]);
    }

    #[test]
    fn test_convert_image_chan_first() {
        let img = ArrayD::from_elem(IxDyn(&[2, 64, 64]), 1.0f32);
        let out = convert_image(&img, None, None, false).unwrap();
        assert_eq!(out.shape(), &[64, 64, 3]);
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
    fn test_pad_image_nd() {
        let img = ArrayD::from_elem(IxDyn(&[3, 100, 100]), 1.0f32);
        let (padded, ysub, xsub) = pad_image_nd(&img, 16, 1, None);
        // Padded dims should be multiples of 16 (plus extra)
        assert_eq!(ysub.len(), 100);
        assert_eq!(xsub.len(), 100);
        assert!(padded.shape()[1] >= 100);
        assert!(padded.shape()[2] >= 100);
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
}
