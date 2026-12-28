//! Plot helpers matching `cellpose/plot.py` data transformations.

use std::path::Path;

use image::{ImageBuffer, Rgb};
use ndarray::{s, Array1, Array2, Array3, ArrayD, Axis, IxDyn};
use rand::Rng;

use crate::error::{CellposeError, Result};
use crate::{transforms, utils};

/// Rust return value for Python `plot.show_segmentation`.
///
/// Python mutates a matplotlib figure and optionally writes three panel images.
/// Rust returns the same panel data explicitly.
#[derive(Clone, Debug)]
pub struct ShowSegmentationPanels {
    pub original_image: Array3<u8>,
    pub predicted_outlines: Array3<u8>,
    pub predicted_masks: Array3<u8>,
    pub predicted_cell_pose: Array3<u8>,
}

/// Rust snake_case equivalent of Python `plot.dx_to_circ`.
pub fn dx_to_circ(d_p: &Array3<f32>) -> Array3<u8> {
    let (n_comp, ly, lx) = d_p.dim();
    let mut mag = ArrayD::<f32>::zeros(IxDyn(&[ly, lx]));
    for y in 0..ly {
        for x in 0..lx {
            mag[IxDyn(&[y, x])] = (0..n_comp)
                .map(|c| {
                    let v = d_p[[c, y, x]];
                    v * v
                })
                .sum::<f32>()
                .sqrt();
        }
    }
    let mag = transforms::normalize99_downsample(&mag, 1.0, 99.0, true)
        .mapv(|v| (255.0 * v.clamp(0.0, 1.0)) / 2.0);
    let mut rgb = Array3::<u8>::zeros((ly, lx, 3));
    for y in 0..ly {
        for x in 0..lx {
            let angle = d_p[[1, y, x]].atan2(d_p[[0, y, x]]) + std::f32::consts::PI;
            for c in 0..3 {
                let phase = angle + (c as f32) * 2.0 * std::f32::consts::PI / 3.0;
                rgb[[y, x, c]] =
                    (mag[IxDyn(&[y, x])] * (phase.cos() + 1.0)).clamp(0.0, 255.0) as u8;
            }
        }
    }
    rgb
}

/// Rust snake_case equivalent of Python `plot.show_segmentation`.
///
/// Python draws into a matplotlib figure. This returns the four panel images in
/// order and, when `file_name` is provided, writes the same sidecar files:
/// `_overlay.jpg`, `_outlines.jpg`, and `_flows.jpg`.
pub fn show_segmentation(
    img: &ArrayD<f32>,
    maski: &Array2<i32>,
    flowi: &ArrayD<f32>,
    channels: &[usize],
    file_name: Option<&Path>,
) -> Result<ShowSegmentationPanels> {
    let original_image = show_segmentation_image(img, channels)?;
    let (img_ly, img_lx, _) = original_image.dim();
    if maski.dim() != (img_ly, img_lx) {
        return Err(CellposeError::Shape(format!(
            "mask shape {:?} does not match image shape {:?}",
            maski.dim(),
            (img_ly, img_lx)
        )));
    }
    let outlines = utils::masks_to_outlines(maski);
    let mut predicted_outlines = original_image.clone();
    let (ly, lx) = outlines.dim();
    for y in 0..ly {
        for x in 0..lx {
            if outlines[[y, x]] {
                predicted_outlines[[y, x, 0]] = 255;
                predicted_outlines[[y, x, 1]] = 0;
                predicted_outlines[[y, x, 2]] = 0;
            }
        }
    }
    let predicted_masks = mask_overlay(&original_image.mapv(|v| v as f32).into_dyn(), maski, None);
    let predicted_cell_pose = flow_to_rgb(flowi)?;

    if let Some(file_name) = file_name {
        save_rgb_image(&sidecar_path(file_name, "_overlay.jpg"), &predicted_masks)?;
        save_rgb_image(
            &sidecar_path(file_name, "_outlines.jpg"),
            &predicted_outlines,
        )?;
        save_rgb_image(&sidecar_path(file_name, "_flows.jpg"), &predicted_cell_pose)?;
    }

    Ok(ShowSegmentationPanels {
        original_image,
        predicted_outlines,
        predicted_masks,
        predicted_cell_pose,
    })
}

/// Rust snake_case equivalent of Python `plot.image_to_rgb`.
pub fn image_to_rgb(img0: &ArrayD<f32>, channels: &[usize]) -> Result<Array3<u8>> {
    let mut img = img0.clone();
    if img.ndim() < 3 {
        let shape = img.shape().to_vec();
        if shape.len() != 2 {
            return Err(CellposeError::Shape(format!(
                "image_to_rgb expects a 2D or 3D image, got {:?}",
                shape
            )));
        }
        img = img.insert_axis(Axis(2));
    } else if img.ndim() == 3 && img.shape()[0] < 5 {
        let shape = img.shape().to_vec();
        let mut moved = ArrayD::<f32>::zeros(IxDyn(&[shape[1], shape[2], shape[0]]));
        for c in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    moved[IxDyn(&[y, x, c])] = img[IxDyn(&[c, y, x])];
                }
            }
        }
        img = moved;
    }
    if img.ndim() != 3 {
        return Err(CellposeError::Shape(format!(
            "image_to_rgb expects a 2D or 3D image, got {:?}",
            img.shape()
        )));
    }

    let channel0 = python_channel_arg(channels, 0)?;
    if channel0 == 0 {
        let shape = img.shape().to_vec();
        let mut mean = ArrayD::<f32>::zeros(IxDyn(&[shape[0], shape[1], 1]));
        for y in 0..shape[0] {
            for x in 0..shape[1] {
                mean[IxDyn(&[y, x, 0])] =
                    (0..shape[2]).map(|c| img[IxDyn(&[y, x, c])]).sum::<f32>() / shape[2] as f32;
            }
        }
        img = mean;
    }

    let shape = img.shape().to_vec();
    let (ly, lx, nc) = (shape[0], shape[1], shape[2]);
    let mut norm = img.clone();
    for c in 0..nc {
        let channel = img.slice(s![.., .., c]).to_owned().into_dyn();
        let (min_value, max_value) = channel
            .iter()
            .copied()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        if max_value > min_value {
            let normed = transforms::normalize99(&channel, 1.0, 99.0).mapv(|v| v.clamp(0.0, 1.0));
            for y in 0..ly {
                for x in 0..lx {
                    norm[IxDyn(&[y, x, c])] = normed[IxDyn(&[y, x])];
                }
            }
        }
    }
    norm.mapv_inplace(|v| v * 255.0);

    let mut rgb = Array3::<u8>::zeros((ly, lx, 3));
    if nc == 1 {
        for y in 0..ly {
            for x in 0..lx {
                let v = numpy_float_to_u8(norm[IxDyn(&[y, x, 0])]);
                for c in 0..3 {
                    rgb[[y, x, c]] = v;
                }
            }
        }
    } else {
        let ch0 = python_rgb_channel_index(channel0, "channels[0]")?;
        let ch1 = python_channel_arg(channels, 1)?;
        let ch1_index = if ch1 > 0 {
            Some(python_rgb_channel_index(ch1, "channels[1]")?)
        } else {
            None
        };
        for y in 0..ly {
            for x in 0..lx {
                rgb[[y, x, ch0]] = numpy_float_to_u8(norm[IxDyn(&[y, x, 0])]);
                if let Some(ch1_index) = ch1_index {
                    if nc > 1 {
                        rgb[[y, x, ch1_index]] = numpy_float_to_u8(norm[IxDyn(&[y, x, 1])]);
                    }
                }
            }
        }
    }
    Ok(rgb)
}

/// Rust snake_case equivalent of Python `plot.mask_rgb`.
pub fn mask_rgb(masks: &Array2<i32>, colors: Option<&Array2<f32>>) -> Array3<u8> {
    let (ly, lx) = masks.dim();
    let max_label = masks.iter().copied().max().unwrap_or(0).max(0) as usize;
    let colors_hsv = colors.map(colors_to_hsv);
    let mut rng = rand::rng();
    let mut hsv = Array3::<f32>::zeros((ly, lx, 3));
    hsv.slice_mut(s![.., .., 2]).fill(1.0);
    for n in 0..max_label {
        let hue = colors_hsv
            .as_ref()
            .and_then(|c| c.get([n, 0]).copied())
            .unwrap_or_else(|| rng.random::<f32>());
        let sat = rng.random::<f32>() * 0.5 + 0.5;
        let val = rng.random::<f32>() * 0.5 + 0.5;
        for y in 0..ly {
            for x in 0..lx {
                if masks[[y, x]] == n as i32 + 1 {
                    hsv[[y, x, 0]] = hue;
                    hsv[[y, x, 1]] = sat;
                    hsv[[y, x, 2]] = val;
                }
            }
        }
    }
    utils::hsv_to_rgb(&hsv).mapv(|v| (v * 255.0).clamp(0.0, 255.0) as u8)
}

/// Rust snake_case equivalent of Python `plot.mask_overlay`.
///
/// Labels without a row in `colors` get a random hue.
///
/// # Panics
/// Panics if `masks` is larger than the image.
pub fn mask_overlay(
    img: &ArrayD<f32>,
    masks: &Array2<i32>,
    colors: Option<&Array2<f32>>,
) -> Array3<u8> {
    let colors_hsv = colors.map(colors_to_hsv);
    let max_label = masks.iter().copied().max().unwrap_or(0).max(0) as usize;
    let gray = image_to_gray(img);
    let (ly, lx) = gray.dim();
    let mut hsv = Array3::<f32>::zeros((ly, lx, 3));
    let max_img = gray.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for y in 0..ly {
        for x in 0..lx {
            let base = if max_img > 1.0 {
                gray[[y, x]] / 255.0
            } else {
                gray[[y, x]]
            };
            hsv[[y, x, 2]] = (base * 1.5).clamp(0.0, 1.0);
        }
    }
    let mut hues: Vec<f32> = (0..max_label)
        .map(|i| i as f32 / max_label.max(1) as f32)
        .collect();
    shuffle(&mut hues);
    let (mask_ly, mask_lx) = masks.dim();
    for n in 0..max_label {
        for y in 0..mask_ly {
            for x in 0..mask_lx {
                if masks[[y, x]] == n as i32 + 1 {
                    hsv[[y, x, 0]] = colors_hsv
                        .as_ref()
                        .and_then(|c| c.get([n, 0]).copied())
                        .unwrap_or(hues[n]);
                    hsv[[y, x, 1]] = 1.0;
                }
            }
        }
    }
    utils::hsv_to_rgb(&hsv).mapv(|v| (v * 255.0).clamp(0.0, 255.0) as u8)
}

/// Rust snake_case equivalent of Python `plot.interesting_patch`.
pub fn interesting_patch(mask: &Array2<i32>, bsize: usize) -> (Array1<usize>, Array1<usize>) {
    let (ly, lx) = mask.dim();
    let filtered = gaussian_filter_reflect_mask(mask, bsize as f32 / 2.0);
    let mut best = (0usize, 0usize, f32::NEG_INFINITY);
    for y in 0..ly {
        for x in 0..lx {
            let score = filtered[[y, x]];
            if score > best.2 {
                best = (y, x, score);
            }
        }
    }
    let half = bsize / 2;
    let ycent = half.max(best.0.min(ly.saturating_sub(half)));
    let xcent = half.max(best.1.min(lx.saturating_sub(half)));
    let ys = (ycent.saturating_sub(half)..ycent + half).collect::<Array1<_>>();
    let xs = (xcent.saturating_sub(half)..xcent + half).collect::<Array1<_>>();
    (ys, xs)
}

/// Rust snake_case equivalent of Python `plot.disk`.
pub fn disk(med: (f32, f32), r: f32, ly: usize, lx: usize) -> (Vec<usize>, Vec<usize>) {
    let mut ys = Vec::new();
    let mut xs = Vec::new();
    for y in 0..ly {
        for x in 0..lx {
            let dy = y as f32 - med.0;
            let dx = x as f32 - med.1;
            if (dy * dy + dx * dx).sqrt() <= r {
                ys.push(y);
                xs.push(x);
            }
        }
    }
    (ys, xs)
}

/// Rust snake_case equivalent of Python `plot.outline_view`.
pub fn outline_view(
    img0: &ArrayD<f32>,
    maski: &Array2<i32>,
    color: [f32; 3],
    mode: &str,
) -> Result<Array3<f32>> {
    let (ly, lx) = maski.dim();
    let mut img = if img0.ndim() == 2 {
        let shape = img0.shape();
        let mut out = Array3::<f32>::zeros((shape[0], shape[1], 3));
        for y in 0..shape[0] {
            for x in 0..shape[1] {
                for c in 0..3 {
                    out[[y, x, c]] = img0[IxDyn(&[y, x])];
                }
            }
        }
        out
    } else if img0.ndim() == 3 {
        let shape = img0.shape();
        if shape[2] != 3 {
            return Err(CellposeError::Shape(format!(
                "outline_view expects RGB image last axis to have length 3, got {:?}",
                shape
            )));
        }
        let mut out = Array3::<f32>::zeros((shape[0], shape[1], shape[2]));
        for y in 0..shape[0] {
            for x in 0..shape[1] {
                for c in 0..shape[2] {
                    out[[y, x, c]] = img0[IxDyn(&[y, x, c])];
                }
            }
        }
        out
    } else {
        return Err(CellposeError::Shape(
            "img0 not right size (must have ndim 2 or 3)".into(),
        ));
    };
    let outlines = outline_boundaries(maski, mode)?;
    let (img_ly, img_lx, _) = img.dim();
    for y in 0..ly {
        for x in 0..lx {
            if outlines[[y, x]] {
                if y >= img_ly || x >= img_lx {
                    return Err(CellposeError::Shape(format!(
                        "outline index ({y}, {x}) is out of bounds for image shape {:?}",
                        img.dim()
                    )));
                }
                for c in 0..3 {
                    img[[y, x, c]] = color[c];
                }
            }
        }
    }
    Ok(img)
}

fn python_channel_arg(channels: &[usize], index: usize) -> Result<usize> {
    channels.get(index).copied().ok_or_else(|| {
        CellposeError::Shape(format!(
            "channels[{index}] is required to match Python image_to_rgb channel indexing"
        ))
    })
}

fn python_rgb_channel_index(channel: usize, name: &str) -> Result<usize> {
    if (1..=3).contains(&channel) {
        Ok(channel - 1)
    } else {
        Err(CellposeError::Shape(format!(
            "{name} must be in 1..=3 for RGB channel mapping, got {channel}"
        )))
    }
}

fn numpy_float_to_u8(value: f32) -> u8 {
    if value.is_nan() {
        return 0;
    }
    let truncated = value.trunc() as i64;
    truncated.rem_euclid(256) as u8
}

fn outline_boundaries(masks: &Array2<i32>, mode: &str) -> Result<Array2<bool>> {
    match mode {
        "inner" => Ok(inner_boundaries(masks)),
        "outer" => Ok(outer_boundaries(masks)),
        "thick" => Ok(thick_boundaries(masks)),
        "subpixel" => Err(CellposeError::Shape(
            "outline_view mode \"subpixel\" produces an expanded boundary image in Python skimage"
                .into(),
        )),
        _ => Err(CellposeError::Image(format!(
            "outline_view mode {mode:?} is not one of 'thick', 'inner', 'outer', or 'subpixel'"
        ))),
    }
}

fn thick_boundaries(masks: &Array2<i32>) -> Array2<bool> {
    let (ly, lx) = masks.dim();
    let mut out = Array2::<bool>::default((ly, lx));
    for y in 0..ly {
        for x in 0..lx {
            let label = masks[[y, x]];
            out[[y, x]] = boundary_neighbors(y, x, ly, lx).any(|(yy, xx)| masks[[yy, xx]] != label);
        }
    }
    out
}

fn inner_boundaries(masks: &Array2<i32>) -> Array2<bool> {
    let thick = thick_boundaries(masks);
    let (ly, lx) = masks.dim();
    let mut out = Array2::<bool>::default((ly, lx));
    for y in 0..ly {
        for x in 0..lx {
            out[[y, x]] = masks[[y, x]] != 0 && thick[[y, x]];
        }
    }
    out
}

fn outer_boundaries(masks: &Array2<i32>) -> Array2<bool> {
    let thick = thick_boundaries(masks);
    let (ly, lx) = masks.dim();
    let mut out = Array2::<bool>::default((ly, lx));
    for y in 0..ly {
        for x in 0..lx {
            let label = masks[[y, x]];
            // Like skimage, touching objects are found with full connectivity.
            out[[y, x]] = thick[[y, x]]
                && (label == 0
                    || (y.saturating_sub(1)..(y + 2).min(ly)).any(|yy| {
                        (x.saturating_sub(1)..(x + 2).min(lx)).any(|xx| {
                            let neighbor = masks[[yy, xx]];
                            neighbor != 0 && neighbor != label
                        })
                    }));
        }
    }
    out
}

fn boundary_neighbors(
    y: usize,
    x: usize,
    ly: usize,
    lx: usize,
) -> impl Iterator<Item = (usize, usize)> {
    [
        y.checked_sub(1).map(|yy| (yy, x)),
        (y + 1 < ly).then_some((y + 1, x)),
        x.checked_sub(1).map(|xx| (y, xx)),
        (x + 1 < lx).then_some((y, x + 1)),
    ]
    .into_iter()
    .flatten()
}

fn colors_to_hsv(colors: &Array2<f32>) -> Array2<f32> {
    let mut rgb = colors.to_owned();
    if rgb.iter().copied().fold(f32::NEG_INFINITY, f32::max) > 1.0 {
        rgb.mapv_inplace(|v| v / 255.0);
    }
    let mut rgb3 = Array3::<f32>::zeros((colors.dim().0, 1, 3));
    for n in 0..colors.dim().0 {
        for c in 0..3 {
            rgb3[[n, 0, c]] = rgb[[n, c]];
        }
    }
    let hsv3 = utils::rgb_to_hsv(&rgb3);
    let mut hsv = Array2::<f32>::zeros((colors.dim().0, 3));
    for n in 0..colors.dim().0 {
        for c in 0..3 {
            hsv[[n, c]] = hsv3[[n, 0, c]];
        }
    }
    hsv
}

fn gaussian_filter_reflect_mask(mask: &Array2<i32>, sigma: f32) -> Array2<f32> {
    let (ly, lx) = mask.dim();
    if sigma <= 0.0 {
        return mask.mapv(|v| if v > 0 { 1.0 } else { 0.0 });
    }
    let radius = (4.0 * sigma + 0.5).floor() as isize;
    let mut kernel = Vec::with_capacity((radius * 2 + 1) as usize);
    let mut sum = 0.0;
    for offset in -radius..=radius {
        let value = (-(offset as f32 * offset as f32) / (2.0 * sigma * sigma)).exp();
        kernel.push(value);
        sum += value;
    }
    for value in &mut kernel {
        *value /= sum;
    }

    let mut tmp = Array2::<f32>::zeros((ly, lx));
    for y in 0..ly {
        for x in 0..lx {
            let mut value = 0.0;
            for (k, &weight) in kernel.iter().enumerate() {
                let offset = k as isize - radius;
                let yy = reflect_index(y as isize + offset, ly);
                value += weight * if mask[[yy, x]] > 0 { 1.0 } else { 0.0 };
            }
            tmp[[y, x]] = value;
        }
    }

    let mut out = Array2::<f32>::zeros((ly, lx));
    for y in 0..ly {
        for x in 0..lx {
            let mut value = 0.0;
            for (k, &weight) in kernel.iter().enumerate() {
                let offset = k as isize - radius;
                let xx = reflect_index(x as isize + offset, lx);
                value += weight * tmp[[y, xx]];
            }
            out[[y, x]] = value;
        }
    }
    out
}

fn reflect_index(mut index: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let len = len as isize;
    while index < 0 || index >= len {
        if index < 0 {
            index = -index - 1;
        } else {
            index = 2 * len - index - 1;
        }
    }
    index as usize
}

fn image_to_gray(img: &ArrayD<f32>) -> Array2<f32> {
    let ly = img.shape()[0];
    let lx = img.shape()[1];
    let mut out = Array2::<f32>::zeros((ly, lx));
    if img.ndim() > 2 {
        let nc = img.shape()[2];
        for y in 0..ly {
            for x in 0..lx {
                out[[y, x]] = (0..nc).map(|c| img[IxDyn(&[y, x, c])]).sum::<f32>() / nc as f32;
            }
        }
    } else {
        for y in 0..ly {
            for x in 0..lx {
                out[[y, x]] = img[IxDyn(&[y, x])];
            }
        }
    }
    out
}

fn show_segmentation_image(img: &ArrayD<f32>, channels: &[usize]) -> Result<Array3<u8>> {
    let mut img0 = img.clone();
    if img0.ndim() == 3 && img0.shape()[0] < 4 {
        let shape = img0.shape().to_vec();
        let mut moved = ArrayD::<f32>::zeros(IxDyn(&[shape[1], shape[2], shape[0]]));
        for c in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    moved[IxDyn(&[y, x, c])] = img0[IxDyn(&[c, y, x])];
                }
            }
        }
        img0 = moved;
    }

    if img0.ndim() < 3 || img0.shape()[img0.ndim() - 1] < 3 {
        return image_to_rgb(&img0, channels);
    }
    if img0.ndim() != 3 {
        return Err(CellposeError::Shape(format!(
            "show_segmentation expects a 2D or 3D image, got {:?}",
            img0.shape()
        )));
    }

    let shape = img0.shape().to_vec();
    let max_val = img0.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut rgb = Array3::<u8>::zeros((shape[0], shape[1], 3));
    for y in 0..shape[0] {
        for x in 0..shape[1] {
            for c in 0..3 {
                let v = img0[IxDyn(&[y, x, c])];
                rgb[[y, x, c]] = if max_val <= 50.0 {
                    (v.clamp(0.0, 1.0) * 255.0).clamp(0.0, 255.0) as u8
                } else {
                    v.clamp(0.0, 255.0) as u8
                };
            }
        }
    }
    Ok(rgb)
}

fn flow_to_rgb(flowi: &ArrayD<f32>) -> Result<Array3<u8>> {
    if flowi.ndim() != 3 || !matches!(flowi.shape()[2], 3 | 4) {
        return Err(CellposeError::Shape(format!(
            "show_segmentation expects flowi to be channel-last RGB-like, got {:?}",
            flowi.shape()
        )));
    }
    let shape = flowi.shape().to_vec();
    let mut rgb = Array3::<u8>::zeros((shape[0], shape[1], 3));
    for y in 0..shape[0] {
        for x in 0..shape[1] {
            for c in 0..3 {
                rgb[[y, x, c]] = flowi[IxDyn(&[y, x, c])].clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(rgb)
}

fn save_rgb_image(path: &Path, image: &Array3<u8>) -> Result<()> {
    let (ly, lx, _) = image.dim();
    let mut buffer = ImageBuffer::<Rgb<u8>, Vec<u8>>::new(lx as u32, ly as u32);
    for y in 0..ly {
        for x in 0..lx {
            buffer.put_pixel(
                x as u32,
                y as u32,
                Rgb([image[[y, x, 0]], image[[y, x, 1]], image[[y, x, 2]]]),
            );
        }
    }
    buffer.save(path).map_err(CellposeError::from)
}

fn sidecar_path(file_name: &Path, suffix: &str) -> std::path::PathBuf {
    let base = file_name.with_extension("");
    let stem = base.file_name().and_then(|s| s.to_str()).unwrap_or("image");
    base.with_file_name(format!("{stem}{suffix}"))
}

fn shuffle<T>(values: &mut [T]) {
    let mut rng = rand::rng();
    for i in (1..values.len()).rev() {
        let j = rng.random_range(0..=i);
        values.swap(i, j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, IxDyn};

    #[test]
    fn test_dx_to_circ_returns_python_shape() {
        let mut d_p = Array3::<f32>::zeros((2, 3, 4));
        d_p[[0, 1, 1]] = 1.0;
        d_p[[1, 1, 1]] = 1.0;
        let rgb = dx_to_circ(&d_p);
        assert_eq!(rgb.dim(), (3, 4, 3));
    }

    #[test]
    fn test_dx_to_circ_matches_python_cardinal_direction() {
        let mut d_p = Array3::<f32>::zeros((2, 2, 2));
        d_p[[0, 0, 0]] = 1.0;
        d_p[[1, 0, 0]] = 0.0;
        d_p[[0, 0, 1]] = 2.0;
        d_p[[1, 0, 1]] = 0.0;
        let rgb = dx_to_circ(&d_p);
        assert_eq!(rgb[[0, 1, 0]], 0);
        assert!(rgb[[0, 1, 1]] > 90);
        assert!(rgb[[0, 1, 2]] > 90);
    }

    #[test]
    fn test_dx_to_circ_uses_all_components_for_magnitude_like_python() {
        let mut two_comp = Array3::<f32>::zeros((2, 3, 3));
        let mut three_comp = Array3::<f32>::zeros((3, 3, 3));
        two_comp[[0, 0, 0]] = 1.0;
        two_comp[[0, 1, 1]] = 2.0;
        three_comp[[0, 0, 0]] = 1.0;
        three_comp[[0, 1, 1]] = 2.0;
        three_comp[[2, 0, 0]] = 10.0;

        let rgb_two = dx_to_circ(&two_comp);
        let rgb_three = dx_to_circ(&three_comp);

        assert!(rgb_three[[0, 0, 1]] > rgb_two[[0, 0, 1]]);
        assert!(rgb_three[[0, 0, 2]] > rgb_two[[0, 0, 2]]);
    }

    #[test]
    fn test_dx_to_circ_uses_downsample_enabled_normalization_path() {
        let data =
            ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert_eq!(
            transforms::normalize99_downsample(&data, 1.0, 99.0, true),
            transforms::normalize99(&data, 1.0, 99.0)
        );
    }

    #[test]
    fn test_image_to_rgb_constant_grayscale_scales_like_python() {
        let image = ArrayD::from_elem(IxDyn(&[2, 2]), 1.0f32);
        let rgb = image_to_rgb(&image, &[0, 0]).unwrap();
        assert!(rgb.iter().all(|&v| v == 255));
    }

    #[test]
    fn test_image_to_rgb_constant_out_of_range_wraps_like_numpy_uint8() {
        let image = ArrayD::from_elem(IxDyn(&[6, 6]), 5.0f32);
        let rgb = image_to_rgb(&image, &[0, 0]).unwrap();
        assert!(rgb.iter().all(|&v| v == 251));
    }

    #[test]
    fn test_image_to_rgb_maps_channels_like_python() {
        let mut image = ArrayD::from_elem(IxDyn(&[2, 4, 4]), 0.0f32);
        for y in 0..4 {
            for x in 0..4 {
                image[IxDyn(&[0, y, x])] = y as f32;
                image[IxDyn(&[1, y, x])] = x as f32;
            }
        }

        let rgb = image_to_rgb(&image, &[2, 3]).unwrap();

        assert_eq!(rgb.dim(), (4, 4, 3));
        assert_eq!(rgb[[0, 0, 0]], 0);
        assert!(rgb[[3, 0, 1]] > 200);
        assert!(rgb[[0, 3, 2]] > 200);
    }

    #[test]
    fn test_image_to_rgb_rejects_invalid_rgb_channel_like_python_index_error() {
        let image = ArrayD::from_elem(IxDyn(&[2, 4, 4]), 1.0f32);
        let err = image_to_rgb(&image, &[4, 0]).unwrap_err();
        assert!(err.to_string().contains("channels[0]"));
    }

    #[test]
    fn test_image_to_rgb_requires_second_channel_when_python_would_index_it() {
        let image = ArrayD::from_elem(IxDyn(&[2, 4, 4]), 1.0f32);
        let err = image_to_rgb(&image, &[1]).unwrap_err();
        assert!(err.to_string().contains("channels[1]"));
    }

    #[test]
    fn test_show_segmentation_returns_python_panels_and_sidecars() {
        let dir = std::env::temp_dir().join(format!(
            "cellpose_rs_show_segmentation_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file_name = dir.join("img.tif");
        let image = ArrayD::from_elem(IxDyn(&[6, 6]), 1.0f32);
        let masks = array![
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 0, 0],
            [0, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0]
        ];
        let flow = ArrayD::from_elem(IxDyn(&[6, 6, 3]), 1.0f32);

        let panels = show_segmentation(&image, &masks, &flow, &[0, 0], Some(&file_name)).unwrap();

        assert_eq!(panels.original_image.dim(), (6, 6, 3));
        assert_eq!(panels.predicted_outlines.dim(), (6, 6, 3));
        assert_eq!(panels.predicted_masks.dim(), (6, 6, 3));
        assert_eq!(panels.predicted_cell_pose.dim(), (6, 6, 3));
        assert_eq!(panels.predicted_outlines[[1, 1, 0]], 255);
        assert_eq!(panels.predicted_outlines[[1, 1, 1]], 0);
        assert!(dir.join("img_overlay.jpg").exists());
        assert!(dir.join("img_outlines.jpg").exists());
        assert!(dir.join("img_flows.jpg").exists());
    }

    #[test]
    fn test_show_segmentation_uses_flow_panel_values_without_normalizing() {
        let image = ArrayD::from_elem(IxDyn(&[6, 6]), 1.0f32);
        let mut masks = Array2::<i32>::zeros((6, 6));
        masks[[5, 5]] = 1;
        let mut flow = ArrayD::from_elem(IxDyn(&[6, 6, 3]), 0.0f32);
        flow[IxDyn(&[0, 0, 0])] = 0.5;
        flow[IxDyn(&[0, 0, 1])] = 1.0;
        flow[IxDyn(&[0, 0, 2])] = 2.0;
        flow[IxDyn(&[5, 5, 0])] = 70.0;
        flow[IxDyn(&[5, 5, 1])] = 80.0;
        flow[IxDyn(&[5, 5, 2])] = 90.0;

        let panels = show_segmentation(&image, &masks, &flow, &[0, 0], None).unwrap();

        assert_eq!(panels.predicted_cell_pose[[0, 0, 0]], 0);
        assert_eq!(panels.predicted_cell_pose[[0, 0, 1]], 1);
        assert_eq!(panels.predicted_cell_pose[[0, 0, 2]], 2);
        assert_eq!(panels.predicted_cell_pose[[5, 5, 0]], 70);
        assert_eq!(panels.predicted_cell_pose[[5, 5, 1]], 80);
        assert_eq!(panels.predicted_cell_pose[[5, 5, 2]], 90);
    }

    #[test]
    fn test_show_segmentation_rejects_channel_first_flow_like_python_imshow() {
        let image = ArrayD::from_elem(IxDyn(&[6, 6]), 1.0f32);
        let masks = Array2::<i32>::zeros((6, 6));
        let flow = ArrayD::from_elem(IxDyn(&[3, 6, 6]), 1.0f32);

        let err = show_segmentation(&image, &masks, &flow, &[0, 0], None).unwrap_err();

        assert!(err.to_string().contains("channel-last"));
    }

    #[test]
    fn test_mask_overlay_uses_python_hue_range_without_terminal_one() {
        let image = ArrayD::from_elem(IxDyn(&[2, 2]), 1.0f32);
        let masks = array![[1, 2], [3, 4]];
        for _ in 0..128 {
            let overlay = mask_overlay(&image, &masks, None);
            for y in 0..2 {
                for x in 0..2 {
                    assert!(
                        overlay[[y, x, 0]] > 0 || overlay[[y, x, 1]] > 0,
                        "terminal hue 1.0 produced pure red at ({y}, {x})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_mask_overlay_converts_channel_last_image_to_grayscale_like_python() {
        let mut image = ArrayD::zeros(IxDyn(&[1, 2, 3]));
        image[IxDyn(&[0, 0, 0])] = 255.0;
        image[IxDyn(&[0, 0, 1])] = 0.0;
        image[IxDyn(&[0, 0, 2])] = 0.0;
        image[IxDyn(&[0, 1, 0])] = 0.0;
        image[IxDyn(&[0, 1, 1])] = 0.0;
        image[IxDyn(&[0, 1, 2])] = 0.0;
        let masks = array![[0, 1]];
        let colors = array![[255.0, 0.0, 0.0]];

        let overlay = mask_overlay(&image, &masks, Some(&colors));

        assert_eq!(overlay.dim(), (1, 2, 3));
        assert!(overlay[[0, 0, 0]] > 120);
        assert_eq!(overlay[[0, 0, 0]], overlay[[0, 0, 1]]);
        assert_eq!(overlay[[0, 0, 1]], overlay[[0, 0, 2]]);
        assert_eq!(overlay[[0, 1, 0]], 0);
        assert_eq!(overlay[[0, 1, 1]], 0);
        assert_eq!(overlay[[0, 1, 2]], 0);
    }

    #[test]
    fn test_mask_overlay_output_shape_follows_image_like_python() {
        let image = ArrayD::from_elem(IxDyn(&[2, 3]), 0.0f32);
        let masks = Array2::<i32>::zeros((1, 2));

        let overlay = mask_overlay(&image, &masks, None);

        assert_eq!(overlay.dim(), (2, 3, 3));
    }

    #[test]
    fn test_mask_rgb_normalizes_255_colors_like_python() {
        let masks = array![[0, 1]];
        let colors = array![[255.0, 0.0, 0.0]];

        let rgb = mask_rgb(&masks, Some(&colors));

        assert_eq!(rgb.dim(), (1, 2, 3));
        assert_eq!(rgb[[0, 0, 0]], 255);
        assert_eq!(rgb[[0, 0, 1]], 255);
        assert_eq!(rgb[[0, 0, 2]], 255);
        assert!(rgb[[0, 1, 0]] > 0);
        assert!(rgb[[0, 1, 0]] >= rgb[[0, 1, 1]]);
        assert_eq!(rgb[[0, 1, 1]], rgb[[0, 1, 2]]);
    }

    #[test]
    fn test_disk_matches_center_radius() {
        let (ys, xs) = disk((1.0, 1.0), 1.0, 3, 3);
        assert_eq!(ys, vec![0, 1, 1, 1, 2]);
        assert_eq!(xs, vec![1, 0, 1, 2, 1]);
    }

    #[test]
    fn test_interesting_patch_uses_scipy_reflect_gaussian_filter() {
        let mut mask = Array2::<i32>::zeros((10, 10));
        mask[[0, 5]] = 1;
        mask[[5, 5]] = 1;

        let (ys, xs) = interesting_patch(&mask, 8);

        assert_eq!(ys.to_vec(), vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(xs.to_vec(), vec![2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn test_outline_view_marks_mask_outline() {
        let image = ArrayD::from_elem(IxDyn(&[4, 4]), 0.0f32);
        let masks = array![[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]];
        let out = outline_view(&image, &masks, [1.0, 0.0, 0.0], "inner").unwrap();
        assert_eq!(out[[1, 1, 0]], 1.0);
    }

    #[test]
    fn test_outline_view_outer_mode_marks_background_side() {
        let image = ArrayD::from_elem(IxDyn(&[4, 4]), 0.0f32);
        let masks = array![[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]];
        let out = outline_view(&image, &masks, [1.0, 0.0, 0.0], "outer").unwrap();
        assert_eq!(out[[0, 1, 0]], 1.0);
        assert_eq!(out[[1, 1, 0]], 0.0);
    }

    #[test]
    fn test_outline_view_thick_mode_marks_both_sides() {
        let image = ArrayD::from_elem(IxDyn(&[4, 4]), 0.0f32);
        let masks = array![[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]];
        let out = outline_view(&image, &masks, [1.0, 0.0, 0.0], "thick").unwrap();
        assert_eq!(out[[0, 1, 0]], 1.0);
        assert_eq!(out[[1, 1, 0]], 1.0);
    }

    #[test]
    fn test_outline_view_uses_python_find_boundaries_face_connectivity() {
        let image = ArrayD::from_elem(IxDyn(&[3, 3]), 0.0f32);
        let masks = array![[1, 1, 1], [1, 1, 1], [1, 1, 2]];

        let out = outline_view(&image, &masks, [1.0, 0.0, 0.0], "thick").unwrap();

        assert_eq!(out[[1, 1, 0]], 0.0);
        assert_eq!(out[[2, 1, 0]], 1.0);
        assert_eq!(out[[1, 2, 0]], 1.0);
    }

    #[test]
    fn test_outline_view_allows_smaller_mask_than_image_like_python_indexing() {
        let image = ArrayD::from_elem(IxDyn(&[4, 4]), 0.0f32);
        let masks = array![[1, 0], [0, 0]];

        let out = outline_view(&image, &masks, [1.0, 0.0, 0.0], "inner").unwrap();

        assert_eq!(out.dim(), (4, 4, 3));
        assert_eq!(out[[0, 0, 0]], 1.0);
        assert_eq!(out[[3, 3, 0]], 0.0);
    }

    #[test]
    fn test_outline_view_rejects_non_rgb_3d_like_python_assignment_shape_error() {
        let image = ArrayD::from_elem(IxDyn(&[4, 4, 1]), 0.0f32);
        let masks = Array2::<i32>::zeros((4, 4));
        let err = outline_view(&image, &masks, [1.0, 0.0, 0.0], "inner").unwrap_err();
        assert!(err.to_string().contains("last axis"));
    }
}
