//! Mask post-processing utilities.
//!
//! Port of cellpose/utils.py — provides hole filling, small mask removal,
//! 3D stitching, diameter computation, and outline extraction.

use image::{GrayImage, Luma};
use imageproc::contours::{find_contours, BorderType};
use indicatif::{ProgressBar, ProgressStyle};
use log::Level;
use ndarray::{s, Array2, Array3};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::error::{CellposeError, Result};

// ---------------------------------------------------------------------------
// Helper: find bounding boxes (slices) for each label, analogous to
// scipy.ndimage.find_objects.  Returns a HashMap from label -> (row_range, col_range).
// ---------------------------------------------------------------------------

fn find_objects_2d(
    masks: &Array2<i32>,
) -> HashMap<i32, (std::ops::Range<usize>, std::ops::Range<usize>)> {
    let (nrows, ncols) = masks.dim();
    let mut bounds: HashMap<i32, (usize, usize, usize, usize)> = HashMap::new();
    for r in 0..nrows {
        for c in 0..ncols {
            let v = masks[[r, c]];
            if v == 0 {
                continue;
            }
            bounds
                .entry(v)
                .and_modify(|(rmin, rmax, cmin, cmax)| {
                    if r < *rmin {
                        *rmin = r;
                    }
                    if r > *rmax {
                        *rmax = r;
                    }
                    if c < *cmin {
                        *cmin = c;
                    }
                    if c > *cmax {
                        *cmax = c;
                    }
                })
                .or_insert((r, r, c, c));
        }
    }
    bounds
        .into_iter()
        .map(|(k, (rmin, rmax, cmin, cmax))| (k, (rmin..rmax + 1, cmin..cmax + 1)))
        .collect()
}

// ---------------------------------------------------------------------------
// Helper: flood-fill from edges to identify exterior pixels (for hole filling).
// A pixel is "exterior" if it is reachable from any edge pixel through
// non-mask (false) pixels.  Everything that is NOT exterior and NOT mask is a
// hole.
// ---------------------------------------------------------------------------

fn fill_holes_binary(mask: &Array2<bool>) -> Array2<bool> {
    let (nrows, ncols) = mask.dim();
    // visited == true means the pixel is reachable from the border (exterior)
    let mut exterior = Array2::<bool>::default((nrows, ncols));
    let mut stack: Vec<(usize, usize)> = Vec::new();

    // Seed with all border pixels that are NOT part of the mask
    for r in 0..nrows {
        for c in 0..ncols {
            let is_border = r == 0 || r == nrows - 1 || c == 0 || c == ncols - 1;
            if is_border && !mask[[r, c]] {
                if !exterior[[r, c]] {
                    exterior[[r, c]] = true;
                    stack.push((r, c));
                }
            }
        }
    }

    // BFS / stack-based flood fill
    while let Some((r, c)) = stack.pop() {
        let neighbors: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        for (dr, dc) in &neighbors {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nr >= nrows as isize || nc < 0 || nc >= ncols as isize {
                continue;
            }
            let nr = nr as usize;
            let nc = nc as usize;
            if !exterior[[nr, nc]] && !mask[[nr, nc]] {
                exterior[[nr, nc]] = true;
                stack.push((nr, nc));
            }
        }
    }

    // Result: mask OR interior holes (anything that is not exterior and not already mask)
    let mut filled = mask.clone();
    for r in 0..nrows {
        for c in 0..ncols {
            if !exterior[[r, c]] {
                filled[[r, c]] = true;
            }
        }
    }
    filled
}

fn find_objects_3d(
    masks: &Array3<i32>,
) -> HashMap<
    i32,
    (
        std::ops::Range<usize>,
        std::ops::Range<usize>,
        std::ops::Range<usize>,
    ),
> {
    let (nz, ny, nx) = masks.dim();
    let mut bounds: HashMap<i32, (usize, usize, usize, usize, usize, usize)> = HashMap::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let v = masks[[z, y, x]];
                if v == 0 {
                    continue;
                }
                bounds
                    .entry(v)
                    .and_modify(|(zmin, zmax, ymin, ymax, xmin, xmax)| {
                        *zmin = (*zmin).min(z);
                        *zmax = (*zmax).max(z);
                        *ymin = (*ymin).min(y);
                        *ymax = (*ymax).max(y);
                        *xmin = (*xmin).min(x);
                        *xmax = (*xmax).max(x);
                    })
                    .or_insert((z, z, y, y, x, x));
            }
        }
    }
    bounds
        .into_iter()
        .map(|(k, (zmin, zmax, ymin, ymax, xmin, xmax))| {
            (k, (zmin..zmax + 1, ymin..ymax + 1, xmin..xmax + 1))
        })
        .collect()
}

fn fill_holes_binary_3d(mask: &Array3<bool>) -> Array3<bool> {
    let (nz, ny, nx) = mask.dim();
    let mut exterior = Array3::<bool>::default((nz, ny, nx));
    let mut stack: Vec<(usize, usize, usize)> = Vec::new();

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let is_border =
                    z == 0 || z == nz - 1 || y == 0 || y == ny - 1 || x == 0 || x == nx - 1;
                if is_border && !mask[[z, y, x]] && !exterior[[z, y, x]] {
                    exterior[[z, y, x]] = true;
                    stack.push((z, y, x));
                }
            }
        }
    }

    while let Some((z, y, x)) = stack.pop() {
        for (dz, dy, dx) in [
            (-1isize, 0isize, 0isize),
            (1, 0, 0),
            (0, -1, 0),
            (0, 1, 0),
            (0, 0, -1),
            (0, 0, 1),
        ] {
            let zz = z as isize + dz;
            let yy = y as isize + dy;
            let xx = x as isize + dx;
            if zz < 0
                || zz >= nz as isize
                || yy < 0
                || yy >= ny as isize
                || xx < 0
                || xx >= nx as isize
            {
                continue;
            }
            let zz = zz as usize;
            let yy = yy as usize;
            let xx = xx as usize;
            if !exterior[[zz, yy, xx]] && !mask[[zz, yy, xx]] {
                exterior[[zz, yy, xx]] = true;
                stack.push((zz, yy, xx));
            }
        }
    }

    let mut filled = mask.clone();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if !exterior[[z, y, x]] {
                    filled[[z, y, x]] = true;
                }
            }
        }
    }
    filled
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Output sink for progress renderers that logs the most recent line on flush.
///
/// This is the Rust snake_case/public-surface equivalent of Python
/// `utils.TqdmToLogger`: callers write progress text into the buffer and
/// `flush` emits the trimmed message with the `log` facade.
#[derive(Clone, Debug)]
pub struct TqdmToLogger {
    level: Level,
    buf: String,
}

impl TqdmToLogger {
    pub fn new(level: Option<Level>) -> Self {
        Self {
            level: level.unwrap_or(Level::Info),
            buf: String::new(),
        }
    }

    pub fn write(&mut self, buf: &str) {
        self.buf = buf.trim_matches(['\r', '\n', '\t', ' ']).to_owned();
    }

    pub fn flush(&mut self) {
        log::log!(self.level, "{}", self.buf);
    }
}

impl Write for TqdmToLogger {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.write(&String::from_utf8_lossy(buf));
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        TqdmToLogger::flush(self);
        Ok(())
    }
}

/// Download a URL to a local file using a temporary file followed by rename.
///
/// Mirrors Python `utils.download_url_to_file`: the destination path is
/// expanded for a leading `~`, bytes are written to a sibling temporary file,
/// and the temporary file is moved into place only after a successful download.
pub fn download_url_to_file(url: &str, dst: &Path, progress: bool) -> Result<PathBuf> {
    let dst = expand_user_path(dst);
    let dst_dir = dst.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(dst_dir)?;

    let response = reqwest::blocking::get(url)
        .map_err(|e| CellposeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))?;
    if !response.status().is_success() {
        return Err(CellposeError::Io(std::io::Error::new(
            std::io::ErrorKind::Other,
            format!("download failed with HTTP status {}", response.status()),
        )));
    }

    let file_size = response.content_length();
    let tmp_name = format!(
        ".{}.tmp.{}",
        dst.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("download"),
        std::process::id()
    );
    let tmp_path = dst_dir.join(tmp_name);
    let mut tmp_file = File::create(&tmp_path)?;
    let mut reader = response;

    let progress_bar = if progress {
        let pb = match file_size {
            Some(total) => ProgressBar::new(total),
            None => ProgressBar::new_spinner(),
        };
        if let Ok(style) = ProgressStyle::with_template(
            "{bytes}/{total_bytes} [{bar:40.cyan/blue}] {bytes_per_sec} {eta}",
        ) {
            pb.set_style(style);
        }
        Some(pb)
    } else {
        None
    };

    let result = (|| -> Result<()> {
        let mut buffer = [0u8; 8192];
        loop {
            let n = reader.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            tmp_file.write_all(&buffer[..n])?;
            if let Some(pb) = &progress_bar {
                pb.inc(n as u64);
            }
        }
        tmp_file.flush()?;
        Ok(())
    })();

    if let Some(pb) = &progress_bar {
        pb.finish_and_clear();
    }

    match result {
        Ok(()) => {
            fs::rename(&tmp_path, &dst)?;
            Ok(dst)
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

/// Remove masks with fewer than `min_size` pixels and renumber the remaining
/// masks to be contiguous starting from 1.
///
/// Labels in the input are positive integers (background = 0).
pub fn remove_small_masks(masks: &Array2<i32>, min_size: i32) -> Array2<i32> {
    if min_size <= 0 {
        return masks.clone();
    }

    let (labels, counts) = unique_counts_sorted_2d(masks);
    let mut remap: HashMap<i32, i32> = HashMap::new();
    let mut new_label = 1i32;
    for (lbl, count) in labels.into_iter().zip(counts.into_iter()) {
        if lbl == 0 {
            continue;
        }
        if count >= min_size as usize {
            remap.insert(lbl, new_label);
            new_label += 1;
        }
    }

    // Apply mapping
    masks.mapv(|v| {
        if v == 0 {
            0
        } else {
            *remap.get(&v).unwrap_or(&0)
        }
    })
}

/// Fill holes in masks (2D) and discard masks smaller than `min_size`.
///
/// Holes are detected per-label via flood-fill from the bounding-box edges.
/// After filling, masks smaller than `min_size` are removed and the remaining
/// labels are renumbered contiguously from 1.
///
/// Mirrors `cellpose.utils.fill_holes_and_remove_small_masks` for 2D inputs.
pub fn fill_holes_and_remove_small_masks(masks: &Array2<i32>, min_size: i32) -> Array2<i32> {
    // First pass: remove small masks before hole filling
    let mut masks = if min_size > 0 {
        remove_small_masks_python_counts_2d(masks, min_size)
    } else {
        masks.clone()
    };

    // Find bounding boxes
    let objects = find_objects_2d(&masks);

    // Fill holes for each label
    let mut new_label = 0i32;
    let max_label = masks.iter().copied().max().unwrap_or(0);
    // We renumber as we go (labels are already contiguous after remove_small_masks,
    // but we renumber anyway for safety after fill).
    let mut label_map: HashMap<i32, i32> = HashMap::new();
    label_map.insert(0, 0);

    for old_lbl in 1..=max_label {
        if let Some((rr, cc)) = objects.get(&old_lbl) {
            new_label += 1;
            label_map.insert(old_lbl, new_label);

            // Extract the binary sub-mask
            let sub = masks.slice(s![rr.clone(), cc.clone()]);
            let binary: Array2<bool> = sub.mapv(|v| v == old_lbl);
            let filled = fill_holes_binary(&binary);

            // Write filled pixels back
            let rstart = rr.start;
            let cstart = cc.start;
            let (sr, sc) = filled.dim();
            for r in 0..sr {
                for c in 0..sc {
                    if filled[[r, c]] && !binary[[r, c]] {
                        // This was a hole pixel — assign it to the current label
                        masks[[r + rstart, c + cstart]] = old_lbl;
                    }
                }
            }
        }
    }

    // Renumber
    let masks = masks.mapv(|v| *label_map.get(&v).unwrap_or(&0));

    if min_size > 0 {
        remove_small_masks_python_counts_2d(&masks, min_size)
    } else {
        masks
    }
}

/// Fill holes in masks (3D) and discard masks smaller than `min_size`.
///
/// Counts and renumbers labels over the full volume, matching Cellpose's 3D
/// small-mask behavior after stitching.
pub fn fill_holes_and_remove_small_masks_3d(masks: &Array3<i32>, min_size: i32) -> Array3<i32> {
    let mut masks = if min_size > 0 {
        remove_small_masks_python_counts_3d(masks, min_size)
    } else {
        masks.clone()
    };

    let objects = find_objects_3d(&masks);
    let max_label = masks.iter().copied().max().unwrap_or(0);
    let mut out = Array3::<i32>::zeros(masks.dim());
    let mut new_label = 0i32;

    for old_lbl in 1..=max_label {
        if let Some((zr, yr, xr)) = objects.get(&old_lbl) {
            let sub = masks.slice(s![zr.clone(), yr.clone(), xr.clone()]);
            let binary: Array3<bool> = sub.mapv(|v| v == old_lbl);
            if !binary.iter().any(|&v| v) {
                // Swallowed by a filled hole of an earlier label.
                continue;
            }
            let filled = fill_holes_binary_3d(&binary);
            new_label += 1;

            let zstart = zr.start;
            let ystart = yr.start;
            let xstart = xr.start;
            let (sz, sy, sx) = filled.dim();
            for z in 0..sz {
                for y in 0..sy {
                    for x in 0..sx {
                        if filled[[z, y, x]] {
                            out[[zstart + z, ystart + y, xstart + x]] = new_label;
                            masks[[zstart + z, ystart + y, xstart + x]] = old_lbl;
                        }
                    }
                }
            }
        }
    }

    if min_size > 0 {
        remove_small_masks_python_counts_3d(&out, min_size)
    } else {
        out
    }
}

fn remove_small_masks_python_counts_2d(masks: &Array2<i32>, min_size: i32) -> Array2<i32> {
    if min_size <= 0 {
        return masks.clone();
    }

    let (labels, counts) = unique_counts_sorted_2d(masks);
    let labels_to_remove: Vec<i32> = labels
        .iter()
        .skip(1)
        .zip(counts.iter().skip(1))
        .filter_map(|(&lbl, &count)| (count < min_size as usize).then_some(lbl))
        .collect();

    mask_labels_and_renumber_2d(masks, &labels_to_remove)
}

fn remove_small_masks_python_counts_3d(masks: &Array3<i32>, min_size: i32) -> Array3<i32> {
    if min_size <= 0 {
        return masks.clone();
    }

    let (labels, counts) = unique_counts_sorted_3d(masks);
    let labels_to_remove: Vec<i32> = labels
        .iter()
        .skip(1)
        .zip(counts.iter().skip(1))
        .filter_map(|(&lbl, &count)| (count < min_size as usize).then_some(lbl))
        .collect();

    mask_labels_and_renumber_3d(masks, &labels_to_remove)
}

/// Stitch 2D masks across z-slices into consistent 3D labelling using IoU overlap.
///
/// For each pair of adjacent slices, computes the intersection-over-union between
/// all label pairs. Labels in the next slice that overlap an existing label above
/// `stitch_threshold` are reassigned to match; otherwise they receive a new unique
/// label.
///
/// Mirrors `cellpose.utils.stitch3D`.
pub fn stitch_3d(masks: &Array3<i32>, stitch_threshold: f32) -> Array3<i32> {
    let nz = masks.shape()[0];
    if nz == 0 {
        return masks.clone();
    }

    let mut out = masks.mapv(|v| v.max(0));
    let mut mmax = out.slice(s![0, .., ..]).iter().copied().max().unwrap_or(0);
    let mut empty = false;

    for z in 0..nz - 1 {
        let prev = out.slice(s![z, .., ..]).to_owned();
        let curr = out.slice(s![z + 1, .., ..]).to_owned();
        let curr_max = curr.iter().copied().max().unwrap_or(0).max(0);
        let prev_max = prev.iter().copied().max().unwrap_or(0).max(0);

        if curr_max == 0 || prev_max == 0 {
            if !empty {
                mmax = curr_max;
                continue;
            }
            let old_mmax = mmax;
            mmax += curr_max;
            let ny = curr.shape()[0];
            let nx = curr.shape()[1];
            for r in 0..ny {
                for c in 0..nx {
                    let v = out[[z + 1, r, c]];
                    if v != 0 {
                        out[[z + 1, r, c]] = old_mmax + v;
                    }
                }
            }
            continue;
        }

        let n_curr = curr_max as usize;
        // Labels accumulate over the stack, so only track those in this slice.
        let mut prev_labels: Vec<i32> = prev.iter().copied().filter(|&v| v > 0).collect();
        prev_labels.sort_unstable();
        prev_labels.dedup();
        let prev_index: HashMap<i32, usize> = prev_labels
            .iter()
            .enumerate()
            .map(|(i, &label)| (label, i))
            .collect();
        let n_prev = prev_labels.len();
        let mut iou = vec![vec![0.0f32; n_prev]; n_curr];
        let mut curr_counts = vec![0u64; n_curr];
        let mut prev_counts = vec![0u64; n_prev];
        let mut inter = vec![vec![0u64; n_prev]; n_curr];

        let (ny, nx) = prev.dim();
        for r in 0..ny {
            for c in 0..nx {
                let cv = curr[[r, c]];
                let pi = prev_index.get(&prev[[r, c]]).copied();
                if cv > 0 {
                    let ci = cv as usize - 1;
                    curr_counts[ci] += 1;
                    if let Some(pi) = pi {
                        inter[ci][pi] += 1;
                    }
                }
                if let Some(pi) = pi {
                    prev_counts[pi] += 1;
                }
            }
        }

        for ci in 0..n_curr {
            for pi in 0..n_prev {
                let i_val = inter[ci][pi] as f32;
                let u_val = (curr_counts[ci] + prev_counts[pi] - inter[ci][pi]) as f32;
                if u_val > 0.0 {
                    iou[ci][pi] = i_val / u_val;
                }
            }
        }

        for ci in 0..n_curr {
            for pi in 0..n_prev {
                if iou[ci][pi] < stitch_threshold {
                    iou[ci][pi] = 0.0;
                }
            }
        }

        for pi in 0..n_prev {
            let mut max_val = 0.0f32;
            for ci in 0..n_curr {
                if iou[ci][pi] > max_val {
                    max_val = iou[ci][pi];
                }
            }
            for ci in 0..n_curr {
                if iou[ci][pi] < max_val {
                    iou[ci][pi] = 0.0;
                }
            }
        }

        let mut istitch = vec![0i32; n_curr + 1];
        let mut unmatched = Vec::new();
        for ci in 0..n_curr {
            let mut best_pi = 0usize;
            let mut best_val = 0.0f32;
            for pi in 0..n_prev {
                if iou[ci][pi] > best_val {
                    best_val = iou[ci][pi];
                    best_pi = pi;
                }
            }
            if best_val == 0.0 {
                unmatched.push(ci + 1);
            } else {
                istitch[ci + 1] = prev_labels[best_pi];
            }
        }
        for (i, &label) in unmatched.iter().enumerate() {
            istitch[label] = mmax + i as i32 + 1;
        }
        mmax += unmatched.len() as i32;

        for r in 0..ny {
            for c in 0..nx {
                let v = out[[z + 1, r, c]];
                if v != 0 {
                    out[[z + 1, r, c]] = istitch[v as usize];
                }
            }
        }
        empty = true;
    }

    out
}

/// Return the median diameter and per-mask square-root areas.
///
/// This maps directly to Python `cellpose.utils.diameters`, which returns
/// `(md, counts ** 0.5)`.
pub fn diameters(masks: &Array2<i32>) -> (f64, Vec<f64>) {
    let (_, counts) = unique_counts_sorted_2d(masks);
    let counts = if counts.len() > 1 {
        &counts[1..]
    } else {
        &[][..]
    };
    if counts.is_empty() {
        return (0.0, Vec::new());
    }

    let areas: Vec<f64> = counts.iter().map(|&count| (count as f64).sqrt()).collect();
    let mut sorted_areas = areas.clone();
    sorted_areas.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let median = if sorted_areas.len() % 2 == 0 {
        let mid = sorted_areas.len() / 2;
        (sorted_areas[mid - 1] + sorted_areas[mid]) / 2.0
    } else {
        sorted_areas[sorted_areas.len() / 2]
    };

    (median / (std::f64::consts::PI.sqrt() / 2.0), areas)
}

/// Scalar convenience for call sites that only need `diameters(masks)[0]`.
pub fn diameter(masks: &Array2<i32>) -> f64 {
    diameters(masks).0
}

/// Backwards-compatible alias for the tuple returned by [`diameters`].
pub fn diameters_full(masks: &Array2<i32>) -> (f64, Vec<f64>) {
    diameters(masks)
}

/// Create radius and coordinate grids for a patch around zero.
///
/// Rust snake_case equivalent of Python `utils.circleMask`.
pub fn circle_mask(d0: [usize; 2]) -> (Array2<f64>, Array2<i32>, Array2<i32>) {
    let rows = 2 * d0[0] + 1;
    let cols = 2 * d0[1] + 1;
    let mut rs = Array2::<f64>::zeros((rows, cols));
    let mut dx = Array2::<i32>::zeros((rows, cols));
    let mut dy = Array2::<i32>::zeros((rows, cols));

    for r in 0..rows {
        let y = r as i32 - d0[0] as i32;
        for c in 0..cols {
            let x = c as i32 - d0[1] as i32;
            dx[[r, c]] = x;
            dy[[r, c]] = y;
            rs[[r, c]] = ((y * y + x * x) as f64).sqrt();
        }
    }

    (rs, dx, dy)
}

/// Convert masks to outlines (boundary pixels).
///
/// Outlines follow Python Cellpose's OpenCV path (`RETR_EXTERNAL`): only the
/// exterior contour of each label is marked, so hole boundaries are excluded.
///
/// Returns a boolean array of the same shape where `true` = outline pixel.
pub fn masks_to_outlines(masks: &Array2<i32>) -> Array2<bool> {
    let (nrows, ncols) = masks.dim();
    let mut outlines = Array2::<bool>::default((nrows, ncols));
    let objects = find_objects_2d(masks);

    for (&label, (rr, cc)) in &objects {
        for component in external_contours_for_label(masks, label, rr.clone(), cc.clone()) {
            for [x, y] in component {
                outlines[[y as usize, x as usize]] = true;
            }
        }
    }
    outlines
}

/// 3D version of [`masks_to_outlines`]; processes each z-slice independently.
pub fn masks_to_outlines_3d(masks: &Array3<i32>) -> Array3<bool> {
    let nz = masks.shape()[0];
    let ny = masks.shape()[1];
    let nx = masks.shape()[2];
    let mut out = Array3::<bool>::default((nz, ny, nx));
    for z in 0..nz {
        let slice_2d = masks.slice(s![z, .., ..]).to_owned();
        let outlines = masks_to_outlines(&slice_2d);
        out.slice_mut(s![z, .., ..]).assign(&outlines);
    }
    out
}

/// Convert RGB values in the last axis to HSV, matching Python `utils.rgb_to_hsv`.
///
/// Input values are expected in `[0, 1]`; output has the same shape and channel
/// order `[h, s, v]`.
pub fn rgb_to_hsv(arr: &Array3<f32>) -> Array3<f32> {
    let (ny, nx, nc) = arr.dim();
    assert_eq!(nc, 3, "rgb_to_hsv expects the last axis to have length 3");
    let mut out = Array3::<f32>::zeros((ny, nx, 3));
    for y in 0..ny {
        for x in 0..nx {
            let (h, s, v) = rgb_triplet_to_hsv(arr[[y, x, 0]], arr[[y, x, 1]], arr[[y, x, 2]]);
            out[[y, x, 0]] = h;
            out[[y, x, 1]] = s;
            out[[y, x, 2]] = v;
        }
    }
    out
}

/// Convert HSV values in the last axis to RGB, matching Python `utils.hsv_to_rgb`.
pub fn hsv_to_rgb(arr: &Array3<f32>) -> Array3<f32> {
    let (ny, nx, nc) = arr.dim();
    assert_eq!(nc, 3, "hsv_to_rgb expects the last axis to have length 3");
    let mut out = Array3::<f32>::zeros((ny, nx, 3));
    for y in 0..ny {
        for x in 0..nx {
            let (r, g, b) = hsv_triplet_to_rgb(arr[[y, x, 0]], arr[[y, x, 1]], arr[[y, x, 2]]);
            out[[y, x, 0]] = r;
            out[[y, x, 1]] = g;
            out[[y, x, 2]] = b;
        }
    }
    out
}

/// Compute the distance from each mask pixel to the nearest boundary pixel
/// of that mask.
///
/// Uses a simple brute-force approach per label: for each mask pixel, find
/// the minimum squared distance to any outline pixel of the same label.
///
/// Returns an `f64` array of the same shape, with 0.0 for background pixels.
pub fn distance_to_boundary(masks: &Array2<i32>) -> Array2<f64> {
    let (nrows, ncols) = masks.dim();
    let mut dist = Array2::<f64>::zeros((nrows, ncols));
    let outlines = masks_to_outlines(masks);

    // Group outline pixels by label
    let mut outline_pixels: HashMap<i32, Vec<(usize, usize)>> = HashMap::new();
    for r in 0..nrows {
        for c in 0..ncols {
            if outlines[[r, c]] {
                let v = masks[[r, c]];
                outline_pixels.entry(v).or_default().push((r, c));
            }
        }
    }

    // For each mask pixel, compute min distance to its outline
    let objects = find_objects_2d(masks);
    for (&lbl, (rr, cc)) in &objects {
        if let Some(border) = outline_pixels.get(&lbl) {
            for r in rr.clone() {
                for c in cc.clone() {
                    if masks[[r, c]] != lbl {
                        continue;
                    }
                    let min_d2 = border
                        .iter()
                        .map(|&(br, bc)| {
                            let dr = r as f64 - br as f64;
                            let dc = c as f64 - bc as f64;
                            dr * dr + dc * dc
                        })
                        .fold(f64::INFINITY, f64::min);
                    dist[[r, c]] = min_d2;
                }
            }
        }
    }

    dist
}

/// 3D version of [`distance_to_boundary`]; processes each z-slice independently.
pub fn distance_to_boundary_3d(masks: &Array3<i32>) -> Array3<f64> {
    let (nz, ny, nx) = masks.dim();
    let mut out = Array3::<f64>::zeros((nz, ny, nx));
    for z in 0..nz {
        let slice = masks.slice(s![z, .., ..]).to_owned();
        out.slice_mut(s![z, .., ..])
            .assign(&distance_to_boundary(&slice));
    }
    out
}

/// Get edge pixels for 2D masks using distance-to-boundary thresholding.
pub fn masks_to_edges(masks: &Array2<i32>, threshold: f64) -> Array2<bool> {
    let dist = distance_to_boundary(masks);
    let mut edges = Array2::<bool>::default(masks.dim());
    for ((edge, &d), &m) in edges.iter_mut().zip(dist.iter()).zip(masks.iter()) {
        *edge = d < threshold && m > 0;
    }
    edges
}

/// 3D version of [`masks_to_edges`]; processes each z-slice independently.
pub fn masks_to_edges_3d(masks: &Array3<i32>, threshold: f64) -> Array3<bool> {
    let dist = distance_to_boundary_3d(masks);
    let mut edges = Array3::<bool>::default(masks.dim());
    for ((edge, &d), &m) in edges.iter_mut().zip(dist.iter()).zip(masks.iter()) {
        *edge = d < threshold && m > 0;
    }
    edges
}

/// Remove masks touching the image edge.
///
/// When `change_index` is true, remaining labels are renumbered contiguously
/// from zero/background, matching Python's `np.unique(..., return_inverse=True)`.
pub fn remove_edge_masks(masks: &Array2<i32>, change_index: bool) -> Array2<i32> {
    let (ny, nx) = masks.dim();
    let objects = find_objects_2d(masks);
    let mut out = masks.clone();
    for (&label, (rr, cc)) in &objects {
        if rr.start == 0 || rr.end == ny || cc.start == 0 || cc.end == nx {
            for r in rr.clone() {
                for c in cc.clone() {
                    if out[[r, c]] == label {
                        out[[r, c]] = 0;
                    }
                }
            }
        }
    }
    if change_index {
        renumber_by_unique(&out)
    } else {
        out
    }
}

/// 3D version of [`remove_edge_masks`].
pub fn remove_edge_masks_3d(masks: &Array3<i32>, change_index: bool) -> Array3<i32> {
    let (nz, ny, nx) = masks.dim();
    let mut bounds: HashMap<i32, (usize, usize, usize, usize, usize, usize)> = HashMap::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let v = masks[[z, y, x]];
                if v == 0 {
                    continue;
                }
                bounds
                    .entry(v)
                    .and_modify(|(z0, z1, y0, y1, x0, x1)| {
                        *z0 = (*z0).min(z);
                        *z1 = (*z1).max(z);
                        *y0 = (*y0).min(y);
                        *y1 = (*y1).max(y);
                        *x0 = (*x0).min(x);
                        *x1 = (*x1).max(x);
                    })
                    .or_insert((z, z, y, y, x, x));
            }
        }
    }

    let mut remove = Vec::new();
    for (&label, &(z0, z1, y0, y1, x0, x1)) in &bounds {
        if z0 == 0 || z1 + 1 == nz || y0 == 0 || y1 + 1 == ny || x0 == 0 || x1 + 1 == nx {
            remove.push(label);
        }
    }
    remove.sort_unstable();
    let mut out = masks.clone();
    for v in out.iter_mut() {
        if remove.binary_search(v).is_ok() {
            *v = 0;
        }
    }
    if change_index {
        renumber_by_unique_3d(&out)
    } else {
        out
    }
}

/// Outline coordinates for each non-zero mask label.
pub type Outline = Vec<[i32; 2]>;

/// Python `outlines_list` equivalent. Multiprocessing arguments are accepted
/// for API parity but ignored; Rust computes outlines in-process.
pub fn outlines_list(
    masks: &Array2<i32>,
    _multiprocessing_threshold: usize,
    _multiprocessing: Option<bool>,
) -> Vec<Outline> {
    outlines_list_single(masks)
}

/// Single-process outline coordinate extraction.
pub fn outlines_list_single(masks: &Array2<i32>) -> Vec<Outline> {
    unique_nonzero(masks)
        .into_iter()
        .map(|label| get_outline_multi(masks, label))
        .collect()
}

/// Multi-process Python API equivalent; implemented as deterministic in-process
/// extraction in Rust.
pub fn outlines_list_multi(masks: &Array2<i32>, _num_processes: Option<usize>) -> Vec<Outline> {
    outlines_list_single(masks)
}

/// Return outline coordinates for one label.
pub fn get_outline_multi(masks: &Array2<i32>, label: i32) -> Outline {
    let pix = find_objects_2d(masks)
        .get(&label)
        .map(|(rr, cc)| {
            let mut contours = external_contours_for_label(masks, label, rr.clone(), cc.clone());
            contours.sort_by_key(|c| std::cmp::Reverse(c.len()));
            contours.into_iter().next().unwrap_or_default()
        })
        .unwrap_or_default();
    if pix.len() > 4 {
        pix
    } else {
        Vec::new()
    }
}

/// Dilate labels into immediately adjacent background pixels for `n_iter` steps.
pub fn dilate_masks(masks: &Array2<i32>, n_iter: usize) -> Array2<i32> {
    let (ny, nx) = masks.dim();
    let mut out = masks.clone();
    for _ in 0..n_iter {
        let prev = out.clone();
        for label in unique_nonzero(masks) {
            for y in 0..ny {
                for x in 0..nx {
                    if prev[[y, x]] != 0 {
                        continue;
                    }
                    let mut touches = false;
                    for dy in -1isize..=1 {
                        for dx in -1isize..=1 {
                            if dy == 0 && dx == 0 {
                                continue;
                            }
                            let yy = y as isize + dy;
                            let xx = x as isize + dx;
                            if yy >= 0
                                && yy < ny as isize
                                && xx >= 0
                                && xx < nx as isize
                                && prev[[yy as usize, xx as usize]] == label
                            {
                                touches = true;
                            }
                        }
                    }
                    if touches {
                        out[[y, x]] = label;
                    }
                }
            }
        }
    }
    out
}

/// Calculate perimeter length for an ordered list of points.
pub fn get_perimeter(points: &[[i32; 2]]) -> f64 {
    if points.len() <= 4 {
        return 0.0;
    }
    let mut perimeter = 0.0;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        let dx = (a[0] - b[0]) as f64;
        let dy = (a[1] - b[1]) as f64;
        perimeter += (dx * dx + dy * dy).sqrt();
    }
    perimeter
}

/// Calculate per-label perimeters, indexed by `label - 1`.
pub fn get_mask_perimeters(masks: &Array2<i32>) -> Vec<f64> {
    let max_label = masks.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mut perimeters = vec![0.0; max_label];
    let objects = find_objects_2d(masks);
    for label in 1..=max_label {
        if let Some((rr, cc)) = objects.get(&(label as i32)) {
            let contours = external_contours_for_label(masks, label as i32, rr.clone(), cc.clone());
            perimeters[label - 1] = contours
                .iter()
                .map(|contour| get_perimeter(contour))
                .sum::<f64>();
        }
    }
    perimeters
}

/// Calculate compactness for each mask as `4*pi*area/perimeter^2`.
pub fn get_mask_compactness(masks: &Array2<i32>) -> Vec<f64> {
    let perimeters = get_mask_perimeters(masks);
    let counts = label_counts_by_index(masks);
    perimeters
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            if p == 0.0 {
                0.0
            } else {
                (4.0 * std::f64::consts::PI * counts.get(i).copied().unwrap_or(0) as f64 / (p * p))
                    .min(1.0)
            }
        })
        .collect()
}

/// Return convexity, solidity, and compactness vectors for labels `1..=max`.
pub fn get_mask_stats(masks_true: &Array2<i32>) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let max_label = masks_true.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mask_perimeters = get_mask_perimeters(masks_true);
    let counts = label_counts_by_index(masks_true);
    let (rs, _, _) = circle_mask([100, 100]);
    let mut rsort: Vec<f64> = rs.iter().copied().collect();
    rsort.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let areas: Vec<f64> = counts
        .iter()
        .enumerate()
        .map(|(i, &n)| n as f64 - mask_perimeters.get(i).copied().unwrap_or(0.0) / 2.0 - 1.0)
        .collect();

    let mut convexity = vec![0.0; max_label];
    let mut solidity = vec![0.0; max_label];
    let mut compactness = vec![0.0; max_label];
    let mut convex_perimeters = vec![0.0; max_label];
    let mut convex_areas = vec![0.0; max_label];

    for label in 1..=max_label {
        let points = points_for_label(masks_true, label as i32);
        if points.len() > 15 && mask_perimeters[label - 1] > 0.0 {
            let med_y = median_owned(points.iter().map(|p| p[0]).collect());
            let med_x = median_owned(points.iter().map(|p| p[1]).collect());
            let r2_mean = points
                .iter()
                .map(|p| {
                    let dy = p[0] - med_y;
                    let dx = p[1] - med_x;
                    (dy * dy + dx * dx).sqrt()
                })
                .sum::<f64>()
                / points.len() as f64;
            if r2_mean > 0.0 {
                let rsort_len = points.len().min(rsort.len());
                compactness[label - 1] =
                    ((rsort[..rsort_len].iter().sum::<f64>() / rsort_len as f64 + 1e-10) / r2_mean)
                        .clamp(0.0, 1.0);
            }

            let hull = convex_hull(points);
            if hull.len() > 2 {
                convex_perimeters[label - 1] = polygon_perimeter_yx(&hull);
                convex_areas[label - 1] = polygon_area_yx(&hull);
            }
        }
    }

    for i in 0..max_label {
        if mask_perimeters[i] > 0.0 {
            convexity[i] = (convex_perimeters[i] / mask_perimeters[i]).clamp(0.0, 1.0);
        }
        if convex_areas[i] > 0.0 {
            solidity[i] = (areas[i] / convex_areas[i]).clamp(0.0, 1.0);
        }
    }

    (convexity, solidity, compactness)
}

/// Create masks from U-Net cell/background/boundary output.
pub fn get_masks_unet(
    output: &Array3<f32>,
    cell_threshold: f32,
    boundary_threshold: f32,
) -> Array2<i32> {
    let (ny, nx, nc) = output.dim();
    assert!(nc >= 2, "get_masks_unet expects at least two channels");
    let mut cells = Array2::<bool>::default((ny, nx));
    for y in 0..ny {
        for x in 0..nx {
            cells[[y, x]] = output[[y, x, 1]] - output[[y, x, 0]] > cell_threshold;
        }
    }
    let mut labels = label_components_2d(&cells);

    if nc > 2 {
        let objects = find_objects_2d(&labels);
        let mut dists = Array2::<f32>::from_elem((ny, nx), 10000.0);
        let mut mins = Array2::<i32>::zeros((ny, nx));
        let pad = 10usize;

        for (&label, (rr, cc)) in &objects {
            let r0 = rr.start.saturating_sub(pad);
            let r1 = (rr.end + pad).min(ny);
            let c0 = cc.start.saturating_sub(pad);
            let c1 = (cc.end + pad).min(nx);
            let h = r1 - r0;
            let w = c1 - c0;
            let mut msk = Array2::<f32>::zeros((h, w));
            for y in 0..h {
                for x in 0..w {
                    if labels[[r0 + y, c0 + x]] == label {
                        msk[[y, x]] = 1.0;
                    }
                }
            }
            let msk = gaussian_filter_2d(&msk, 5.0).mapv(|v| 1.0 - v);
            for y in 0..h {
                for x in 0..w {
                    let yy = r0 + y;
                    let xx = c0 + x;
                    let v = msk[[y, x]];
                    if v < dists[[yy, xx]] {
                        dists[[yy, xx]] = v;
                    }
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let yy = r0 + y;
                    let xx = c0 + x;
                    if dists[[yy, xx]] == msk[[y, x]] {
                        mins[[yy, xx]] = label;
                    }
                }
            }
        }

        for y in 0..ny {
            for x in 0..nx {
                if labels[[y, x]] == 0 && output[[y, x, 2]] > boundary_threshold {
                    labels[[y, x]] = mins[[y, x]];
                }
            }
        }
    }

    renumber_by_unique(&labels)
}

/// Radius histogram, median radius estimate, and per-label radii.
pub fn radius_distribution(masks: &Array2<i32>, bins: usize) -> (Vec<f32>, f64, Vec<f64>) {
    let counts = label_counts_present(masks);
    let radii: Vec<f64> = counts.iter().map(|&c| (c as f64).sqrt() * 0.5).collect();
    let mut hist = vec![0.0f32; bins];
    numpy_histogram_counts(&radii, bins, &mut hist);
    let sum: f32 = hist.iter().sum();
    if sum > 0.0 {
        for h in &mut hist {
            *h /= sum;
        }
    }
    let mut sqrt_counts: Vec<f64> = counts.iter().map(|&c| (c as f64).sqrt()).collect();
    let md = median(&mut sqrt_counts) * 0.5 / (std::f64::consts::PI.sqrt() / 2.0);
    (hist, md, radii)
}

/// Ratio of 25th to 75th percentile of mask sizes.
pub fn size_distribution(masks: &Array2<i32>) -> f64 {
    let (_, counts) = unique_counts_sorted_2d(masks);
    let mut counts: Vec<f64> = counts.iter().skip(1).map(|&c| c as f64).collect();
    if counts.is_empty() {
        return f64::NAN;
    }
    counts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    percentile_sorted(&counts, 25.0) / percentile_sorted(&counts, 75.0)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Return sorted unique non-zero values in a 2D array.
fn unique_nonzero(a: &Array2<i32>) -> Vec<i32> {
    let mut set: Vec<i32> = Vec::new();
    for &v in a.iter() {
        if v > 0 {
            if let Err(pos) = set.binary_search(&v) {
                set.insert(pos, v);
            }
        }
    }
    set
}

fn unique_counts_sorted_2d(masks: &Array2<i32>) -> (Vec<i32>, Vec<usize>) {
    let mut counts: HashMap<i32, usize> = HashMap::new();
    for &v in masks {
        *counts.entry(v).or_insert(0) += 1;
    }
    let mut labels: Vec<i32> = counts.keys().copied().collect();
    labels.sort_unstable();
    let values = labels.iter().map(|label| counts[label]).collect();
    (labels, values)
}

fn unique_counts_sorted_3d(masks: &Array3<i32>) -> (Vec<i32>, Vec<usize>) {
    let mut counts: HashMap<i32, usize> = HashMap::new();
    for &v in masks {
        *counts.entry(v).or_insert(0) += 1;
    }
    let mut labels: Vec<i32> = counts.keys().copied().collect();
    labels.sort_unstable();
    let values = labels.iter().map(|label| counts[label]).collect();
    (labels, values)
}

fn renumber_by_unique(masks: &Array2<i32>) -> Array2<i32> {
    let mut labels: Vec<i32> = masks.iter().copied().collect();
    labels.sort_unstable();
    labels.dedup();
    let remap: HashMap<i32, i32> = labels
        .into_iter()
        .enumerate()
        .map(|(new, old)| (old, new as i32))
        .collect();
    masks.mapv(|v| remap[&v])
}

fn renumber_by_unique_3d(masks: &Array3<i32>) -> Array3<i32> {
    let mut labels: Vec<i32> = masks.iter().copied().collect();
    labels.sort_unstable();
    labels.dedup();
    let remap: HashMap<i32, i32> = labels
        .into_iter()
        .enumerate()
        .map(|(new, old)| (old, new as i32))
        .collect();
    masks.mapv(|v| remap[&v])
}

fn numpy_histogram_counts(values: &[f64], bins: usize, hist: &mut [f32]) {
    if bins == 0 || values.is_empty() {
        return;
    }
    let mut min_value = values.iter().copied().fold(f64::INFINITY, f64::min);
    let mut max_value = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min_value == max_value {
        min_value -= 0.5;
        max_value += 0.5;
    }
    let width = (max_value - min_value) / bins as f64;
    for &value in values {
        let mut idx = ((value - min_value) / width).floor() as isize;
        if idx < 0 {
            idx = 0;
        }
        if idx as usize >= bins {
            idx = bins as isize - 1;
        }
        hist[idx as usize] += 1.0;
    }
}

fn mask_labels_and_renumber_2d(masks: &Array2<i32>, labels_to_remove: &[i32]) -> Array2<i32> {
    let remove: std::collections::HashSet<i32> = labels_to_remove.iter().copied().collect();
    let masked = masks.mapv(|v| if remove.contains(&v) { 0 } else { v });
    renumber_positive_2d(&masked)
}

fn mask_labels_and_renumber_3d(masks: &Array3<i32>, labels_to_remove: &[i32]) -> Array3<i32> {
    let remove: std::collections::HashSet<i32> = labels_to_remove.iter().copied().collect();
    let masked = masks.mapv(|v| if remove.contains(&v) { 0 } else { v });
    renumber_positive_3d(&masked)
}

fn renumber_positive_2d(masks: &Array2<i32>) -> Array2<i32> {
    let mut labels: Vec<i32> = masks.iter().copied().filter(|&v| v > 0).collect();
    labels.sort_unstable();
    labels.dedup();
    let remap: HashMap<i32, i32> = labels
        .into_iter()
        .enumerate()
        .map(|(new, old)| (old, new as i32 + 1))
        .collect();
    masks.mapv(|v| if v > 0 { remap[&v] } else { 0 })
}

fn renumber_positive_3d(masks: &Array3<i32>) -> Array3<i32> {
    let mut labels: Vec<i32> = masks.iter().copied().filter(|&v| v > 0).collect();
    labels.sort_unstable();
    labels.dedup();
    let remap: HashMap<i32, i32> = labels
        .into_iter()
        .enumerate()
        .map(|(new, old)| (old, new as i32 + 1))
        .collect();
    masks.mapv(|v| if v > 0 { remap[&v] } else { 0 })
}

fn label_counts_by_index(masks: &Array2<i32>) -> Vec<usize> {
    let max_label = masks.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mut counts = vec![0usize; max_label];
    for &v in masks {
        if v > 0 {
            counts[v as usize - 1] += 1;
        }
    }
    counts
}

fn label_counts_present(masks: &Array2<i32>) -> Vec<usize> {
    let mut counts: HashMap<i32, usize> = HashMap::new();
    for &v in masks {
        if v > 0 {
            *counts.entry(v).or_insert(0) += 1;
        }
    }
    let mut labels: Vec<i32> = counts.keys().copied().collect();
    labels.sort_unstable();
    labels.into_iter().map(|label| counts[&label]).collect()
}

fn external_contours_for_label(
    masks: &Array2<i32>,
    label: i32,
    rr: std::ops::Range<usize>,
    cc: std::ops::Range<usize>,
) -> Vec<Outline> {
    let h = rr.len() + 2;
    let w = cc.len() + 2;
    let mut binary = GrayImage::from_pixel(w as u32, h as u32, Luma([0]));
    for y in rr.clone() {
        for x in cc.clone() {
            if masks[[y, x]] == label {
                binary.put_pixel(
                    (x - cc.start + 1) as u32,
                    (y - rr.start + 1) as u32,
                    Luma([255]),
                );
            }
        }
    }

    find_contours::<i32>(&binary)
        .into_iter()
        // Like OpenCV's RETR_EXTERNAL, ignore islands nested inside holes.
        .filter(|contour| contour.border_type == BorderType::Outer && contour.parent.is_none())
        .map(|contour| {
            contour
                .points
                .into_iter()
                .map(|p| [p.x + cc.start as i32 - 1, p.y + rr.start as i32 - 1])
                .collect::<Outline>()
        })
        .collect()
}

fn points_for_label(masks: &Array2<i32>, label: i32) -> Vec<[f64; 2]> {
    let mut points = Vec::new();
    for ((y, x), &v) in masks.indexed_iter() {
        if v == label {
            points.push([y as f64, x as f64]);
        }
    }
    points
}

fn convex_hull(mut points: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    points.sort_by(|a, b| {
        a[1].partial_cmp(&b[1])
            .unwrap()
            .then_with(|| a[0].partial_cmp(&b[0]).unwrap())
    });
    points.dedup_by(|a, b| a[0] == b[0] && a[1] == b[1]);
    if points.len() <= 1 {
        return points;
    }

    let mut lower = Vec::new();
    for &p in &points {
        while lower.len() >= 2 && cross_yx(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0
        {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper = Vec::new();
    for &p in points.iter().rev() {
        while upper.len() >= 2 && cross_yx(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0
        {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn cross_yx(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[1] - o[1]) * (b[0] - o[0]) - (a[0] - o[0]) * (b[1] - o[1])
}

fn polygon_perimeter_yx(points: &[[f64; 2]]) -> f64 {
    let mut perimeter = 0.0;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        let dy = a[0] - b[0];
        let dx = a[1] - b[1];
        perimeter += (dy * dy + dx * dx).sqrt();
    }
    perimeter
}

fn polygon_area_yx(points: &[[f64; 2]]) -> f64 {
    let mut area = 0.0;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[(i + 1) % points.len()];
        area += a[1] * b[0] - b[1] * a[0];
    }
    area.abs() * 0.5
}

fn median_owned(mut values: Vec<f64>) -> f64 {
    median(&mut values)
}

fn gaussian_filter_2d(input: &Array2<f32>, sigma: f32) -> Array2<f32> {
    let radius = (4.0 * sigma + 0.5).floor() as isize;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let v = (-(i * i) as f32 / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        sum += v;
    }
    for v in &mut kernel {
        *v /= sum;
    }

    let (h, w) = input.dim();
    let mut tmp = Array2::<f32>::zeros((h, w));
    let mut out = Array2::<f32>::zeros((h, w));

    for y in 0..h {
        for x in 0..w {
            let mut v = 0.0;
            for k in -radius..=radius {
                let xx = reflect_index(x as isize + k, w);
                v += input[[y, xx]] * kernel[(k + radius) as usize];
            }
            tmp[[y, x]] = v;
        }
    }

    for y in 0..h {
        for x in 0..w {
            let mut v = 0.0;
            for k in -radius..=radius {
                let yy = reflect_index(y as isize + k, h);
                v += tmp[[yy, x]] * kernel[(k + radius) as usize];
            }
            out[[y, x]] = v;
        }
    }
    out
}

fn reflect_index(mut i: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let len = len as isize;
    while i < 0 || i >= len {
        if i < 0 {
            i = -i - 1;
        } else {
            i = 2 * len - i - 1;
        }
    }
    i as usize
}

fn label_components_2d(cells: &Array2<bool>) -> Array2<i32> {
    let (ny, nx) = cells.dim();
    let mut labels = Array2::<i32>::zeros((ny, nx));
    let mut next = 1i32;
    let mut stack = Vec::new();
    for y in 0..ny {
        for x in 0..nx {
            if !cells[[y, x]] || labels[[y, x]] != 0 {
                continue;
            }
            labels[[y, x]] = next;
            stack.push((y, x));
            while let Some((cy, cx)) = stack.pop() {
                for (dy, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let yy = cy as isize + dy;
                    let xx = cx as isize + dx;
                    if yy >= 0 && yy < ny as isize && xx >= 0 && xx < nx as isize {
                        let yy = yy as usize;
                        let xx = xx as usize;
                        if cells[[yy, xx]] && labels[[yy, xx]] == 0 {
                            labels[[yy, xx]] = next;
                            stack.push((yy, xx));
                        }
                    }
                }
            }
            next += 1;
        }
    }
    labels
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

fn percentile_sorted(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    if values.len() == 1 {
        return values[0];
    }
    let rank = (q / 100.0) * (values.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        values[lo]
    } else {
        let frac = rank - lo as f64;
        values[lo] * (1.0 - frac) + values[hi] * frac
    }
}

fn rgb_triplet_to_hsv(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let h = if delta == 0.0 {
        0.0
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if max == g {
        ((b - r) / delta + 2.0) / 6.0
    } else {
        ((r - g) / delta + 4.0) / 6.0
    };
    let s = if max == 0.0 { 0.0 } else { delta / max };
    (h, s, max)
}

fn hsv_triplet_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    if s == 0.0 {
        return (v, v, v);
    }
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor();
    let f = h - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i as i32 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

fn expand_user_path(path: &Path) -> PathBuf {
    let path_str = path.to_string_lossy();
    if path_str == "~" {
        home_dir()
    } else if let Some(rest) = path_str.strip_prefix("~/") {
        home_dir().join(rest)
    } else {
        path.to_path_buf()
    }
}

fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_remove_small_masks_basic() {
        // Label 1 has 4 pixels, label 2 has 1 pixel
        let masks = array![[1, 1, 0], [1, 1, 0], [0, 0, 2],];
        let result = remove_small_masks(&masks, 2);
        // Label 2 should be removed, label 1 renumbered to 1
        assert_eq!(result[[0, 0]], 1);
        assert_eq!(result[[2, 2]], 0);
    }

    #[test]
    fn test_tqdm_to_logger_buffers_trimmed_line() {
        let mut sink = TqdmToLogger::new(None);
        sink.write("\r 10/10 [done]\n");
        assert_eq!(sink.buf, "10/10 [done]");
        sink.flush();
    }

    #[test]
    fn test_remove_small_masks_no_removal() {
        let masks = array![[1, 1], [2, 2],];
        let result = remove_small_masks(&masks, 1);
        assert!(result.iter().all(|&v| v > 0));
    }

    #[test]
    fn test_remove_small_masks_removes_first_foreground_label_like_python() {
        let masks = array![[1, 2], [2, 2],];
        let result = remove_small_masks(&masks, 4);
        assert_eq!(result[[0, 0]], 0);
        assert_eq!(result[[0, 1]], 0);
        assert_eq!(result[[1, 0]], 0);
        assert_eq!(result[[1, 1]], 0);
    }

    #[test]
    fn test_fill_holes_simple() {
        // A mask with a hole in the center
        #[rustfmt::skip]
        let masks = array![
            [1, 1, 1, 1, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 0, 0, 0, 1],
            [1, 1, 1, 1, 1],
        ];
        let result = fill_holes_and_remove_small_masks(&masks, 0);
        // The hole should be filled
        for r in 0..5 {
            for c in 0..5 {
                assert_eq!(result[[r, c]], 1, "expected 1 at ({}, {})", r, c);
            }
        }
    }

    #[test]
    fn test_fill_holes_preserves_exterior() {
        // Mask that does NOT enclose a hole — the zero region touches the edge
        #[rustfmt::skip]
        let masks = array![
            [1, 1, 0],
            [1, 0, 0],
            [1, 1, 0],
        ];
        let result = fill_holes_and_remove_small_masks(&masks, 0);
        // The exterior zeros should remain zero
        assert_eq!(result[[0, 2]], 0);
        assert_eq!(result[[1, 1]], 0);
        assert_eq!(result[[1, 2]], 0);
        assert_eq!(result[[2, 2]], 0);
    }

    #[test]
    fn test_fill_holes_keeps_object_that_reaches_min_size_after_fill() {
        #[rustfmt::skip]
        let masks = array![
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ];
        let result = fill_holes_and_remove_small_masks(&masks, 8);

        assert_eq!(result[[2, 2]], 1);
        assert_eq!(result.iter().filter(|&&v| v == 1).count(), 9);
    }

    #[test]
    fn test_fill_holes_all_foreground_skips_first_unique_for_min_size_like_python() {
        let masks = Array2::<i32>::from_elem((2, 2), 1);
        let result = fill_holes_and_remove_small_masks(&masks, 99);
        assert!(result.iter().all(|&v| v == 1));
    }

    #[test]
    fn test_diameters_single_cell() {
        let masks = array![[0, 1], [1, 1],];
        let (d, areas) = diameters(&masks);
        let expected = (3.0f64).sqrt() / (std::f64::consts::PI.sqrt() / 2.0);
        assert_eq!(areas, vec![(3.0f64).sqrt()]);
        assert!((d - expected).abs() < 1e-10);
        assert!((diameter(&masks) - expected).abs() < 1e-10);
    }

    #[test]
    fn test_diameters_all_foreground_skips_first_unique_like_python() {
        let masks = array![[1, 1], [1, 1],];
        assert_eq!(diameters(&masks), (0.0, Vec::new()));
        assert_eq!(diameters_full(&masks), (0.0, Vec::new()));
    }

    #[test]
    fn test_diameters_empty() {
        let masks = Array2::<i32>::zeros((3, 3));
        assert_eq!(diameter(&masks), 0.0);
        assert_eq!(diameters(&masks), (0.0, Vec::new()));
        assert_eq!(diameters_full(&masks), (0.0, Vec::new()));
    }

    #[test]
    fn test_diameters_returns_python_tuple_data() {
        let masks = array![[1, 1, 0], [1, 0, 2], [0, 2, 2]];
        let (median, areas) = diameters(&masks);
        assert_eq!(areas, vec![(3.0f64).sqrt(), (3.0f64).sqrt()]);
        let expected = (3.0f64).sqrt() / (std::f64::consts::PI.sqrt() / 2.0);
        assert!((median - expected).abs() < 1e-10);
    }

    #[test]
    fn test_masks_to_outlines_simple() {
        #[rustfmt::skip]
        let masks = array![
            [0, 0, 0, 0],
            [0, 1, 1, 0],
            [0, 1, 1, 0],
            [0, 0, 0, 0],
        ];
        let out = masks_to_outlines(&masks);
        // All mask pixels are on the boundary (they all touch background)
        assert!(out[[1, 1]]);
        assert!(out[[1, 2]]);
        assert!(out[[2, 1]]);
        assert!(out[[2, 2]]);
    }

    #[test]
    fn test_masks_to_outlines_interior() {
        #[rustfmt::skip]
        let masks = array![
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ];
        let out = masks_to_outlines(&masks);
        // Center pixel should NOT be an outline
        assert!(!out[[2, 2]]);
        // Edge pixels should be outlines
        assert!(out[[0, 0]]);
        assert!(out[[0, 2]]);
    }

    #[test]
    fn test_stitch3d_identity() {
        // Same mask on each slice — should get same label throughout
        let slice = array![[0, 1, 1], [0, 1, 1], [0, 0, 0],];
        let mut vol = Array3::<i32>::zeros((3, 3, 3));
        for z in 0..3 {
            vol.slice_mut(s![z, .., ..]).assign(&slice);
        }
        let stitched = stitch_3d(&vol, 0.25);
        // All slices should have the same label
        let lbl = stitched[[0, 0, 1]];
        assert!(lbl > 0);
        for z in 0..3 {
            assert_eq!(stitched[[z, 0, 1]], lbl);
            assert_eq!(stitched[[z, 1, 2]], lbl);
        }
    }

    #[test]
    fn test_stitch3d_no_overlap() {
        // Different masks on each slice with no overlap
        let mut vol = Array3::<i32>::zeros((2, 3, 3));
        vol[[0, 0, 0]] = 1;
        vol[[1, 2, 2]] = 1;
        let stitched = stitch_3d(&vol, 0.25);
        // They should get different labels
        assert_ne!(stitched[[0, 0, 0]], stitched[[1, 2, 2]]);
        assert!(stitched[[0, 0, 0]] > 0);
        assert!(stitched[[1, 2, 2]] > 0);
    }

    #[test]
    fn test_stitch_3d_matches_python_before_first_overlap_after_empty_slice() {
        let mut vol = Array3::<i32>::zeros((3, 3, 3));
        vol[[0, 0, 0]] = 1;
        vol[[2, 2, 2]] = 1;

        let stitched = stitch_3d(&vol, 0.25);

        assert_eq!(stitched[[0, 0, 0]], 1);
        assert_eq!(stitched[[2, 2, 2]], 1);
    }

    #[test]
    fn test_fill_holes_3d_preserves_volume_labels() {
        let mut vol = Array3::<i32>::zeros((2, 3, 3));
        vol[[0, 0, 0]] = 1;
        vol[[1, 2, 2]] = 2;

        let filled = fill_holes_and_remove_small_masks_3d(&vol, 1);

        assert_eq!(filled[[0, 0, 0]], 1);
        assert_eq!(filled[[1, 2, 2]], 2);
    }

    #[test]
    fn test_fill_holes_3d_applies_min_size_over_volume() {
        let mut vol = Array3::<i32>::zeros((2, 3, 3));
        vol[[0, 1, 1]] = 1;
        vol[[1, 1, 1]] = 1;
        vol[[0, 0, 0]] = 2;

        let filled = fill_holes_and_remove_small_masks_3d(&vol, 2);

        assert_eq!(filled[[0, 1, 1]], 1);
        assert_eq!(filled[[1, 1, 1]], 1);
        assert_eq!(filled[[0, 0, 0]], 0);
    }

    #[test]
    fn test_fill_holes_3d_fills_enclosed_volume_hole() {
        let mut vol = Array3::<i32>::from_elem((3, 3, 3), 1);
        vol[[1, 1, 1]] = 0;

        let filled = fill_holes_and_remove_small_masks_3d(&vol, 0);

        assert_eq!(filled[[1, 1, 1]], 1);
        assert!(filled.iter().all(|&v| v == 1));
    }

    #[test]
    fn test_fill_holes_3d_renumbers_noncontiguous_labels() {
        let mut vol = Array3::<i32>::zeros((1, 3, 3));
        vol[[0, 1, 1]] = 3;

        let filled = fill_holes_and_remove_small_masks_3d(&vol, 0);

        assert_eq!(filled[[0, 1, 1]], 1);
        assert_eq!(filled.iter().copied().max().unwrap(), 1);
    }

    #[test]
    fn test_fill_holes_3d_all_foreground_skips_first_unique_for_min_size_like_python() {
        let vol = Array3::<i32>::from_elem((2, 2, 2), 1);
        let filled = fill_holes_and_remove_small_masks_3d(&vol, 99);
        assert!(filled.iter().all(|&v| v == 1));
    }

    #[test]
    fn test_distance_to_boundary_single() {
        #[rustfmt::skip]
        let masks = array![
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ];
        let dist = distance_to_boundary(&masks);
        // Background should be 0
        assert_eq!(dist[[0, 0]], 0.0);
        // Border mask pixels should have distance 0 (they ARE the boundary)
        assert_eq!(dist[[1, 1]], 0.0);
        // Center pixel (2,2) should have min squared distance = 1.0 (to any adjacent boundary)
        assert_eq!(dist[[2, 2]], 1.0);
    }

    #[test]
    fn test_masks_to_edges_thresholds_boundary_distance() {
        #[rustfmt::skip]
        let masks = array![
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0],
        ];
        let edges = masks_to_edges(&masks, 1.0);
        assert!(edges[[1, 1]]);
        assert!(!edges[[2, 2]]);
    }

    #[test]
    fn test_remove_edge_masks_renumbers_remaining_labels() {
        #[rustfmt::skip]
        let masks = array![
            [2, 0, 0, 0],
            [0, 0, 5, 0],
            [0, 0, 5, 0],
            [0, 0, 0, 0],
        ];
        let out = remove_edge_masks(&masks, true);
        assert_eq!(out[[0, 0]], 0);
        assert_eq!(out[[1, 2]], 1);
        assert_eq!(out[[2, 2]], 1);
    }

    #[test]
    fn test_rgb_hsv_helpers_round_trip_primary_color() {
        let mut rgb = Array3::<f32>::zeros((1, 1, 3));
        rgb[[0, 0, 0]] = 1.0;
        let hsv = rgb_to_hsv(&rgb);
        assert_eq!(hsv[[0, 0, 0]], 0.0);
        assert_eq!(hsv[[0, 0, 1]], 1.0);
        assert_eq!(hsv[[0, 0, 2]], 1.0);
        let rgb2 = hsv_to_rgb(&hsv);
        assert!((rgb2[[0, 0, 0]] - 1.0).abs() < 1e-6);
        assert!(rgb2[[0, 0, 1]].abs() < 1e-6);
        assert!(rgb2[[0, 0, 2]].abs() < 1e-6);
    }

    #[test]
    fn test_distribution_and_stats_shapes_follow_labels() {
        let masks = array![[1, 1, 0], [1, 0, 3], [0, 3, 3]];
        let (hist, md, radii) = radius_distribution(&masks, 4);
        assert_eq!(hist.len(), 4);
        assert!((hist.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(md > 0.0);
        assert_eq!(radii.len(), 2);
        assert_eq!(size_distribution(&masks), 1.0);

        let all_foreground = array![[1, 1], [1, 1]];
        assert!(size_distribution(&all_foreground).is_nan());

        assert_eq!(get_mask_perimeters(&masks).len(), 3);
        assert_eq!(get_mask_compactness(&masks).len(), 3);
        let (convexity, solidity, compactness) = get_mask_stats(&masks);
        assert_eq!(convexity.len(), 3);
        assert_eq!(solidity.len(), 3);
        assert_eq!(compactness.len(), 3);
    }

    #[test]
    fn test_radius_distribution_empty_matches_python_histogram_and_nan_median_fixup() {
        let masks = Array2::<i32>::zeros((3, 3));
        let (hist, md, radii) = radius_distribution(&masks, 4);

        assert_eq!(hist, vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(md, 0.0);
        assert!(radii.is_empty());
    }

    #[test]
    fn test_radius_distribution_single_value_uses_numpy_histogram_range_expansion() {
        let masks = Array2::<i32>::from_elem((2, 2), 1);
        let (hist, md, radii) = radius_distribution(&masks, 4);

        assert_eq!(hist, vec![0.0, 0.0, 1.0, 0.0]);
        assert_eq!(radii, vec![1.0]);
        assert!((md - (1.0 / (std::f64::consts::PI.sqrt() / 2.0))).abs() < 1e-10);
    }

    #[test]
    fn test_get_masks_unet_labels_connected_cells() {
        let mut output = Array3::<f32>::zeros((2, 3, 2));
        output[[0, 0, 1]] = 1.0;
        output[[0, 1, 1]] = 1.0;
        output[[1, 2, 1]] = 1.0;
        let masks = get_masks_unet(&output, 0.0, 0.0);
        assert_eq!(masks[[0, 0]], 1);
        assert_eq!(masks[[0, 1]], 1);
        assert_eq!(masks[[1, 2]], 2);
    }

    #[test]
    fn test_fill_holes_3d_absorbs_nested_label_like_python() {
        let vol = Array3::from_shape_fn((9, 9, 9), |(z, y, x)| {
            let d = [z, y, x].map(|v| v.abs_diff(4)).into_iter().max().unwrap();
            match d {
                0 | 1 => 2,
                3 => 1,
                _ => 0,
            }
        });
        let filled = fill_holes_and_remove_small_masks_3d(&vol, 1);
        assert_eq!(filled.iter().filter(|&&v| v == 1).count(), 343);
        assert_eq!(filled.iter().copied().max(), Some(1));
    }

    #[test]
    fn test_outlines_ignore_islands_inside_holes_like_python() {
        let masks = Array2::from_shape_fn((13, 13), |(y, x)| {
            let d = y.abs_diff(6).max(x.abs_diff(6));
            i32::from(d <= 1 || d == 4 || d == 5)
        });
        let outlines = masks_to_outlines(&masks);
        assert!(!outlines[[5, 5]]);
        assert_eq!(outlines.iter().filter(|&&v| v).count(), 40);
    }

    #[test]
    fn test_stitch_3d_handles_sparse_and_negative_labels() {
        let vol = ndarray::arr3(&[
            [[i32::MAX - 5, 0], [0, -3]],
            [[1, 0], [0, 2]],
            [[1, 0], [0, -1]],
        ]);
        let out = stitch_3d(&vol, 0.25);
        assert_eq!(out[[1, 0, 0]], i32::MAX - 5);
        assert_eq!(out[[2, 0, 0]], i32::MAX - 5);
        assert_eq!(out[[2, 1, 1]], 0);
    }
}
