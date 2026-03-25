//! Mask post-processing utilities.
//!
//! Port of cellpose/utils.py — provides hole filling, small mask removal,
//! 3D stitching, diameter computation, and outline extraction.

use ndarray::{s, Array2, Array3};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Helper: find bounding boxes (slices) for each label, analogous to
// scipy.ndimage.find_objects.  Returns a HashMap from label -> (row_range, col_range).
// ---------------------------------------------------------------------------

fn find_objects_2d(masks: &Array2<i32>) -> HashMap<i32, (std::ops::Range<usize>, std::ops::Range<usize>)> {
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
                    if r < *rmin { *rmin = r; }
                    if r > *rmax { *rmax = r; }
                    if c < *cmin { *cmin = c; }
                    if c > *cmax { *cmax = c; }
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

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Remove masks with fewer than `min_size` pixels and renumber the remaining
/// masks to be contiguous starting from 1.
///
/// Labels in the input are positive integers (background = 0).
pub fn remove_small_masks(masks: &Array2<i32>, min_size: i32) -> Array2<i32> {
    if min_size <= 0 {
        return masks.clone();
    }

    // Count pixels per label
    let mut counts: HashMap<i32, i32> = HashMap::new();
    for &v in masks.iter() {
        if v > 0 {
            *counts.entry(v).or_insert(0) += 1;
        }
    }

    // Build old->new label mapping, skipping small masks
    let mut labels: Vec<i32> = counts.keys().copied().collect();
    labels.sort();
    let mut remap: HashMap<i32, i32> = HashMap::new();
    let mut new_label = 1i32;
    for lbl in labels {
        if counts[&lbl] >= min_size {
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
        remove_small_masks(masks, min_size)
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
    masks.mapv(|v| *label_map.get(&v).unwrap_or(&0))
}

/// Fill holes in masks (3D) and discard masks smaller than `min_size`.
///
/// Processes each z-slice independently via [`fill_holes_and_remove_small_masks`].
pub fn fill_holes_and_remove_small_masks_3d(masks: &Array3<i32>, min_size: i32) -> Array3<i32> {
    let nz = masks.shape()[0];
    let ny = masks.shape()[1];
    let nx = masks.shape()[2];
    let mut out = Array3::<i32>::zeros((nz, ny, nx));
    for z in 0..nz {
        let slice_2d = masks.slice(s![z, .., ..]).to_owned();
        let processed = fill_holes_and_remove_small_masks(&slice_2d, min_size);
        out.slice_mut(s![z, .., ..]).assign(&processed);
    }
    out
}

/// Stitch 2D masks across z-slices into consistent 3D labelling using IoU overlap.
///
/// For each pair of adjacent slices, computes the intersection-over-union between
/// all label pairs. Labels in the next slice that overlap an existing label above
/// `stitch_threshold` are reassigned to match; otherwise they receive a new unique
/// label.
///
/// Mirrors `cellpose.utils.stitch3D`.
pub fn stitch3d(masks: &Array3<i32>, stitch_threshold: f32) -> Array3<i32> {
    let nz = masks.shape()[0];
    if nz == 0 {
        return masks.clone();
    }

    let mut out = masks.to_owned();

    // mmax tracks the global maximum label assigned so far
    let mut mmax = out.slice(s![0, .., ..]).iter().copied().max().unwrap_or(0);

    for z in 0..nz - 1 {
        let prev = out.slice(s![z, .., ..]).to_owned();
        let curr = out.slice(s![z + 1, .., ..]).to_owned();

        // Collect unique labels in curr and prev (excluding 0)
        let curr_labels = unique_nonzero(&curr);
        let prev_labels = unique_nonzero(&prev);

        if curr_labels.is_empty() {
            continue;
        }

        if prev_labels.is_empty() {
            // No overlap possible; just offset current labels
            let mut istitch: HashMap<i32, i32> = HashMap::new();
            for (i, &lbl) in curr_labels.iter().enumerate() {
                istitch.insert(lbl, mmax + 1 + i as i32);
            }
            mmax += curr_labels.len() as i32;
            let ny = curr.shape()[0];
            let nx = curr.shape()[1];
            for r in 0..ny {
                for c in 0..nx {
                    let v = out[[z + 1, r, c]];
                    if v != 0 {
                        out[[z + 1, r, c]] = *istitch.get(&v).unwrap_or(&0);
                    }
                }
            }
            continue;
        }

        // Compute IoU between curr_labels and prev_labels
        // iou[i][j] = IoU of curr_labels[i] with prev_labels[j]
        let n_curr = curr_labels.len();
        let n_prev = prev_labels.len();
        let mut iou = vec![vec![0.0f32; n_prev]; n_curr];

        // Build reverse maps for index lookup
        let curr_idx: HashMap<i32, usize> = curr_labels.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let prev_idx: HashMap<i32, usize> = prev_labels.iter().enumerate().map(|(i, &v)| (v, i)).collect();

        // Count intersections and unions
        let mut curr_counts = vec![0u64; n_curr];
        let mut prev_counts = vec![0u64; n_prev];
        let mut inter = vec![vec![0u64; n_prev]; n_curr];

        let (ny, nx) = prev.dim();
        for r in 0..ny {
            for c in 0..nx {
                let cv = curr[[r, c]];
                let pv = prev[[r, c]];
                if cv != 0 {
                    if let Some(&ci) = curr_idx.get(&cv) {
                        curr_counts[ci] += 1;
                        if pv != 0 {
                            if let Some(&pi) = prev_idx.get(&pv) {
                                inter[ci][pi] += 1;
                            }
                        }
                    }
                }
                if pv != 0 {
                    if let Some(&pi) = prev_idx.get(&pv) {
                        prev_counts[pi] += 1;
                    }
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

        // For each column (prev label), zero out all but the maximum row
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

        // Apply threshold
        for ci in 0..n_curr {
            for pi in 0..n_prev {
                if iou[ci][pi] < stitch_threshold {
                    iou[ci][pi] = 0.0;
                }
            }
        }

        // Build stitching map for curr labels
        let mut istitch: HashMap<i32, i32> = HashMap::new();
        for ci in 0..n_curr {
            // Find best matching prev label
            let mut best_pi = None;
            let mut best_val = 0.0f32;
            for pi in 0..n_prev {
                if iou[ci][pi] > best_val {
                    best_val = iou[ci][pi];
                    best_pi = Some(pi);
                }
            }
            if let Some(pi) = best_pi {
                // Map to the prev label
                istitch.insert(curr_labels[ci], prev_labels[pi]);
            } else {
                // No match — assign new label
                mmax += 1;
                istitch.insert(curr_labels[ci], mmax);
            }
        }

        // Apply mapping to slice z+1
        for r in 0..ny {
            for c in 0..nx {
                let v = out[[z + 1, r, c]];
                if v != 0 {
                    out[[z + 1, r, c]] = *istitch.get(&v).unwrap_or(&0);
                }
            }
        }
    }

    out
}

/// Compute the median cell diameter from a 2D label mask.
///
/// The diameter of each cell is estimated as `sqrt(area) / (sqrt(pi) / 2)`,
/// which is the diameter of a circle with the same area.  Returns the median
/// across all cells, or 0.0 if there are no cells.
///
/// Mirrors `cellpose.utils.diameters` (returns only the median).
pub fn diameters(masks: &Array2<i32>) -> f64 {
    let mut counts: HashMap<i32, u64> = HashMap::new();
    for &v in masks.iter() {
        if v > 0 {
            *counts.entry(v).or_insert(0) += 1;
        }
    }
    if counts.is_empty() {
        return 0.0;
    }

    let mut areas: Vec<f64> = counts.values().map(|&c| (c as f64).sqrt()).collect();
    areas.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let median = if areas.len() % 2 == 0 {
        let mid = areas.len() / 2;
        (areas[mid - 1] + areas[mid]) / 2.0
    } else {
        areas[areas.len() / 2]
    };

    median / (std::f64::consts::PI.sqrt() / 2.0)
}

/// Convert masks to outlines (boundary pixels).
///
/// A pixel is considered an outline pixel if it belongs to a mask and at least
/// one of its 4-connected neighbors belongs to a different label (including
/// background).
///
/// Returns a boolean array of the same shape where `true` = outline pixel.
pub fn masks_to_outlines(masks: &Array2<i32>) -> Array2<bool> {
    let (nrows, ncols) = masks.dim();
    let mut outlines = Array2::<bool>::default((nrows, ncols));

    for r in 0..nrows {
        for c in 0..ncols {
            let v = masks[[r, c]];
            if v == 0 {
                continue;
            }
            // Check 4-connected neighbors
            let is_edge = r == 0
                || r == nrows - 1
                || c == 0
                || c == ncols - 1
                || masks[[r - 1, c]] != v
                || masks[[r + 1, c]] != v
                || masks[[r, c - 1]] != v
                || masks[[r, c + 1]] != v;
            if is_edge {
                outlines[[r, c]] = true;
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
        let masks = array![
            [1, 1, 0],
            [1, 1, 0],
            [0, 0, 2],
        ];
        let result = remove_small_masks(&masks, 2);
        // Label 2 should be removed, label 1 renumbered to 1
        assert_eq!(result[[0, 0]], 1);
        assert_eq!(result[[2, 2]], 0);
    }

    #[test]
    fn test_remove_small_masks_no_removal() {
        let masks = array![
            [1, 1],
            [2, 2],
        ];
        let result = remove_small_masks(&masks, 1);
        assert!(result.iter().all(|&v| v > 0));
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
    fn test_diameters_single_cell() {
        // 4 pixels → sqrt(4)=2 → median=2 → diam = 2 / (sqrt(pi)/2)
        let masks = array![
            [1, 1],
            [1, 1],
        ];
        let d = diameters(&masks);
        let expected = 2.0 / (std::f64::consts::PI.sqrt() / 2.0);
        assert!((d - expected).abs() < 1e-10);
    }

    #[test]
    fn test_diameters_empty() {
        let masks = Array2::<i32>::zeros((3, 3));
        assert_eq!(diameters(&masks), 0.0);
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
        let slice = array![
            [0, 1, 1],
            [0, 1, 1],
            [0, 0, 0],
        ];
        let mut vol = Array3::<i32>::zeros((3, 3, 3));
        for z in 0..3 {
            vol.slice_mut(s![z, .., ..]).assign(&slice);
        }
        let stitched = stitch3d(&vol, 0.25);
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
        let stitched = stitch3d(&vol, 0.25);
        // They should get different labels
        assert_ne!(stitched[[0, 0, 0]], stitched[[1, 2, 2]]);
        assert!(stitched[[0, 0, 0]] > 0);
        assert!(stitched[[1, 2, 2]] > 0);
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
}
