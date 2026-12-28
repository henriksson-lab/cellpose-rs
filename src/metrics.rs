//! Evaluation metrics ported from `cellpose.metrics`.
//!
//! Implemented: mask IoUs, average precision, aggregated Jaccard index, and
//! the internal IoU table, and boundary scores.

use ndarray::Array2;

use crate::error::{CellposeError, Result};

pub type AveragePrecision = (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>);
pub type AveragePrecisionSingle = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Return best-matched IoU per true mask and the matched predicted label.
///
/// The returned `preds` vector is 1-based like Python Cellpose: `0` means no
/// matched prediction for that true label.
pub fn mask_ious(
    masks_true: &Array2<i32>,
    masks_pred: &Array2<i32>,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let full_iou = intersection_over_union(masks_true, masks_pred)?;
    let n_true = max_label(masks_true);
    let n_pred = max_label(masks_pred);
    let iou = submatrix_without_background(&full_iou, n_true, n_pred);
    let n_min = n_true.min(n_pred);

    let mut iout = vec![0.0f32; n_true];
    let mut preds = vec![0usize; n_true];
    if n_min == 0 {
        return Ok((iout, preds));
    }

    let costs = costs_for_iou(&iou, 0.5);
    for (true_ind, pred_ind) in linear_sum_assignment(&costs) {
        if true_ind < n_true && pred_ind < n_pred {
            iout[true_ind] = iou[true_ind][pred_ind];
            preds[true_ind] = pred_ind + 1;
        }
    }

    Ok((iout, preds))
}

/// Average precision: `TP / (TP + FP + FN)` for each mask pair and threshold.
pub fn average_precision(
    masks_true: &[Array2<i32>],
    masks_pred: &[Array2<i32>],
    threshold: &[f32],
) -> Result<AveragePrecision> {
    if masks_true.len() != masks_pred.len() {
        return Err(CellposeError::Shape(
            "metrics.average_precision requires len(masks_true)==len(masks_pred)".into(),
        ));
    }

    let mut ap = vec![vec![0.0; threshold.len()]; masks_true.len()];
    let mut tp = vec![vec![0.0; threshold.len()]; masks_true.len()];
    let mut fp = vec![vec![0.0; threshold.len()]; masks_true.len()];
    let mut fn_ = vec![vec![0.0; threshold.len()]; masks_true.len()];

    for n in 0..masks_true.len() {
        let n_true = unique_count_minus_background(&masks_true[n]) as f32;
        let n_pred = unique_count_minus_background(&masks_pred[n]) as f32;
        if n_pred > 0.0 {
            // Scores do not depend on label values; compact them to bound the table.
            let truth = compact_labels(&masks_true[n]);
            let pred = compact_labels(&masks_pred[n]);
            let full_iou = intersection_over_union(&truth, &pred)?;
            let iou = submatrix_without_background(&full_iou, max_label(&truth), max_label(&pred));
            for (k, &th) in threshold.iter().enumerate() {
                tp[n][k] = true_positive(&iou, th) as f32;
            }
        }
        for k in 0..threshold.len() {
            fp[n][k] = n_pred - tp[n][k];
            fn_[n][k] = n_true - tp[n][k];
            let denom = tp[n][k] + fp[n][k] + fn_[n][k];
            ap[n][k] = tp[n][k] / denom;
        }
    }

    Ok((ap, tp, fp, fn_))
}

/// Single-mask convenience matching Python's non-list `average_precision` return shape.
///
/// Python unwraps the leading image axis when `masks_true`/`masks_pred` are
/// arrays instead of lists. Rust keeps the list API in [`average_precision`],
/// and this helper exposes the corresponding one-dimensional tuple.
pub fn average_precision_single(
    masks_true: &Array2<i32>,
    masks_pred: &Array2<i32>,
    threshold: &[f32],
) -> Result<AveragePrecisionSingle> {
    let (mut ap, mut tp, mut fp, mut fn_) =
        average_precision(&[masks_true.clone()], &[masks_pred.clone()], threshold)?;
    Ok((
        ap.pop().unwrap_or_default(),
        tp.pop().unwrap_or_default(),
        fp.pop().unwrap_or_default(),
        fn_.pop().unwrap_or_default(),
    ))
}

/// AJI = intersection of all matched masks divided by foreground union.
pub fn aggregated_jaccard_index(
    masks_true: &[Array2<i32>],
    masks_pred: &[Array2<i32>],
) -> Result<Vec<f32>> {
    if masks_true.len() != masks_pred.len() {
        return Err(CellposeError::Shape(
            "metrics.aggregated_jaccard_index requires equal-length inputs".into(),
        ));
    }

    let mut aji = vec![0.0; masks_true.len()];
    for n in 0..masks_true.len() {
        let truth = compact_labels(&masks_true[n]);
        let pred = compact_labels(&masks_pred[n]);
        let (_, preds) = mask_ious(&truth, &pred)?;
        let overlap = label_overlap(&truth, &pred)?;
        let union = masks_true[n]
            .iter()
            .zip(masks_pred[n].iter())
            .filter(|(&t, &p)| t > 0 || p > 0)
            .count();
        if union == 0 {
            aji[n] = f32::NAN;
            continue;
        }
        let mut matched_overlap = 0usize;
        for (true_zero, &pred_label) in preds.iter().enumerate() {
            if pred_label > 0 {
                matched_overlap += overlap[true_zero + 1][pred_label];
            }
        }
        aji[n] = matched_overlap as f32 / union as f32;
    }
    Ok(aji)
}

/// Calculate boundary precision, recall, and F-score.
pub fn boundary_scores(
    masks_true: &[Array2<i32>],
    masks_pred: &[Array2<i32>],
    scales: &[f32],
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>)> {
    if masks_true.len() != masks_pred.len() {
        return Err(CellposeError::Shape(
            "metrics.boundary_scores requires equal-length inputs".into(),
        ));
    }

    let diams: Vec<f64> = masks_true.iter().map(crate::utils::diameter).collect();
    let mut precision = vec![vec![0.0f32; masks_true.len()]; scales.len()];
    let mut recall = vec![vec![0.0f32; masks_true.len()]; scales.len()];
    let mut fscore = vec![vec![0.0f32; masks_true.len()]; scales.len()];

    for (j, &scale) in scales.iter().enumerate() {
        for n in 0..masks_true.len() {
            if masks_true[n].dim() != masks_pred[n].dim() {
                return Err(CellposeError::Shape(
                    "masks_true and masks_pred shapes must match".into(),
                ));
            }

            let diam = f64::max(1.0, scale as f64 * diams[n]);
            let filt_radius = diam.ceil() as usize;
            let (rs, _, _) = crate::utils::circle_mask([filt_radius, filt_radius]);
            let filt = rs.mapv(|r| r <= diam);

            let otrue = crate::utils::masks_to_outlines(&masks_true[n]);
            let otrue = convolve_bool_sum_reflect(&otrue, &filt);
            let opred = crate::utils::masks_to_outlines(&masks_pred[n]);
            let opred = convolve_bool_sum_reflect(&opred, &filt);

            let mut tp = 0usize;
            let mut fp = 0usize;
            let mut fn_ = 0usize;
            for (&t, &p) in otrue.iter().zip(opred.iter()) {
                // Python convolves bool arrays, so a count saturates to `True`.
                let t = t > 0;
                let p = p > 0;
                if t && p {
                    tp += 1;
                } else if !t && p {
                    fp += 1;
                } else if t && !p {
                    fn_ += 1;
                }
            }

            precision[j][n] = if tp + fp > 0 {
                tp as f32 / (tp + fp) as f32
            } else {
                f32::NAN
            };
            recall[j][n] = if tp + fn_ > 0 {
                tp as f32 / (tp + fn_) as f32
            } else {
                f32::NAN
            };
        }

        for n in 0..masks_true.len() {
            fscore[j][n] = 2.0 * precision[j][n] * recall[j][n] / (precision[j][n] + recall[j][n]);
        }
    }

    Ok((precision, recall, fscore))
}

/// Rust-style public equivalent of Python's `_intersection_over_union`.
pub fn intersection_over_union(
    masks_true: &Array2<i32>,
    masks_pred: &Array2<i32>,
) -> Result<Vec<Vec<f32>>> {
    let overlap = label_overlap(masks_true, masks_pred)?;
    let rows = overlap.len();
    let cols = overlap.first().map_or(0, Vec::len);
    let mut n_pixels_true = vec![0usize; rows];
    let mut n_pixels_pred = vec![0usize; cols];
    for r in 0..rows {
        for c in 0..cols {
            n_pixels_true[r] += overlap[r][c];
            n_pixels_pred[c] += overlap[r][c];
        }
    }

    let mut iou = vec![vec![0.0f32; cols]; rows];
    for r in 0..rows {
        for c in 0..cols {
            let denom = n_pixels_true[r] + n_pixels_pred[c] - overlap[r][c];
            if denom > 0 {
                iou[r][c] = overlap[r][c] as f32 / denom as f32;
            }
        }
    }
    Ok(iou)
}

/// Python-compatible alias for [`intersection_over_union`].
pub fn _intersection_over_union(
    masks_true: &Array2<i32>,
    masks_pred: &Array2<i32>,
) -> Result<Vec<Vec<f32>>> {
    intersection_over_union(masks_true, masks_pred)
}

/// Rust-style public equivalent of Python's `_label_overlap`.
pub fn label_overlap(
    masks_true: &Array2<i32>,
    masks_pred: &Array2<i32>,
) -> Result<Vec<Vec<usize>>> {
    if masks_true.len() != masks_pred.len() {
        return Err(CellposeError::Shape(
            "masks_true.size != masks_pred.size".into(),
        ));
    }
    if masks_true.iter().any(|&v| v < 0) || masks_pred.iter().any(|&v| v < 0) {
        return Err(CellposeError::Shape(
            "mask labels must be non-negative integers".into(),
        ));
    }

    let n_true = max_label(masks_true);
    let n_pred = max_label(masks_pred);
    let mut overlap = vec![vec![0usize; n_pred + 1]; n_true + 1];
    for (&t, &p) in masks_true.iter().zip(masks_pred.iter()) {
        overlap[t as usize][p as usize] += 1;
    }
    Ok(overlap)
}

/// Python-compatible alias for [`label_overlap`].
pub fn _label_overlap(
    masks_true: &Array2<i32>,
    masks_pred: &Array2<i32>,
) -> Result<Vec<Vec<usize>>> {
    label_overlap(masks_true, masks_pred)
}

/// Rust-style public equivalent of Python's `_true_positive`.
pub fn true_positive(iou: &[Vec<f32>], threshold: f32) -> usize {
    if iou.is_empty() || iou[0].is_empty() {
        return 0;
    }
    let costs = costs_for_iou(iou, threshold);
    linear_sum_assignment(&costs)
        .into_iter()
        .filter(|&(r, c)| iou[r][c] >= threshold)
        .count()
}

/// Python-compatible alias for [`true_positive`].
pub fn _true_positive(iou: &[Vec<f32>], threshold: f32) -> usize {
    true_positive(iou, threshold)
}

fn costs_for_iou(iou: &[Vec<f32>], threshold: f32) -> Vec<Vec<f64>> {
    let n_min = iou.len().min(iou[0].len()).max(1) as f64;
    iou.iter()
        .map(|row| {
            row.iter()
                .map(|&v| {
                    let hit = if v >= threshold { 1.0 } else { 0.0 };
                    -hit - v as f64 / (2.0 * n_min)
                })
                .collect()
        })
        .collect()
}

fn submatrix_without_background(iou: &[Vec<f32>], n_true: usize, n_pred: usize) -> Vec<Vec<f32>> {
    (0..n_true)
        .map(|r| (0..n_pred).map(|c| iou[r + 1][c + 1]).collect())
        .collect()
}

/// Renumber positive labels to `1..=n`, leaving other values (which
/// `label_overlap` rejects) untouched.
fn compact_labels(masks: &Array2<i32>) -> Array2<i32> {
    let mut labels: Vec<i32> = masks.iter().copied().filter(|&v| v > 0).collect();
    labels.sort_unstable();
    labels.dedup();
    masks.mapv(|v| match labels.binary_search(&v) {
        Ok(i) => i as i32 + 1,
        Err(_) => v,
    })
}

fn max_label(masks: &Array2<i32>) -> usize {
    masks.iter().copied().max().unwrap_or(0).max(0) as usize
}

fn unique_count_minus_background(masks: &Array2<i32>) -> usize {
    let mut labels: Vec<i32> = masks.iter().copied().collect();
    labels.sort_unstable();
    labels.dedup();
    labels.len().saturating_sub(1)
}

fn convolve_bool_sum_reflect(input: &Array2<bool>, filter: &Array2<bool>) -> Array2<u32> {
    let (h, w) = input.dim();
    let (fh, fw) = filter.dim();
    let cy = fh as isize / 2;
    let cx = fw as isize / 2;
    let mut out = Array2::<u32>::zeros((h, w));

    for y in 0..h {
        for x in 0..w {
            let mut sum = 0u32;
            for fy in 0..fh {
                for fx in 0..fw {
                    if !filter[[fy, fx]] {
                        continue;
                    }
                    let iy = reflect_index(y as isize + fy as isize - cy, h);
                    let ix = reflect_index(x as isize + fx as isize - cx, w);
                    if input[[iy, ix]] {
                        sum += 1;
                    }
                }
            }
            out[[y, x]] = sum;
        }
    }

    out
}

fn reflect_index(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }

    let len = len as isize;
    while idx < 0 || idx >= len {
        if idx < 0 {
            idx = -idx - 1;
        } else {
            idx = 2 * len - idx - 1;
        }
    }
    idx as usize
}

/// Rectangular linear-sum assignment for minimization.
fn linear_sum_assignment(cost: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let rows = cost.len();
    let cols = cost.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    if rows <= cols {
        hungarian_rows_le_cols(cost)
    } else {
        let mut transposed = vec![vec![0.0; rows]; cols];
        for r in 0..rows {
            for c in 0..cols {
                transposed[c][r] = cost[r][c];
            }
        }
        hungarian_rows_le_cols(&transposed)
            .into_iter()
            .map(|(c, r)| (r, c))
            .collect()
    }
}

fn hungarian_rows_le_cols(cost: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let n = cost.len();
    let m = cost[0].len();
    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0;
            for j in 1..=m {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut assignment = Vec::with_capacity(n);
    for j in 1..=m {
        if p[j] != 0 {
            assignment.push((p[j] - 1, j - 1));
        }
    }
    assignment.sort_unstable();
    assignment
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn average_precision_counts_splits_like_cellpose() {
        let true_masks = array![[1, 1, 0], [0, 2, 2]];
        let pred_masks = array![[1, 1, 0], [0, 3, 3]];
        let (ap, tp, fp, fn_) =
            average_precision(&[true_masks], &[pred_masks], &[0.5, 0.75]).unwrap();
        assert_eq!(tp, vec![vec![2.0, 2.0]]);
        assert_eq!(fp, vec![vec![0.0, 0.0]]);
        assert_eq!(fn_, vec![vec![0.0, 0.0]]);
        assert_eq!(ap, vec![vec![1.0, 1.0]]);
    }

    #[test]
    fn average_precision_penalizes_unmatched_masks() {
        let true_masks = array![[1, 1, 0], [0, 2, 2]];
        let pred_masks = array![[1, 0, 0], [0, 3, 0]];
        let (ap, tp, fp, fn_) = average_precision(&[true_masks], &[pred_masks], &[0.75]).unwrap();
        assert_eq!(tp, vec![vec![0.0]]);
        assert_eq!(fp, vec![vec![2.0]]);
        assert_eq!(fn_, vec![vec![2.0]]);
        assert_eq!(ap, vec![vec![0.0]]);
    }

    #[test]
    fn average_precision_single_returns_python_non_list_shape() {
        let true_masks = array![[1, 1, 0], [0, 2, 2]];
        let pred_masks = array![[1, 1, 0], [0, 3, 3]];
        let (ap, tp, fp, fn_) =
            average_precision_single(&true_masks, &pred_masks, &[0.5, 0.75]).unwrap();

        assert_eq!(tp, vec![2.0, 2.0]);
        assert_eq!(fp, vec![0.0, 0.0]);
        assert_eq!(fn_, vec![0.0, 0.0]);
        assert_eq!(ap, vec![1.0, 1.0]);
    }

    #[test]
    fn average_precision_uses_python_unique_minus_background_count() {
        let true_masks = array![[1, 1], [2, 2]];
        let pred_masks = array![[1, 1], [2, 2]];
        let (_ap, tp, fp, fn_) = average_precision(&[true_masks], &[pred_masks], &[0.5]).unwrap();
        assert_eq!(tp, vec![vec![2.0]]);
        assert_eq!(fp, vec![vec![-1.0]]);
        assert_eq!(fn_, vec![vec![-1.0]]);
    }

    #[test]
    fn mask_ious_returns_one_based_prediction_labels() {
        let true_masks = array![[1, 1, 0], [0, 2, 2]];
        let pred_masks = array![[5, 5, 0], [0, 7, 7]];
        let (ious, preds) = mask_ious(&true_masks, &pred_masks).unwrap();
        assert_eq!(ious, vec![1.0, 1.0]);
        assert_eq!(preds, vec![5, 7]);

        let pred_masks = array![[1, 1, 0], [0, 2, 2]];
        let (ious, preds) = mask_ious(&true_masks, &pred_masks).unwrap();
        assert_eq!(ious, vec![1.0, 1.0]);
        assert_eq!(preds, vec![1, 2]);
    }

    #[test]
    fn boundary_scores_match_python() {
        let masks = array![[0, 1], [0, 1]];
        let (precision, recall, fscore) =
            boundary_scores(&[masks.clone()], &[masks], &[1.0]).unwrap();
        assert_eq!(precision[0][0], 1.0);
        assert_eq!(recall[0][0], 1.0);
        assert_eq!(fscore[0][0], 1.0);
    }

    #[test]
    fn scores_accept_huge_sparse_labels() {
        let truth = array![[1, 1, 0], [0, i32::MAX, i32::MAX]];
        let pred = array![[i32::MAX, i32::MAX, 0], [0, 7, 7]];
        let (ap, ..) = average_precision(&[truth.clone()], &[pred.clone()], &[0.5]).unwrap();
        assert_eq!(ap[0][0], 1.0);
        assert_eq!(aggregated_jaccard_index(&[truth], &[pred]).unwrap(), [1.0]);
    }

    #[test]
    fn aggregated_jaccard_index_empty_union_is_nan_like_python() {
        let masks = Array2::<i32>::zeros((2, 2));
        let aji = aggregated_jaccard_index(&[masks.clone()], &[masks]).unwrap();
        assert!(aji[0].is_nan());
    }
}
