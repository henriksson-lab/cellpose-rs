//! Performance benchmarks for cellpose-rs computational kernels.
//!
//! Benchmarks the same operations as bench_python.py for comparison.

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use ndarray::{Array2, Array3};

/// Generate a synthetic labeled mask image with `n_cells` circular cells.
fn make_synthetic_masks(h: usize, w: usize, n_cells: usize) -> Array2<i32> {
    let mut masks = Array2::<i32>::zeros((h, w));
    let radius = ((h.min(w) as f64) / (n_cells as f64).sqrt() / 3.0) as i32;

    let cols = (n_cells as f64).sqrt().ceil() as usize;
    let rows = (n_cells + cols - 1) / cols;
    let step_y = h / (rows + 1);
    let step_x = w / (cols + 1);

    let mut label = 1;
    for r in 0..rows {
        for c in 0..cols {
            if label > n_cells as i32 {
                break;
            }
            let cy = (r + 1) * step_y;
            let cx = (c + 1) * step_x;
            for yi in 0..h {
                for xi in 0..w {
                    let dy = yi as i32 - cy as i32;
                    let dx = xi as i32 - cx as i32;
                    if dy * dy + dx * dx <= radius * radius {
                        masks[[yi, xi]] = label;
                    }
                }
            }
            label += 1;
        }
    }
    masks
}

/// Generate a synthetic flow field pointing inward toward cell centers.
fn make_synthetic_flows(masks: &Array2<i32>) -> (Array3<f32>, Array2<f32>) {
    let (h, w) = masks.dim();
    let mut dp = Array3::<f32>::zeros((2, h, w));
    let mut cellprob = Array2::<f32>::zeros((h, w));

    // Compute centers
    let max_label = *masks.iter().max().unwrap_or(&0);
    let mut cx = vec![0.0f64; max_label as usize + 1];
    let mut cy = vec![0.0f64; max_label as usize + 1];
    let mut count = vec![0usize; max_label as usize + 1];

    for yi in 0..h {
        for xi in 0..w {
            let l = masks[[yi, xi]] as usize;
            if l > 0 {
                cy[l] += yi as f64;
                cx[l] += xi as f64;
                count[l] += 1;
            }
        }
    }
    for l in 1..=max_label as usize {
        if count[l] > 0 {
            cy[l] /= count[l] as f64;
            cx[l] /= count[l] as f64;
        }
    }

    // Create flow field pointing to centers
    for yi in 0..h {
        for xi in 0..w {
            let l = masks[[yi, xi]] as usize;
            if l > 0 {
                let dy = cy[l] as f32 - yi as f32;
                let dx = cx[l] as f32 - xi as f32;
                let mag = (dy * dy + dx * dx).sqrt().max(1e-6);
                dp[[0, yi, xi]] = dy / mag;
                dp[[1, yi, xi]] = dx / mag;
                cellprob[[yi, xi]] = 1.0;
            }
        }
    }

    (dp, cellprob)
}

fn bench_dynamics(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamics");
    group.sample_size(10);

    for &(h, w, n_cells) in &[(256, 256, 20), (512, 512, 80), (1024, 1024, 300)] {
        let masks = make_synthetic_masks(h, w, n_cells);
        let (dp, cellprob) = make_synthetic_flows(&masks);

        // Benchmark follow_flows (Euler integration)
        let inds: Vec<(usize, usize)> = {
            let mut v = Vec::new();
            for yi in 0..h {
                for xi in 0..w {
                    if cellprob[[yi, xi]] > 0.0 {
                        v.push((yi, xi));
                    }
                }
            }
            v
        };

        group.bench_with_input(
            BenchmarkId::new("follow_flows", format!("{}x{}_{}cells", h, w, n_cells)),
            &(&dp, &inds),
            |b, &(dp, inds)| {
                b.iter(|| {
                    cellpose::dynamics::follow_flows(black_box(dp), black_box(inds), 200)
                })
            },
        );

        // Benchmark compute_masks (full pipeline)
        group.bench_with_input(
            BenchmarkId::new("compute_masks", format!("{}x{}_{}cells", h, w, n_cells)),
            &(&dp, &cellprob),
            |b, &(dp, cellprob)| {
                b.iter(|| {
                    cellpose::dynamics::compute_masks(
                        black_box(dp),
                        black_box(cellprob),
                        200, 0.0, 0.4, 15, 0.4,
                    )
                })
            },
        );

        // Benchmark masks_to_flows (diffusion)
        group.bench_with_input(
            BenchmarkId::new("masks_to_flows", format!("{}x{}_{}cells", h, w, n_cells)),
            &masks,
            |b, masks| {
                b.iter(|| {
                    cellpose::dynamics::masks_to_flows(black_box(masks))
                })
            },
        );
    }

    group.finish();
}

fn bench_utils(c: &mut Criterion) {
    let mut group = c.benchmark_group("utils");
    group.sample_size(10);

    for &(h, w, n_cells) in &[(256, 256, 20), (512, 512, 80), (1024, 1024, 300)] {
        let masks = make_synthetic_masks(h, w, n_cells);

        group.bench_with_input(
            BenchmarkId::new("fill_holes_remove_small", format!("{}x{}_{}cells", h, w, n_cells)),
            &masks,
            |b, masks| {
                b.iter(|| {
                    cellpose::utils::fill_holes_and_remove_small_masks(black_box(masks), 15)
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("diameters", format!("{}x{}_{}cells", h, w, n_cells)),
            &masks,
            |b, masks| {
                b.iter(|| {
                    cellpose::utils::diameters(black_box(masks))
                })
            },
        );
    }

    group.finish();
}

fn bench_transforms(c: &mut Criterion) {
    let mut group = c.benchmark_group("transforms");
    group.sample_size(10);

    for &(h, w) in &[(256, 256), (512, 512), (1024, 1024)] {
        // Create a random-ish image
        let img = ndarray::Array3::<f32>::from_shape_fn((3, h, w), |(c, y, x)| {
            ((c * 17 + y * 31 + x * 7) % 256) as f32
        });

        group.bench_with_input(
            BenchmarkId::new("make_tiles", format!("{}x{}", h, w)),
            &img,
            |b, img| {
                b.iter(|| {
                    cellpose::transforms::make_tiles(black_box(img), 224, false, 0.1)
                })
            },
        );

        let img_dyn = img.clone().into_dyn();
        let params = cellpose::transforms::NormalizeParams::default();
        group.bench_with_input(
            BenchmarkId::new("normalize_img", format!("{}x{}", h, w)),
            &(&img_dyn, &params),
            |b, &(img, params)| {
                b.iter(|| {
                    cellpose::transforms::normalize_img(black_box(img), black_box(params))
                })
            },
        );

        let img_2d = ndarray::Array2::<f32>::from_shape_fn((h, w), |(y, x)| {
            ((y * 31 + x * 7) % 256) as f32
        });
        group.bench_with_input(
            BenchmarkId::new("resize_image_2d", format!("{}x{}_to_half", h, w)),
            &img_2d,
            |b, img| {
                b.iter(|| {
                    cellpose::transforms::resize_image_2d(black_box(img), h / 2, w / 2)
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_dynamics, bench_utils, bench_transforms);
criterion_main!(benches);
