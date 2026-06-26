#!/usr/bin/env python3
"""Performance benchmarks for Python cellpose — same operations as Rust benches."""

import time
import numpy as np
import sys

def make_synthetic_masks(h, w, n_cells):
    """Generate circular cell masks matching Rust benchmark."""
    masks = np.zeros((h, w), dtype=np.int32)
    radius = int(min(h, w) / np.sqrt(n_cells) / 3.0)
    cols = int(np.ceil(np.sqrt(n_cells)))
    rows = (n_cells + cols - 1) // cols
    step_y = h // (rows + 1)
    step_x = w // (cols + 1)

    label = 1
    yy, xx = np.mgrid[:h, :w]
    for r in range(rows):
        for c in range(cols):
            if label > n_cells:
                break
            cy = (r + 1) * step_y
            cx = (c + 1) * step_x
            dist = (yy - cy)**2 + (xx - cx)**2
            masks[dist <= radius**2] = label
            label += 1
    return masks

def make_synthetic_flows(masks):
    """Generate flow field pointing toward cell centers."""
    h, w = masks.shape
    dp = np.zeros((2, h, w), dtype=np.float32)
    cellprob = np.zeros((h, w), dtype=np.float32)

    labels = np.unique(masks)
    labels = labels[labels > 0]

    for l in labels:
        ys, xs = np.where(masks == l)
        cy, cx = ys.mean(), xs.mean()
        dy = cy - ys.astype(np.float32)
        dx = cx - xs.astype(np.float32)
        mag = np.sqrt(dy**2 + dx**2)
        mag[mag < 1e-6] = 1e-6
        dp[0, ys, xs] = dy / mag
        dp[1, ys, xs] = dx / mag
        cellprob[ys, xs] = 1.0

    return dp, cellprob

def timeit(func, *args, n_runs=5, warmup=1, **kwargs):
    """Time a function, return median time in ms."""
    for _ in range(warmup):
        func(*args, **kwargs)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        func(*args, **kwargs)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)
    times.sort()
    return times[len(times) // 2]  # median

def bench_dynamics():
    """Benchmark dynamics functions."""
    try:
        from cellpose import dynamics
    except ImportError:
        print("SKIP dynamics benchmarks: cellpose not installed")
        return {}

    results = {}
    sizes = [(256, 256, 20), (512, 512, 80), (1024, 1024, 300)]

    for h, w, n_cells in sizes:
        tag = f"{h}x{w}_{n_cells}cells"
        masks = make_synthetic_masks(h, w, n_cells)
        dp, cellprob = make_synthetic_flows(masks)

        # follow_flows
        inds = np.nonzero(cellprob > 0.0)

        t = timeit(dynamics.follow_flows, dp, inds, niter=200, n_runs=3)
        results[f"follow_flows/{tag}"] = t

        # compute_masks
        t = timeit(dynamics.compute_masks, dp, cellprob, niter=200,
                   cellprob_threshold=0.0, flow_threshold=0.4,
                   min_size=15, max_size_fraction=0.4, n_runs=3)
        results[f"compute_masks/{tag}"] = t

        # masks_to_flows
        t = timeit(dynamics.masks_to_flows_gpu, masks, n_runs=3)
        results[f"masks_to_flows/{tag}"] = t

    return results

def bench_utils():
    """Benchmark utils functions."""
    try:
        from cellpose import utils
    except ImportError:
        print("SKIP utils benchmarks: cellpose not installed")
        return {}

    results = {}
    sizes = [(256, 256, 20), (512, 512, 80), (1024, 1024, 300)]

    for h, w, n_cells in sizes:
        tag = f"{h}x{w}_{n_cells}cells"
        masks = make_synthetic_masks(h, w, n_cells)

        t = timeit(utils.fill_holes_and_remove_small_masks, masks, min_size=15, n_runs=5)
        results[f"fill_holes_remove_small/{tag}"] = t

        t = timeit(utils.diameters, masks, n_runs=5)
        results[f"diameters/{tag}"] = t

    return results

def bench_transforms():
    """Benchmark transforms functions."""
    try:
        from cellpose import transforms
    except ImportError:
        print("SKIP transforms benchmarks: cellpose not installed")
        return {}

    results = {}
    sizes = [(256, 256), (512, 512), (1024, 1024)]

    for h, w in sizes:
        tag = f"{h}x{w}"
        c, y, x = np.indices((3, h, w))
        img = ((c * 17 + y * 31 + x * 7) % 256).astype(np.float32)

        t = timeit(transforms.make_tiles, img, bsize=224, augment=False,
                   tile_overlap=0.1, n_runs=5)
        results[f"make_tiles/{tag}"] = t

        t = timeit(transforms.normalize_img, img.transpose(1, 2, 0),
                   normalize=True, norm3D=False, invert=False, n_runs=5)
        results[f"normalize_img/{tag}"] = t

        from cv2 import resize, INTER_LINEAR
        yy, xx = np.indices((h, w))
        img_2d = ((yy * 31 + xx * 7) % 256).astype(np.float32)
        t = timeit(resize, img_2d, (w // 2, h // 2), interpolation=INTER_LINEAR, n_runs=5)
        results[f"resize_image_2d/{tag}_to_half"] = t

    return results

def main():
    print("=" * 70)
    print("Python Cellpose Benchmark")
    print("=" * 70)

    all_results = {}

    print("\n--- dynamics ---")
    r = bench_dynamics()
    all_results.update(r)
    for k, v in r.items():
        print(f"  {k:50s}  {v:10.2f} ms")

    print("\n--- utils ---")
    r = bench_utils()
    all_results.update(r)
    for k, v in r.items():
        print(f"  {k:50s}  {v:10.2f} ms")

    print("\n--- transforms ---")
    r = bench_transforms()
    all_results.update(r)
    for k, v in r.items():
        print(f"  {k:50s}  {v:10.2f} ms")

    print(f"\nTotal benchmarks run: {len(all_results)}")

if __name__ == "__main__":
    main()
