# cellpose-rs

Rust translation of [Cellpose](https://github.com/MouseLand/cellpose) — a generalist deep learning model for cell and nucleus segmentation.

* 2026-12-29: Version 0.2.0. Updated to Cellpose v4.3 (upstream commit 9a86c9a). Audit for bugs, UB and panics, with major fixes to training, TIFF reading and evaluation modes; retrain any models trained with earlier versions
* 2026-08-23: Update to latest cellpose. Rewritten for latest Burn. Burn needs upstream patching for performance, so for now linking to my fork. Still await PRs to Candle to be accepted
* 2026-06-28: Vendored candle with 3d support
* 2026-06-27: Each file passes 2 audits. real data testing still needed though
* 2026-06-25: Proper audit is ongoing

## This is an LLM-mediated faithful translation, not the original code

* You can [see how we approach translations here](https://github.com/henriksson-lab/rustification)
* In short, we mostly agree with [this manifesto](https://rewrites.bio/)
* **Check the original GitHub pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug
  reports to the original developers**. Use the Rust translation GitHub issues page instead.
* If this is scientific code and you use it for your research:
  * Please cite the original authors
  * Behavior is not guaranteed to be the same as the original version. Be sure to specify the git commit hash of the Rust translation
  * If you like our translations, feel free to also cite [our preprint](https://doi.org/10.48550/arXiv.2608.13029)

## Features

- Cell and nucleus segmentation in 2D and 3D images
- ViT-SAM (Cellpose-SAM) model architecture via candle
- TIFF and PNG image I/O (including multi-page TIFF stacks)
- Image normalization (percentile-based, tile-based, lowhigh)
- Tiled inference for arbitrarily large images
- Flow field computation and Euler-integration mask reconstruction
- Mask post-processing (hole filling, small mask removal, 3D stitching)
- CLI with the same interface as the Python version
- Usable as a Rust library (`cellpose` crate)

Compatibility note: `save_mpl` writes the Cellpose four-panel summary image using
the same panel data path as Python, but byte-identical matplotlib titles, axes,
spacing, and layout are out of scope for this translation.

**Not included:** GUI, Python bindings, denoise/deblur restoration models, BioImage.IO export helpers, and distributed segmentation helpers.

## Installation

Requires a current stable Rust toolchain. This repository does not currently
declare a minimum supported Rust version.

```bash
# Clone the repository
git clone https://github.com/your-org/cellpose-rs.git
cd cellpose-rs

# CPU-only build
cargo build --release

# CUDA GPU build (requires CUDA toolkit 12+)
cargo build --release --features cuda

# CUDA 13.4 runtime used for local Quadro RTX 5000 validation. The cudarc crate
# does not recognise 13.4 yet, so select its 13.0 bindings
export CUDA_ROOT=/usr/local/cuda-13.4
export CUDARC_CUDA_VERSION=13000
export CUDA_COMPUTE_CAP=75
export PATH="$CUDA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"

# Apple Metal GPU build (macOS only)
cargo build --release --features metal
```

### Model weights

The default model is cached at `~/.cellpose/models/cpsam_v2`, matching
Python's current `cpsam_v2` default. The legacy `cpsam` model is still
available at `~/.cellpose/models/cpsam`. The cache directory can be overridden
with `CELLPOSE_LOCAL_MODELS_PATH`.

To prepare the default model cache:

```bash
cellpose --download_model
```

The CLI and `CellposeModel::new_default(...)` also download the default model
on demand if it is missing.

## Usage

### As a library

#### Basic segmentation

```rust
use std::path::Path;
use cellpose::CellposeModel;
use cellpose::models::EvalParams;
use cellpose::core::Device;
use cellpose::io;

// Load the pretrained model
let model_path = Path::new("/home/user/.cellpose/models/cpsam_v2");
let model = CellposeModel::new(model_path, Device::Cpu, None).unwrap();

// Read an image
let img = io::imread(Path::new("cells.png")).unwrap();

// Run segmentation with default parameters
let params = EvalParams::default();
let output = model.eval(&img, &params).unwrap();

// output.masks: labeled segmentation (0 = background, 1+ = cell IDs)
// output.flows: flow field (2, H, W)
// output.cellprob: cell probability map (H, W)
let num_cells = output.masks.iter().copied().max().unwrap_or(0);
println!("Found {} cells", num_cells);
```

#### Custom parameters

```rust
use cellpose::models::EvalParams;

let params = EvalParams {
    diameter: Some(45.0),          // expected cell diameter in pixels
    flow_threshold: 0.4,           // flow error threshold (higher = more permissive)
    cellprob_threshold: 0.0,       // cell probability threshold
    min_size: 15,                  // remove masks smaller than this (pixels)
    ..Default::default()
};

let output = model.eval(&img, &params).unwrap();
```

#### Flows only (skip mask computation)

```rust
let params = EvalParams {
    compute_masks: false,
    ..Default::default()
};

let output = model.eval(&img, &params).unwrap();
// output.flows and output.cellprob are computed; output.masks is all zeros
```

#### Saving results

```rust
use cellpose::io::{self, SaveMasksOptions};
use std::path::Path;

// Save masks as PNG
let masks_f32 = output.masks.mapv(|v| v as f32);
let options = SaveMasksOptions {
    png: true,
    tif: false,
    suffix: "_cp_masks",
    ..Default::default()
};
io::save_masks(
    Some(&img),
    &masks_f32,
    &[],
    Path::new("cells.png"),  // base filename
    &options,
).unwrap();
// Creates "cells_cp_masks.png"
```

#### Image I/O and transforms

```rust
use cellpose::io;
use cellpose::transforms::{self, NormalizeParams};
use std::path::Path;

// Read an image (supports PNG, JPEG, TIFF including multi-page stacks)
let img = io::imread(Path::new("image.tif")).unwrap();
println!("Shape: {:?}", img.shape()); // e.g. [512, 512, 3]

// Convert to standard format (H, W, 3)
let img = transforms::convert_image(&img, None, None, false).unwrap();

// Normalize (percentile-based, default 1st-99th)
let params = NormalizeParams::default();
let normalized = transforms::normalize_img(&img, &params).unwrap();

// Discover all image files in a directory
let files = io::get_image_files(
    Path::new("/path/to/images"),
    "_masks",    // exclude files ending with this
    None,        // no filename filter
    false,       // don't search subdirectories
).unwrap();

// Save an image
io::imsave(Path::new("output.tif"), &img).unwrap();
```

#### Batch processing

```rust
let files = io::get_image_files(Path::new("data/"), "_masks", None, false).unwrap();
let params = EvalParams::default();

for path in &files {
    let img = io::imread(path).unwrap();
    let output = model.eval(&img, &params).unwrap();
    let n = output.masks.iter().copied().max().unwrap_or(0);
    println!("{}: {} cells", path.display(), n);

    let masks_f32 = output.masks.mapv(|v| v as f32);
    let options = SaveMasksOptions {
        png: true,
        tif: false,
        suffix: "_cp_masks",
        ..Default::default()
    };
    io::save_masks(Some(&img), &masks_f32, &[], path, &options).unwrap();
}
```

#### 3D segmentation

```rust
let stack = io::imread(Path::new("zstack.tif")).unwrap(); // [Z, H, W] or [Z, H, W, C]

let params = EvalParams {
    diameter: Some(30.0),
    stitch_threshold: 0.5,  // IoU threshold for stitching masks across z-slices
    ..Default::default()
};

let output = model.eval_3d(&stack, &params).unwrap();
// output.masks shape: [Z, H, W]
// output.flows shape: [3, Z, H, W] — (dZ, dY, dX)
```

### Command line

```bash
# Segment all images in a directory
cellpose --dir /path/to/images --save_png

# Segment a single image with a specific diameter
cellpose --image_path image.tif --save_tif --diameter 30

# 3D segmentation
cellpose --dir /path/to/stacks --do_3d --save_tif

# Adjust thresholds
cellpose --dir /path/to/images --flow_threshold 0.4 --cellprob_threshold 0.0 --min_size 15

# Use GPU (requires CUDA build and matching CUDA runtime libraries)
cellpose --dir /path/to/images --use_gpu --backend auto --save_png
```

`--backend auto` and `--backend candle` currently select the Candle backend.
`--backend burn` selects the feature-gated Burn prototype when the crate is
built with an executable Burn backend feature. The same selector is available
from Rust as `cellpose::InferenceBackend`.

The Burn prototype is available for backend development:

```bash
cargo test --features burn-flex burn_backend
cargo test -p cellpose-cli --features burn backend_accepts_burn_for_future_feature_gating
```

This verifies Burn weight staging, tensor conversion, and the executable
Flex prototype. `burn_backend::BurnCpsamModel` implements the shared
`InferenceNetwork` contract, and Burn model construction uses the same
backend-neutral CP-SAM checkpoint index as the Candle loader.

Additional compile-checked Burn backend feature sets are available:

```bash
cargo check --features burn-cuda --all-targets
cargo check --features burn-wgpu --all-targets
cargo check --features burn-flex --all-targets
```

Candle remains the recommended GPU backend for normal inference. See
[Benchmarks](#benchmarks) for CPDINO timings on Burn CUDA.

## Project structure

```
Cargo.toml           # Workspace root + library crate (cellpose)
src/
  lib.rs             # Public API re-exports
  error.rs           # Error types
  transforms.rs      # Image normalization, tiling, conversion
  io.rs              # Image I/O (TIFF, PNG), Cellpose result files, ROI output
  core.rs            # Device management, tiled network execution
  dynamics.rs        # Flow diffusion, Euler integration, mask computation
  network.rs         # ViT-SAM neural network (candle)
  models.rs          # CellposeModel API
  utils.rs           # Mask post-processing, hole filling, stitching
  metrics.rs         # Evaluation metrics
  train.rs           # Training pipeline
  plot.rs            # Summary figures, outlines, mask overlays
cellpose-cli/        # CLI binary
  Cargo.toml
  src/main.rs
tests/
  integration_demo_images.rs   # I/O + transforms on real images
  integration_inference.rs     # End-to-end inference tests
orig-cellpose/       # Original Python cellpose (reference)
```

## Benchmarks

Measured 2026-12-29 with version 0.2.0 against Python Cellpose v4.3 (`9a86c9a`,
PyTorch 2.9.0). Times are the median evaluation time for one image, after one
warmup pass (5 runs on GPU, 3 on CPU). A ratio above 1 means Rust is slower or
uses more memory.

| Model | Device | Rust backend | Rust time | Python time | Time ratio | Rust peak RSS | Python peak RSS | RSS ratio | Cells Rust/Python |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpsam_v2` | GPU | Candle | 0.21s | 0.19s | 1.11x | 1610 MiB | 2136 MiB | 0.75x | 44/44 |
| `cpsam` | GPU | Candle | 0.22s | 0.19s | 1.15x | 1610 MiB | 2136 MiB | 0.75x | 44/44 |
| `cpdino` | GPU | Burn CUDA | 0.85s | 0.34s | 2.50x | 2151 MiB | 2107 MiB | 1.02x | 44/44 |
| `cpdino-vitb` | GPU | Burn CUDA | 0.38s | 0.16s | 2.39x | 1263 MiB | 1485 MiB | 0.85x | 40/40 |
| `cpsam_v2` | CPU | Candle | 9.33s | 2.65s | 3.52x | 1400 MiB | 3106 MiB | 0.45x | 44/44 |
| `cpsam` | CPU | Candle | 9.59s | 2.70s | 3.56x | 1392 MiB | 3107 MiB | 0.45x | 44/44 |
| `cpdino` | CPU | Burn Flex | 17.25s | 2.92s | 5.90x | 3268 MiB | 3073 MiB | 1.06x | 44/44 |
| `cpdino-vitb` | CPU | Burn Flex | 6.37s | 1.14s | 5.58x | 1246 MiB | 1471 MiB | 0.85x | 40/40 |

The mask foreground was identical to Python in every row.

- Image: `demodata/demo_images/img08.png` (210 x 153 pixels), `--diameter 30`,
  batch size 8, F32. This is a small image; ratios may differ on larger ones.
- Hardware: Quadro RTX 5000 and 2.0 GHz Xeon Gold 6138. Rust used CUDA 13.4,
  PyTorch its bundled CUDA 12.8. RSS is host memory, not GPU memory.
- The machine was shared with other jobs (load average about 10-20 of 40
  threads), so treat the CPU times as approximate.
- CPDINO on CPU was built with `--features burn-flex-x86-v4-rayon` (needs AVX-512).
- The first Burn CUDA run is much slower than these times, because it compiles
  and tunes GPU kernels.
- Earlier published ratios came partly from single runs without warmup and are
  not comparable with this table.

### Running the benchmarks

Use the matrix benchmark when comparing this port against upstream Python
Cellpose. It runs the same image set through Rust and `orig-cellpose`, records
wall-clock inference time, peak RSS, and cell-count parity, and emits a Markdown
table for README/report updates.

By default the matrix uses `demodata/demo_images/img08.png`, `--diameter 30`,
one warmup pass, three measured runs, and the current built-in models:
`cpsam_v2`, `cpdino`, `cpdino-vitb`, and `cpsam`. `img08.png` is a small real
demo image that keeps full local matrices practical; set
`BENCH_IMAGE=demodata/demo_images/img00.png` or `BENCH_IMAGE_LIST=...` for
larger realism runs. Missing cached model weights are reported as skipped
instead of being downloaded; pass `--allow-downloads` to
`tools/benchmark_matrix.py` if downloads are intended.

CPU-vs-CPU:

```bash
make bench-inference-matrix BENCH_MATRIX_DEVICES=cpu
```

GPU-vs-GPU:

```bash
make bench-inference-matrix BENCH_MATRIX_DEVICES=cuda
```

Full CPU/GPU model matrix:

```bash
make bench-inference-matrix
```

Check that every configured model/device row has real Rust/Python timing, RSS,
and parity values:

```bash
make check-inference-matrix
```

The generated table is written to
`benchmark-results/matrix/README-benchmark.md`; raw per-run JSON files and the
combined `matrix-summary.json` are written beside it. The matrix runner updates
the Markdown and JSON summaries after each Rust/Python row pair, so partial
results survive long or timed-out combinations. The Makefile target resumes
from existing `ok` rows and reruns only missing, failed, skipped, or timed-out
rows, so delete `benchmark-results/matrix/matrix-summary.json` first to measure
everything again. Reported times are per image: the median over runs, averaged
over images. To include mask artifact paths for deeper overlap parity checks, call the
script directly:

```bash
python3 tools/benchmark_matrix.py \
  --image-list demodata/demo5_images.txt \
  --models cpsam_v2,cpdino,cpdino-vitb,cpsam \
  --devices cpu,cuda \
  --mask-artifacts
```

The matrix selects the Rust backend by model/device:

| Model family | Rust CPU | Rust GPU | Python |
| --- | --- | --- | --- |
| `cpsam`, `cpsam_v2` | Candle CPU | Candle CUDA | PyTorch CPU/CUDA |
| `cpdino`, `cpdino-vitb` | Burn Flex | Burn CUDA | PyTorch CPU/CUDA |

Inference time includes tiling, normalization, network forward pass, flow
dynamics, and mask computation. RSS is the process peak resident set size from
the benchmark process. CUDA builds must load the same CUDA runtime libraries
they were built against; on the validation machine this required
`LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64:$LD_LIBRARY_PATH`.

This repository carries local Candle fixes through the `mahogny/candle`
dependency. If CUDA is requested directly through the Rust API and cannot
initialize, model creation returns the CUDA initialization error instead of
silently falling back to CPU.

For single-pair benchmark runs:

```bash
make bench-inference-rust BENCH_MODEL=cpsam BENCH_DEVICE=cuda BENCH_RUST_FEATURES=cuda
make bench-inference-python BENCH_MODEL=cpsam BENCH_DEVICE=cuda
```

To compare saved Rust and Python benchmark JSON files against speed/RSS/parity
gates:

```bash
make compare-inference-benchmarks
```

For local CUDA validation, including actual CUDA model placement:

```bash
make test-cuda-inference
```

## Roadmap

- [x] Phase 1: Image I/O, transforms, normalization, tiling
- [x] Phase 2: Neural network inference (ViT-SAM in candle), flow dynamics, mask computation
- [x] Phase 3: Full CLI (PNG/TIFF/flows/outlines/TXT output, progress bar, GPU support)
- [x] Phase 4: Training pipeline
- [ ] Continue file-by-file translation audits in `TOAUDIT.md`

## Citation

If you use this software, please cite the original Cellpose papers:

Pachitariu, M., Rariden, M., & Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv*.

Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods, 18*(1), 100-106.

## License

BSD-3-Clause
