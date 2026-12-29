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

# CUDA 12.8 runtime used for local Quadro RTX 5000 validation
export CUDA_ROOT=/usr/local/cuda-12.8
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

On the Quadro RTX 5000 / CUDA 12.8 test machine, the real-checkpoint Burn CUDA
prototype runs but is much slower than Candle CUDA, so Candle remains the
recommended GPU backend for normal inference.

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
rows. To include mask artifact paths for deeper overlap parity checks, call the
script directly:

Current benchmark snapshot: see
[`benchmark-results/matrix/README-benchmark.md`](benchmark-results/matrix/README-benchmark.md).
The CPDINO CPU rows use Burn Flex. The original `burn-flex` baseline was much
slower than PyTorch CPU on the same single-image benchmark, and stage timing
localized the gap to the DINO transformer encoder. On `cpdino-vitb`, that
baseline timing split the 12 DINO blocks into roughly 27.6s attention core,
17.4s MLP, 5.0s qkv projection, and 1.6s output projection.
The real CPDINO tile shape is about `[1, 2309, 768]` after the upstream DINO
stride-8 patch embedding. For local x86-64 AVX-512 testing, `--features
burn-flex-x86-v4-rayon` maps to Burn's `x86-v4` kernels and enables Rayon. With
the local Burn Flex naive-attention cutoff and head-parallel naive attention
experiment, the no-timing CPU probe improved `cpdino-vitb` from about 41.0s to
14.4s and `cpdino` from about 114.8s to 32.0s. The tradeoff is higher Rust RSS
from materialized per-head attention score buffers.

For CUDA, use warmed runs when comparing CPDINO. Single cold Burn CUDA runs are
dominated by first-use CubeCL kernel compilation/autotune. With one warmup pass
and three measured passes on `img08.png`, `cpdino-vitb` is 1.73s Rust vs 0.83s
Python and `cpdino` is 3.26s Rust vs 1.26s Python. A PyTorch operator probe at
the actual `cpdino-vitb` token shape shows the remaining gap is mainly Burn
CUDA attention throughput, with linears/MLP also slower; the Rust forward
structure matches the upstream CPDINO flow. A local Burn CubeCL autotune patch
that skips blackbox attention candidates whose stage shape cannot divide the
query sequence reduces the `cpdino-vitb` cold probe from 50.23s to 21.39s while
leaving warmed performance close to baseline at 1.75s.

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
`LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH`.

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
