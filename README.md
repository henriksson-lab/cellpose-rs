# cellpose-rs

Rust translation of [Cellpose](https://github.com/MouseLand/cellpose) — a generalist deep learning model for cell and nucleus segmentation.

* 2026-12-30: CPDINO now runs on Candle by default, and attention is faster on CPU and GPU. Fixed GPU training, which left most of the encoder without gradients; retrain models that were trained on GPU
* 2026-12-29: Updated to Burn 0.23.0-pre.4 and the latest Candle, using our forks. CPDINO is faster on GPU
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

```bash
# Segment all images in a directory
cellpose --dir /path/to/images --save_png
```

See [USAGE.md](USAGE.md) for more command line examples and how to use the
Rust library.

## Benchmarks

Measured 2026-12-30 at commit `5ee00ea` (Candle backend) against Python
Cellpose v4.3 (`9a86c9a`, PyTorch 2.9.0). Rust and Python took turns over three
rounds on a shared machine (load average 45-65 on 40 threads), so absolute times
are inflated. Times are the median evaluation time for one image after a warmup
pass. A ratio above 1 means Rust is slower; it is the median of the three rounds,
with the lowest and highest in brackets.

GPU, 15 runs each:

| Model | Rust time | Python time | Time ratio (range) | Rust peak RSS | Python peak RSS | Cells Rust/Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpsam_v2` | 0.26s | 0.27s | 1.01x (0.88-1.08) | 1622 MiB | 2125 MiB | 44/44 |
| `cpsam` | 0.24s | 0.24s | 1.19x (1.05-1.26) | 1620 MiB | 2126 MiB | 44/44 |
| `cpdino` | 0.49s | 0.41s | 1.20x (1.15-1.21) | 1670 MiB | 2095 MiB | 44/44 |
| `cpdino-vitb` | 0.21s | 0.18s | 1.16x (1.14-1.29) | 804 MiB | 1471 MiB | 40/40 |

CPU, both limited to 8 threads, 3 runs each, so these are rougher:

| Model | Rust time | Python time | Time ratio (range) | Rust peak RSS | Python peak RSS | Cells Rust/Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpsam_v2` | 3.01s | 4.64s | 0.66x (0.63-0.74) | 1285 MiB | 3096 MiB | 44/44 |
| `cpsam` | 2.93s | 3.76s | 0.77x (0.74-0.86) | 1283 MiB | 3096 MiB | 44/44 |
| `cpdino` | 6.33s | 6.52s | 0.97x (0.94-1.01) | 2391 MiB | 3060 MiB | 44/44 |
| `cpdino-vitb` | 2.16s | 1.99s | 1.04x (1.00-1.18) | 703 MiB | 1481 MiB | 40/40 |

The cells matched Python's for every model. The outlines were identical too,
except for one pixel with `cpsam` on CPU.

- Using all cores on a lightly loaded machine has not been measured with this
  version. Python was 3.5-5.9x faster there than a much earlier build.
- Image: `demodata/demo_images/img08.png` (210 x 153 pixels), `--diameter 30`,
  batch size 8, F32. This is a small image; ratios may differ on larger ones.
- Hardware: Quadro RTX 5000 and 2.0 GHz Xeon Gold 6138. Rust used CUDA 13.4,
  PyTorch its bundled CUDA 12.8. RSS is host memory, not GPU memory.
- The CPU has AVX-512, which Rust detects and uses. Without it Rust is slower.

See [BENCHMARKING.md](BENCHMARKING.md) for how to run the benchmarks.

## Citation

If you use this software, please cite the original Cellpose papers:

Pachitariu, M., Rariden, M., & Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv*.

Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods, 18*(1), 100-106.

## License

BSD-3-Clause
