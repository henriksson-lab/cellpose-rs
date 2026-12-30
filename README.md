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

Measured 2026-12-30 at commit `b9ec4c0` (Candle backend) against Python
Cellpose v4.3 (`9a86c9a`, PyTorch 2.9.0). Rust and Python took turns over three
rounds on a shared machine. Times are the median evaluation time for one image
after a warmup pass. A ratio above 1 means Rust is slower; it is the median of
the three rounds, with the lowest and highest in brackets.

GPU, 15 runs each:

| Model | Rust time | Python time | Time ratio (range) | Rust peak RSS | Python peak RSS | Cells Rust/Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpsam_v2` | 0.18s | 0.19s | 1.00x (0.99-1.08) | 1650 MiB | 2139 MiB | 44/44 |
| `cpsam` | 0.19s | 0.19s | 1.02x (1.01-1.03) | 1637 MiB | 2140 MiB | 44/44 |
| `cpdino` | 0.39s | 0.35s | 1.09x (1.00-1.11) | 1687 MiB | 2108 MiB | 44/44 |
| `cpdino-vitb` | 0.17s | 0.16s | 1.05x (0.98-1.05) | 821 MiB | 1483 MiB | 40/40 |

CPU, both limited to 8 threads, 6 runs each:

| Model | Rust time | Python time | Time ratio (range) | Rust peak RSS | Python peak RSS | Cells Rust/Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpsam_v2` | 2.33s | 3.04s | 0.82x (0.72-0.93) | 1287 MiB | 3110 MiB | 44/44 |
| `cpsam` | 2.53s | 3.59s | 0.61x (0.47-0.96) | 1286 MiB | 3110 MiB | 44/44 |
| `cpdino` | 4.52s | 4.01s | 1.13x (1.13-1.15) | 2393 MiB | 3075 MiB | 44/44 |
| `cpdino-vitb` | 1.56s | 1.34s | 1.16x (1.14-1.18) | 704 MiB | 1448 MiB | 40/40 |

CPU, all 40 threads, 6 runs each. These are **rough**, as other jobs were
competing for the cores:

| Model | Rust time | Python time | Time ratio (range) | Rust peak RSS | Python peak RSS | Cells Rust/Python |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpsam_v2` | 3.16s | 3.96s | 0.88x (0.74-1.05) | 1431 MiB | 3107 MiB | 44/44 |
| `cpsam` | 2.68s | 2.60s | 0.96x (0.72-1.21) | 1430 MiB | 3107 MiB | 44/44 |
| `cpdino` | 3.60s | 4.32s | 0.79x (0.78-1.10) | 2441 MiB | 3074 MiB | 44/44 |
| `cpdino-vitb` | 1.75s | 1.15s | 1.51x (1.40-1.53) | 753 MiB | 1521 MiB | 40/40 |

The cells matched Python's for every model. The outlines were identical too,
except for one pixel with `cpsam` on CPU.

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
