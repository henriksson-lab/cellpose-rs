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

Measured 2026-12-29 at commit `018c3cd` (Burn 0.23.0-pre.4) against Python
Cellpose v4.3 (`9a86c9a`, PyTorch 2.9.0). Rust and Python took turns over three
rounds on a heavily loaded shared machine (load average 105-120 on 40 threads),
so absolute times are inflated. Times are the median evaluation time for one
image after a warmup pass. A ratio above 1 means Rust is slower or uses more
memory; the range is the lowest and highest ratio of the three rounds.

GPU, 15 runs each:

| Model | Rust backend | Rust time | Python time | Time ratio (range) | Rust peak RSS | Python peak RSS | Cells Rust/Python |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpsam_v2` | Candle | 0.25s | 0.25s | 0.99x (0.87-1.04) | 1669 MiB | 2142 MiB | 44/44 |
| `cpsam` | Candle | 0.25s | 0.26s | 0.97x (0.77-0.98) | 1673 MiB | 2143 MiB | 44/44 |
| `cpdino` | Burn CUDA | 0.65s | 0.40s | 1.61x (1.44-1.71) | 2122 MiB | 2112 MiB | 44/44 |
| `cpdino-vitb` | Burn CUDA | 0.33s | 0.20s | 1.65x (1.32-1.75) | 1302 MiB | 1493 MiB | 40/40 |

CPU, both limited to 8 threads, 3 runs each. These are **rough**: the rounds
disagree too much to rank Rust and Python reliably.

| Model | Rust backend | Rust time | Python time | Time ratio (range) | Rust peak RSS | Python peak RSS | Cells Rust/Python |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpsam_v2` | Candle | 6.48s | 4.82s | 1.35x (0.78-2.01) | 1397 MiB | 3098 MiB | 44/44 |
| `cpsam` | Candle | 6.73s | 7.22s | 0.93x (0.47-1.12) | 1395 MiB | 3095 MiB | 44/44 |
| `cpdino` | Burn Flex | 11.19s | 7.49s | 1.49x (1.17-1.49) | 2638 MiB | 3061 MiB | 44/44 |
| `cpdino-vitb` | Burn Flex | 4.84s | 2.82s | 1.71x (0.81-2.45) | 963 MiB | 1477 MiB | 40/40 |

The mask foreground was identical to Python in every round.

- On a lightly loaded machine using all cores, Python is likely further ahead on
  CPU: an earlier build, before the CPU tuning and the Burn update, was 3.5-5.9x
  slower there. That setup has not been measured again.
- Image: `demodata/demo_images/img08.png` (210 x 153 pixels), `--diameter 30`,
  batch size 8, F32. This is a small image; ratios may differ on larger ones.
- Hardware: Quadro RTX 5000 and 2.0 GHz Xeon Gold 6138. Rust used CUDA 13.4,
  PyTorch its bundled CUDA 12.8. RSS is host memory, not GPU memory.
- CPDINO on CPU was built with `--features burn-flex-x86-v4-rayon` (needs AVX-512).
- The first Burn CUDA run compiles and tunes GPU kernels. It is much slower and
  can use more memory (4.0 GiB for `cpdino`); that peak is left out of the table.

See [BENCHMARKING.md](BENCHMARKING.md) for how to run the benchmarks.

## Citation

If you use this software, please cite the original Cellpose papers:

Pachitariu, M., Rariden, M., & Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv*.

Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods, 18*(1), 100-106.

## License

BSD-3-Clause
