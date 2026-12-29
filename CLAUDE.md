# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Rust port of [Cellpose](https://github.com/MouseLand/cellpose), a deep learning-based cell/nucleus segmentation tool. No GUI, no Python bindings. Provides both a library crate and a CLI binary. Neural network backend: candle (Hugging Face pure-Rust ML framework).

The original Python codebase is in `orig-cellpose/` as reference.

## Build Commands

```bash
make check                           # offline all-target workspace check
make test                            # offline library + CLI tests
make verify                          # fmt, diff check, tests, integration gates
CARGO_TARGET_DIR=/tmp/cellpose-rs-target cargo test --offline test_name
CARGO_TARGET_DIR=/tmp/cellpose-rs-target cargo run --offline -p cellpose-cli -- --help
```

## Workspace Structure

```
Cargo.toml         # workspace root + library crate (cellpose)
src/
  lib.rs           # module declarations, re-exports
  error.rs         # CellposeError, Result type
  transforms.rs    # image normalization, tiling, conversion, resizing
  io.rs            # image I/O (TIFF, PNG), file discovery
  core.rs          # device management, tiled network execution
  dynamics.rs      # flow diffusion, Euler integration, mask computation
  network.rs       # ViT-SAM architecture in candle
  cpdino.rs        # CPDINO (DINOv3 ViT) inference in candle
  models.rs        # CellposeModel pub API (2D + 3D inference)
  utils.rs         # mask post-processing, hole filling, stitching
  metrics.rs       # evaluation metrics
  train.rs         # training pipeline
  plot.rs          # summary figures, outlines, mask overlays
cellpose-cli/      # binary crate
  Cargo.toml
  src/main.rs      # clap-based CLI with Python-style flags
tests/
  integration_demo_images.rs  # I/O + transforms on real demo images
  integration_inference.rs    # end-to-end inference tests (requires model weights)
```

## Module Mapping: Python → Rust

| Python | Rust | Status |
|--------|------|--------|
| `transforms.py` | `transforms.rs` | Implemented |
| `io.py` | `io.rs` | Implemented |
| `models.py` | `models.rs` | Implemented (2D and 3D eval paths) |
| `vit_sam.py` | `network.rs` | Implemented |
| `core.py` | `core.rs` | Implemented (run_net, run_3d) |
| `dynamics.py` | `dynamics.rs` | Implemented |
| `utils.py` | `utils.rs` | Implemented |
| `metrics.py` | `metrics.rs` | Implemented |
| `train.py` | `train.rs` | Implemented |
| `plot.py` | `plot.rs` | Implemented |
| `cli.py` | `cellpose-cli/main.rs` | Implemented |

## Model Weights

The default CP-SAM model is cached at `~/.cellpose/models/cpsam`, or under
`CELLPOSE_LOCAL_MODELS_PATH` when that environment variable is set. Use
`cellpose --download_model` or `cellpose::models::cache_cpsam_model_path()` to
populate the cache.

## Key Dependencies

- **Arrays**: `ndarray` (replaces numpy)
- **Neural networks**: `candle-core`, `candle-nn`, `candle-transformers`
- **Image I/O**: `image`, `tiff`
- **CLI**: `clap` (derive)
- **Error handling**: `thiserror`

## Original Python Architecture

Inference pipeline: image → `transforms.convert_image` + `normalize_img` → `core.run_net` (tiled ViT-SAM inference) → `dynamics.compute_masks` (flow diffusion → cell masks) → `utils.fill_holes_and_remove_small_masks`.

The computational bottleneck is `dynamics.py` — Euler integration of flow fields + histogram-based mask clustering.
