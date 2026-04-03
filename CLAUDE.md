# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Rust port of [Cellpose](https://github.com/MouseLand/cellpose), a deep learning-based cell/nucleus segmentation tool. No GUI, no Python bindings. Provides both a library crate and a CLI binary. Neural network backend: candle (Hugging Face pure-Rust ML framework).

The original Python codebase is in `orig-cellpose/` as reference.

## Build Commands

```bash
cargo build                          # build all crates (CPU only)
cargo build --features cuda          # build with CUDA GPU support
cargo build --features metal         # build with Apple Metal GPU support
cargo test                           # run all tests
cargo test -p cellpose               # run only library tests
cargo test test_name                 # run a single test by name
cargo run -p cellpose-cli -- --help  # run the CLI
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
  models.rs        # CellposeModel pub API (2D + 3D inference)
  utils.rs         # mask post-processing, hole filling, stitching
  metrics.rs       # evaluation metrics (stub)
  train.rs         # training pipeline (stub)
cellpose-cli/      # binary crate
  Cargo.toml
  src/main.rs      # clap-based CLI (basic scaffold)
tests/
  integration_demo_images.rs  # I/O + transforms on real demo images
  integration_inference.rs    # end-to-end inference tests (requires model weights)
```

## Module Mapping: Python → Rust

| Python | Rust | Status |
|--------|------|--------|
| `transforms.py` | `transforms.rs` | Implemented |
| `io.py` | `io.rs` | Implemented |
| `models.py` | `models.rs` | Implemented (2D full, 3D per-slice) |
| `vit_sam.py` | `network.rs` | Implemented |
| `core.py` | `core.rs` | Implemented (run_net, run_3d) |
| `dynamics.py` | `dynamics.rs` | Implemented |
| `utils.py` | `utils.rs` | Implemented |
| `metrics.py` | `metrics.rs` | Stub |
| `train.py` | `train.rs` | Stub |
| `cli.py` | `cellpose-cli/main.rs` | Basic scaffold |

## Model Weights

The pretrained CP-SAM model must be at `~/.cellpose/models/cpsam_global.safetensors`.
This file is created by interpolating rel_pos embeddings from the original `cpsam.safetensors`
to support all-global attention (matching Python cellpose behavior), since candle's SAM
implementation does not support runtime rel_pos interpolation.

## Key Dependencies

- **Arrays**: `ndarray` (replaces numpy)
- **Neural networks**: `candle-core`, `candle-nn`, `candle-transformers`
- **Image I/O**: `image`, `tiff`
- **CLI**: `clap` (derive)
- **Error handling**: `thiserror`

## Original Python Architecture

Inference pipeline: image → `transforms.convert_image` + `normalize_img` → `core.run_net` (tiled ViT-SAM inference) → `dynamics.compute_masks` (flow diffusion → cell masks) → `utils.fill_holes_and_remove_small_masks`.

The computational bottleneck is `dynamics.py` — Euler integration of flow fields + histogram-based mask clustering.
