# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Rust port of [Cellpose](https://github.com/MouseLand/cellpose), a deep learning-based cell/nucleus segmentation tool. No GUI, no Python bindings. Provides both a library crate and a CLI binary. Neural network backend: candle (Hugging Face pure-Rust ML framework).

The original Python codebase is in `orig-cellpose/` as reference.

## Build Commands

```bash
cargo build              # build all crates
cargo test               # run all tests
cargo test -p cellpose   # run only library tests
cargo test test_name     # run a single test by name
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
  core.rs          # device management (stub — Phase 2)
  dynamics.rs      # flow diffusion, mask computation (stub — Phase 2)
  network.rs       # ViT-SAM architecture in candle (stub — Phase 2)
  models.rs        # CellposeModel pub API (stub — Phase 2)
  utils.rs         # mask post-processing (stub — Phase 2)
  metrics.rs       # evaluation metrics (stub — Phase 5)
  train.rs         # training pipeline (stub — Phase 4)
cellpose-cli/      # binary crate
  Cargo.toml
  src/main.rs      # clap-based CLI (basic scaffold)
```

## Module Mapping: Python → Rust

| Python | Rust | Status |
|--------|------|--------|
| `transforms.py` | `transforms.rs` | Implemented: normalize99, normalize_img, convert_image, make_tiles, average_tiles, pad_image_nd, resize_image_2d, taper_mask |
| `io.py` | `io.rs` | Implemented: imread (TIFF+PNG), imsave, get_image_files, save_masks, imread_2d, imread_3d |
| `models.py` | `models.rs` | Stub |
| `vit_sam.py` | `network.rs` | Stub |
| `core.py` | `core.rs` | Device enum only |
| `dynamics.py` | `dynamics.rs` | Stub |
| `utils.py` | `utils.rs` | Stub |
| `metrics.py` | `metrics.rs` | Stub |
| `train.py` | `train.rs` | Stub |
| `cli.py` | `cellpose-cli/main.rs` | Basic scaffold |

## Key Dependencies

- **Arrays**: `ndarray` (replaces numpy)
- **Neural networks**: `candle-core`, `candle-nn`, `candle-transformers`
- **Image I/O**: `image`, `tiff`
- **CLI**: `clap` (derive)
- **Error handling**: `thiserror`

## Original Python Architecture

Inference pipeline: image → `transforms.convert_image` + `normalize_img` → `core.run_net` (tiled ViT-SAM inference) → `dynamics.compute_masks` (flow diffusion → cell masks) → `utils.fill_holes_and_remove_small_masks`.

The computational bottleneck is `dynamics.py` — Euler integration of flow fields + histogram-based mask clustering.
