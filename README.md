# cellpose-rs

Rust port of [Cellpose](https://github.com/MouseLand/cellpose) — a generalist deep learning model for cell and nucleus segmentation.

This project reimplements the Cellpose segmentation pipeline in Rust, using [candle](https://github.com/huggingface/candle) as the neural network backend. It is designed for use as both a library and a command-line tool.

**Status: early development.** Image I/O, normalization, and tiling are implemented. The inference pipeline (neural network + mask computation) is not yet functional.

## Features

- Cell and nucleus segmentation in 2D and 3D images
- ViT-SAM (Cellpose-SAM) model architecture via candle
- TIFF and PNG image I/O (including multi-page TIFF stacks)
- Image normalization (percentile-based, tile-based, lowhigh)
- Tiled inference for arbitrarily large images
- CLI with the same interface as the Python version
- Usable as a Rust library (`cellpose` crate)

**Not included:** GUI, Python bindings.

## Installation

Requires Rust 1.70+.

```bash
# Clone the repository
git clone https://github.com/your-org/cellpose-rs.git
cd cellpose-rs

# Build
cargo build --release

# The CLI binary will be at target/release/cellpose
```

## Usage

### Command line

```bash
# Segment all images in a directory
cellpose --dir /path/to/images --save_png

# Segment a single image
cellpose --image_path image.tif --save_tif --diameter 30

# 3D segmentation
cellpose --dir /path/to/stacks --do_3d --save_tif

# Adjust thresholds
cellpose --dir /path/to/images --flow_threshold 0.4 --cellprob_threshold 0.0 --min_size 15

# Use GPU
cellpose --dir /path/to/images --use_gpu --save_png
```

### As a library

```rust
use cellpose::transforms::{convert_image, normalize_img, NormalizeParams};
use cellpose::io::imread;
use std::path::Path;

// Read an image
let img = imread(Path::new("cell_image.tif")).unwrap();

// Convert to standard format (H, W, 3)
let img = convert_image(&img, None, None, false).unwrap();

// Normalize
let params = NormalizeParams::default();
let img_norm = normalize_img(&img, &params).unwrap();
```

## Project structure

```
Cargo.toml           # Workspace root + library crate (cellpose)
src/
  lib.rs             # Public API re-exports
  error.rs           # Error types
  transforms.rs      # Image normalization, tiling, conversion
  io.rs              # Image I/O (TIFF, PNG)
  core.rs            # Device management
  dynamics.rs        # Flow diffusion, mask computation
  network.rs         # ViT-SAM neural network (candle)
  models.rs          # CellposeModel API
  utils.rs           # Mask post-processing
  metrics.rs         # Evaluation metrics
  train.rs           # Training pipeline
cellpose-cli/        # CLI binary
  Cargo.toml
  src/main.rs
orig-cellpose/       # Original Python cellpose (reference)
```

## Roadmap

- [x] Phase 1: Image I/O, transforms, normalization, tiling
- [ ] Phase 2: Neural network inference (ViT-SAM in candle), flow dynamics, mask computation
- [ ] Phase 3: Full CLI with all output formats
- [ ] Phase 4: Training pipeline
- [ ] Phase 5: Image restoration (denoise/deblur), BioImageIO export, evaluation metrics

## Citation

If you use this software, please cite the original Cellpose papers:

Pachitariu, M., Rariden, M., & Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv*.

Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods, 18*(1), 100-106.

## License

BSD-3-Clause
