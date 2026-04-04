# cellpose-rs

Rust port of [Cellpose](https://github.com/MouseLand/cellpose) — a generalist deep learning model for cell and nucleus segmentation.

This project reimplements the Cellpose segmentation pipeline in Rust, using [candle](https://github.com/huggingface/candle) as the neural network backend. It is designed for use as both a library and a command-line tool.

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

**Not included:** GUI, Python bindings, training (stub only).

## Installation

Requires Rust 1.70+.

```bash
# Clone the repository
git clone https://github.com/your-org/cellpose-rs.git
cd cellpose-rs

# CPU-only build
cargo build --release

# CUDA GPU build (requires CUDA toolkit 12+)
cargo build --release --features cuda

# Apple Metal GPU build (macOS only)
cargo build --release --features metal
```

### Model weights

The pretrained CP-SAM model must be placed at `~/.cellpose/models/cpsam_global.safetensors`.

To prepare it from the original cellpose weights:

1. Obtain `cpsam.safetensors` from the [cellpose releases](https://github.com/MouseLand/cellpose)
2. Convert relative position embeddings for candle compatibility:

```python
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

tensors = load_file("~/.cellpose/models/cpsam.safetensors")
for k, v in list(tensors.items()):
    if ("rel_pos_h" in k or "rel_pos_w" in k) and v.shape[0] != 63:
        tensors[k] = F.interpolate(
            v.unsqueeze(0).unsqueeze(0).float(),
            size=(63, v.shape[1]), mode="bilinear", align_corners=False
        ).squeeze(0).squeeze(0)
tensors.setdefault("diam_labels", torch.tensor([30.0]))
tensors.setdefault("diam_mean", torch.tensor([30.0]))
save_file(tensors, "~/.cellpose/models/cpsam_global.safetensors")
```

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
let model_path = Path::new("/home/user/.cellpose/models/cpsam_global.safetensors");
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
use cellpose::io;
use std::path::Path;

// Save masks as PNG
let masks_f32 = output.masks.mapv(|v| v as f32);
io::save_masks(
    &masks_f32,
    Path::new("cells.png"),  // base filename
    true,                     // save as PNG
    false,                    // don't save as TIFF
    "_cp_masks",              // suffix
    None,                     // save in same directory as input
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
    io::save_masks(&masks_f32, path, true, false, "_cp_masks", None).unwrap();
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

# Use GPU (requires CUDA build)
cellpose --dir /path/to/images --use_gpu --save_png
```

## Project structure

```
Cargo.toml           # Workspace root + library crate (cellpose)
src/
  lib.rs             # Public API re-exports
  error.rs           # Error types
  transforms.rs      # Image normalization, tiling, conversion
  io.rs              # Image I/O (TIFF, PNG)
  core.rs            # Device management, tiled network execution
  dynamics.rs        # Flow diffusion, Euler integration, mask computation
  network.rs         # ViT-SAM neural network (candle)
  models.rs          # CellposeModel API
  utils.rs           # Mask post-processing, hole filling, stitching
  metrics.rs         # Evaluation metrics (stub)
  train.rs           # Training pipeline (stub)
cellpose-cli/        # CLI binary
  Cargo.toml
  src/main.rs
tests/
  integration_demo_images.rs   # I/O + transforms on real images
  integration_inference.rs     # End-to-end inference tests
orig-cellpose/       # Original Python cellpose (reference)
```

## Benchmarks

Tested on a 512x512 RGB cell image (143 cells detected), ViT-L backbone, single image, `--diameter 30`:

| Device | Model load | Inference | Speedup |
|--------|-----------|-----------|---------|
| CPU (Xeon Gold 6138 @ 2.0 GHz) | 1.1s | 248s | 1x |
| CUDA (Quadro RTX 5000 16 GB) | 0.4s | 45s | 5.5x |

Inference time includes tiling, normalization, network forward pass, flow dynamics, and mask computation. First CUDA run may be slower due to kernel JIT compilation.

## Roadmap

- [x] Phase 1: Image I/O, transforms, normalization, tiling
- [x] Phase 2: Neural network inference (ViT-SAM in candle), flow dynamics, mask computation
- [x] Phase 3: Full CLI (PNG/TIFF/flows/outlines/TXT output, progress bar, GPU support)
- [ ] Phase 4: Training pipeline
- [ ] Phase 5: Image restoration (denoise/deblur), BioImageIO export, evaluation metrics

## Citation

If you use this software, please cite the original Cellpose papers:

Pachitariu, M., Rariden, M., & Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv*.

Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods, 18*(1), 100-106.

## License

BSD-3-Clause
