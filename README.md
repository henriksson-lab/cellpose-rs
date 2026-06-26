# cellpose-rs

Rust translation of [Cellpose](https://github.com/MouseLand/cellpose) — a generalist deep learning model for cell and nucleus segmentation.

* 2026-06-27: each file passes 2 audits. real data testing still needed though
* 2026-06-25: Proper audit is ongoing


## This is an LLM-mediated faithful (hopefully) translation, not the original code!

Most users should probably first see if the existing original code works for them, unless they have reason otherwise. The original source
may have newer features and it has had more love in terms of fixing bugs. In fact, we aim to replicate bugs if they are present, for the
sake of reproducibility! (but then we might have added a few more in the process)

There are however cases when you might prefer this Rust version. We generally agree with [this page](https://rewrites.bio/)
but more specifically:
* We have had many issues with ensuring that our software works using existing containers (Docker, PodMan, Singularity). One size does not fit all and it eats our resources trying to keep up with every way of delivering software
* Common package managers do not work well. It was great when we had a few Linux distributions with stable procedures, but now there are just too many ecosystems (Homebrew, Conda). Conda has an NP-complete resolver which does not scale. Homebrew is only so-stable. And our dependencies in Python still break. These can no longer be considered professional serious options. Meanwhile, Cargo enables multiple versions of packages to be available, even within the same program(!)
* The future is the web. We deploy software in the web browser, and until now that has meant Javascript. This is a language where even the == operator is broken. Typescript is one step up, but a game changer is the ability to compile Rust code into webassembly, enabling performance and sharing of code with the backend. Translating code to Rust enables new ways of deployment and running code in the browser has especial benefits for science - researchers do not have deep pockets to run servers, so pushing compute to the user enables deployment that otherwise would be impossible
* Old CLI-based utilities are bad for the environment(!). A large amount of compute resources are spent creating and communicating via small files, which we can bypass by using code as libraries. Even better, we can avoid frequent reloading of databases by hoisting this stage, with up to 100x speedups in some cases. Less compute means faster compute and less electricity wasted
* LLM-mediated translations may actually be safer to use than the original code. This article shows that [running the same code on different operating systems can give somewhat different answers](https://doi.org/10.1038/nbt.3820). This is a gap that Rust+Cargo can reduce. Typesafe interfaces also reduce coding mistakes and error handling, as opposed to typical command-line scripting

But:

* **This approach should still be considered experimental**. The LLM technology is immature and has sharp corners. But there are opportunities to reap, and the genie is not going back to the bottle. This translation is as much aimed to learn how to improve the technology and get feedback on the results.
* Translations are not endorsed by the original authors unless otherwise noted. **Do not send bug reports to the original developers**. Use our Github issues page instead.
* **Do not trust the benchmarks on this page**. They are used to help evaluate the translation. If you want improved performance, you generally have to use this code as a library, and use the additional tricks it offers. We generally accept performance losses in order to reduce our dependency issues
* **Check the original Github pages for information about the package**. This README is kept sparse on purpose. It is not meant to be the primary source of information.
* Translation parity is tracked file-by-file in `TOAUDIT.md`. A file is only marked done after two clean audits in a row.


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

# Apple Metal GPU build (macOS only)
cargo build --release --features metal
```

### Model weights

The default CP-SAM model is cached at `~/.cellpose/models/cpsam`, matching
Python's `cpsam` model name. The cache directory can be overridden with
`CELLPOSE_LOCAL_MODELS_PATH`.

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
let model_path = Path::new("/home/user/.cellpose/models/cpsam");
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
- [x] Phase 4: Training pipeline
- [ ] Continue file-by-file translation audits in `TOAUDIT.md`

## Citation

If you use this software, please cite the original Cellpose papers:

Pachitariu, M., Rariden, M., & Stringer, C. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv*.

Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods, 18*(1), 100-106.

## License

BSD-3-Clause
