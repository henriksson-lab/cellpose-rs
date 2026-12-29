# Running the benchmarks

Results are in the [README](README.md#benchmarks).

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
rows, so delete `benchmark-results/matrix/matrix-summary.json` first to measure
everything again. Reported times are per image: the median over runs, averaged
over images. To include mask artifact paths for deeper overlap parity checks, call the
script directly:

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
`LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64:$LD_LIBRARY_PATH`.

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
