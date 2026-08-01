# GPU Backend Acceleration Plan

This plan tracks the work needed to bring `cellpose-rs` GPU inference speed close
to original Python Cellpose while preserving parity.

## Current State

Hardware and toolchain used for the baseline:

- GPU: NVIDIA Quadro RTX 5000
- CUDA compute capability: `sm75`
- Driver CUDA runtime: 12.8
- Working build environment:
  `CUDA_ROOT=/usr/local/cuda-12.8 CUDA_COMPUTE_CAP=75 LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH PATH=/usr/local/cuda-12.8/bin:$PATH`

Measured on `demodata/demo_images/img00.png`, CP-SAM, `--diameter 30`,
single image:

| Implementation | Cells | Image eval time | Max RSS |
| --- | ---: | ---: | ---: |
| Python Cellpose / PyTorch CUDA | 222 | 1.45s warm | 2,057,472 KB |
| Rust / Candle with silent CPU fallback | 222 | 109.2s | 1,624,928 KB |
| Rust / Candle real CUDA after library-path fix | 222 | 4.62s | 1,471,712 KB |
| Rust / Candle real CUDA after dense QC lookup | 222 | 2.86-2.93s warm | 1,471,296 KB |
| Rust / patched Candle batched encoder | 222 | 2.58s timed / 2.63s warm throughput | 1,471,540 KB |
| Rust / Burn CUDA prototype, load only | n/a | n/a | 1,264,196 KB |
| Rust / Burn CUDA prototype, flows only | n/a | 75.29s | 2,749,280 KB |

Measured on `img00.png`-`img04.png`, one warmup pass, one measured pass:

| Image | Python cells | Rust cells | Python eval | Rust timed eval | Rust/Python |
| --- | ---: | ---: | ---: | ---: | ---: |
| `img00.png` | 222 | 222 | 1.447s | 2.628s | 1.82x |
| `img01.png` | 113 | 113 | 1.496s | 2.767s | 1.85x |
| `img02.png` | 100 | 100 | 0.906s | 1.642s | 1.81x |
| `img03.png` | 74 | 74 | 0.848s | 1.595s | 1.88x |
| `img04.png` | 31 | 31 | 0.360s | 0.669s | 1.86x |

The current five-image total is `9.36s` Rust vs `5.09s` Python (`1.84x`),
with exact cell-count parity and peak RSS ratio `0.715x`.

Already fixed:

- Explicit CUDA/Metal model paths no longer silently fall back to CPU when the
  accelerator fails to initialize. The benchmark now reports both requested
  device and actual Candle model device.
- CUDA 12.8 library loading must include
  `LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH`. Without this,
  Candle returned `CublasError(CUBLAS_STATUS_NOT_INITIALIZED)` and the old
  `to_candle()` helper hid that by falling back to CPU.
- BF16 is now disabled automatically on CUDA devices below `sm80`.
  The Quadro RTX 5000 is `sm75`, so Rust now uses F32 instead of attempting
  unsupported BF16 execution.
- `masks_to_flows` gradient extraction now matches Python across touching mask
  labels, fixing the observed 224 vs 222 cell mismatch on `img00.png`.

Performance observations:

- Network output parity is already tight before mask extraction:
  dP MAE ~`1.8e-6`, cellprob MAE ~`2.0e-6`.
- With CUDA libraries loaded correctly, `compute_masks=false` takes ~`2.15s`
  and full mask extraction takes ~`4.62s`. The remaining bottleneck is now
  dynamics/mask extraction rather than model forward.
- Parallelizing the CPU `steps_interp` foreground-pixel loop reduced full
  real-CUDA eval to ~`2.83-2.91s` warm while preserving 222-cell parity.
- Splitting flow-error QC timing shows the remaining QC cost is almost entirely
  the second `masks_to_flows` diffusion pass. Replacing 2D coordinate-to-index
  `HashMap` lookups with a dense padded-grid lookup reduced the QC
  `masks_to_flows` substep on `img00.png` from ~`0.38-0.42s` to
  ~`0.32-0.35s`; error accumulation and bad-label removal are each ~`1ms` or
  less.
- Broader demo-image benchmarking preserves cell-count parity and is now just
  inside the within-2x speed target overall. The largest remaining gap is SAM
  encoder tile throughput, with QC diffusion the largest remaining
  postprocessing target.
- A temporary FP16 probe initialized CUDA and loaded the model, but Candle's
  SAM relative-position op entered
  `candle_transformers::models::segment_anything::image_encoder::Add3::cpu_fwd`
  and failed with `unexpected dtype, expected: F32, got: F16`.
- The current `examples/candle_batch_probe.rs` reproduces the first Candle
  batching blocker on CUDA. For batch `2`, plain `+` fails on
  `[2,32,32,1024] + [1,32,32,1024]` with `shape mismatch in add`, while
  `broadcast_add` succeeds with shape `[2,32,32,1024]`. The real
  `ImageEncoderViT` batched forward fails at the same absolute position
  embedding add, before reaching relative-position attention.
- A local patched `candle-transformers` copy is now used through
  `[patch.crates-io]` and changes only Candle SAM's absolute-position add from
  `(xs + pos_embed)?` to `xs.broadcast_add(pos_embed)?`. With that patch,
  `examples/candle_batch_probe.rs` reports that full batched
  `ImageEncoderViT` forward succeeds for batch `2` with shape
  `[2,256,32,32]`.
- The patched Candle SAM encoder enables `Transformer::forward` to run encoder,
  readout, and transposed convolution on the whole tile batch. On `img00.png`
  the timed eval improved from `2.69s` to `2.58s` with 222-cell parity. On the
  five-image warm throughput run, Rust improved from `10.15s` to `9.36s`
  while preserving exact Python cell counts.
- A 2D `masks_to_flows` f32 diffusion-buffer probe failed a focused parity test
  (`test_masks_to_flows_single_cell`) because numerical asymmetry produced a
  unit center flow; the f64 diffusion buffers are retained.
- A current single-image Candle CUDA timing run on `img00.png` measured `2.69s`
  full eval with 222-cell parity and `1,471,580 KB` peak RSS. The split was
  `2.07s` in `run_net`, `0.516s` in dynamics, `0.254s` in `follow_flows`, and
  `0.240s` in QC `masks_to_flows`, so the largest remaining target is again
  SAM encoder tile throughput, not mask extraction.
- A contiguous-slice fast path for `steps_interp` preserved 222-cell parity but
  did not improve the benchmark (`2.75s` full eval; `follow_flows` improved by
  only ~`7ms` while QC variance dominated), so it was not retained.
- A direct-output variant of 2D `masks_to_flows` removed the padded `mu` copy
  but did not improve the real throughput gate (`9.456s` on the five-image
  warmed run versus prior `9.36s`/`9.22s` artifacts), so it was not retained.
- The Burn CUDA prototype now runs a real CP-SAM forward on the Quadro RTX 5000,
  but it is not yet a faster backend: `--flows-only --no-timing` on `img00.png`
  took `75.29s` eval and peaked at `2,749,280 KB` RSS while driving the GPU at
  99% utilization. This is real GPU execution, not a CPU fallback, but far
  slower than the current Candle CUDA path.

## Goal

Reach practical GPU inference parity with Python Cellpose:

- Correctness: same cell count and comparable masks on demo fixtures.
- Speed target: within 2x Python PyTorch CUDA on `img00.png` after warmup, and
  close enough on a representative demo-image batch that regressions are visible.
- RSS target: no worse than Python by more than 25% for the same image.
- Maintain CPU behavior and existing public API compatibility.

## Current Focus: Faithful CUDA Dynamics

Goal: implement faithful CUDA/Candle equivalents of Python Cellpose
`steps_interp` and `masks_to_flows_gpu`, preserving
`torch.nn.functional.grid_sample(..., align_corners=False)` behavior and mask
parity.

Why this is now the target:

- After fixing Candle F32 broadcast-weight GEMM shape selection, flows-only
  network inference is effectively on par with Python/PyTorch CUDA on the
  demo5 benchmark.
- The remaining end-to-end gap is in dynamics and flow-error QC:
  Rust timed dynamics over 10 evals is `6.52s`, while Python cProfile reports
  `compute_masks` at `2.32s`.
- The slow Rust substeps are:
  - `follow_flows_s`: `3.37s` over 10 evals.
  - `flow_error_qc_s`: `2.97s` over 10 evals.
  - `flow_error_masks_to_flows_s`: `2.96s` over 10 evals.
- The current `compute_masks_with_final_pixels_gpu*` wrappers accept a CUDA
  device but intentionally ignore it and route through the CPU implementation.
- Python uses GPU/Torch for the corresponding work:
  - `steps_interp` iterates with `torch.nn.functional.grid_sample`.
  - `flow_error` calls `masks_to_flows_gpu`.
  - `_extend_centers_gpu` performs diffusion on Torch tensors.

Implementation plan:

1. Add focused parity fixtures before changing behavior.
   - Add a small Rust test that compares CPU `steps_interp` to recorded Python
     `steps_interp` outputs for fractional positions and boundary cases.
   - Include points exactly at borders, just outside borders after updates,
     single-pixel foreground, and non-square image shapes.
   - Add a Python fixture generator under `tools/` that records:
     `dP`, `inds`, `niter`, `steps_interp` output, masks, and
     `masks_to_flows_gpu` output.
   - Keep fixtures small enough for source control or generated under ignored
     benchmark artifacts if binary arrays are too large.

2. Implement a dedicated CUDA custom op for `steps_interp`.
   - Do not use the old `follow_flows_gpu` tensor-gather prototype as-is; it
     used a hand-rolled sampler and was disabled because it did not prove
     faithful parity.
   - Add a CUDA kernel that stores positions as `(y, x)` float arrays and
     performs all `niter` updates in one launch.
   - Match PyTorch `grid_sample(align_corners=False)` exactly for normalized
     coordinates:
     pixel coordinate = `((grid + 1) * size - 1) / 2`.
   - Match Python’s axis reversal:
     Torch grid stores `(x, y)`, but public Rust output is `(y, x)`.
   - Use zero padding semantics for out-of-bounds samples, then clamp final
     normalized positions to `[-1, 1]` each iteration, matching Python.
   - Return final pixel coordinates as `Array2<f32>` in `(n_points, 2)`.
   - Gate the CUDA path behind `device.is_cuda()` and keep CPU behavior as the
     fallback and reference.

3. Implement CUDA `masks_to_flows_gpu` faithfully.
   - Keep Python’s algorithmic structure:
     pad masks by one pixel, build foreground pixel list, build 9-neighbor
     indices, compute same-label neighbor mask, compute centers with the same
     center-of-mass snapping semantics, then diffuse from centers.
   - Start with CPU-side construction of compact arrays
     (`pix_y`, `pix_x`, `neighbor_indices`, `is_neighbor`, `center_indices`);
     move the diffusion and gradient/normalization kernels to CUDA first.
   - Use `f64` diffusion buffers initially because previous f32 diffusion
     failed focused parity tests. Only revisit f32 after parity and benchmarks
     prove it is safe.
   - Add kernels for:
     center heat injection,
     9-neighbor diffusion update,
     gradient extraction,
     vector normalization,
     scatter back to `(2, H, W)` output.
   - Preserve Python’s boundary behavior where final gradients read
     `T[neighbors]` without applying `isneighbor`, while diffusion does apply
     `isneighbor`.

4. Wire the GPU dynamics path conservatively.
   - In `compute_masks_with_final_pixels_gpu_and_timing`, use CUDA
     `steps_interp` only when the provided device is CUDA and tensor creation
     succeeds.
   - In flow-error QC, call CUDA `masks_to_flows_gpu` when the same CUDA device
     is available.
   - If any CUDA setup fails, return to the current CPU path with identical
     behavior; explicit model CUDA failures should still be surfaced elsewhere
     as they are today.

5. Validate correctness.
   - Unit tests:
     - CPU vs Python fixtures for `steps_interp`.
     - CUDA vs Python fixtures for `steps_interp`.
     - CPU vs Python fixtures for `masks_to_flows_gpu`.
     - CUDA vs Python fixtures for `masks_to_flows_gpu`.
   - Integration:
     - demo5 exact cell-count parity.
     - mask artifacts with foreground IoU `1.0` and symmetric best-label IoU
       `1.0` against Python on `img00.png`-`img04.png`.
   - Hardware-specific:
     - run on Quadro RTX 5000 / `sm75` with CUDA 12.8.
     - do not require BF16, FP16, or TF32.

6. Validate performance.
   - Benchmark commands:
     - Rust full masks, no internal timing, demo5, warmup 1, runs 2.
     - Rust with internal timing to confirm `follow_flows_s` and
       `flow_error_masks_to_flows_s` shrink.
     - Python cProfile baseline for `compute_masks`.
   - Expected direction:
     - `follow_flows_s` should move toward Python’s ~`0.33s` / 10 evals.
     - `flow_error_masks_to_flows_s` should move toward Python’s ~`1.43s` /
       10 evals.
     - Full Rust masks benchmark should close most of the remaining
       `13.69s` Rust vs `10.05s` Python demo5 gap.

## Current Focus: Remaining Encoder Gap

Status as of 2026-07-30:

- The local merged Candle branch at `/home/mahogny/github/claude/candle`
  includes the SAM absolute-position batch broadcast fix.
- The same branch now has a CUDA `Add3Inplace` implementation for SAM
  decomposed relative-position attention and caches its NVRTC PTX compilation.
- `ImageEncoderViTTiming` has been restored temporarily so we can keep
  comparing the Candle encoder against the Python/PyTorch encoder.
- Encoder-only batch-8 benchmark:
  - Rust/Candle: `1.0189s` mean.
  - Python/PyTorch: `0.9668s` mean.
  - Rust/Python: `1.054x`.
- Full demo5 benchmark:
  - Rust/Candle: `5.495s`, peak RSS `1,502,204 KB`.
  - Python/PyTorch: `5.089s`, peak RSS `2,057,444 KB`.
  - Rust/Python: `1.080x`.
- Relative-position attention is no longer the main gap:
  - Rust detailed `attention_rel_pos_s`: `0.179s`.
  - Python detailed `attention_rel_pos_s`: `0.166s`.

Goal for this phase:

- Close the remaining 5-8% speed gap without changing model math, mask
  extraction behavior, thresholds, dtype policy, or accuracy/parity criteria.
- Keep the changes PR-friendly for upstream Candle: first isolate a generally
  useful Candle or Candle-transformers issue, then patch that issue with a
  focused regression test or benchmark.

Plan:

1. Freeze the comparison baseline.
   - Keep these files as the current reference artifacts:
     `benchmark-results/rust-encoder-local-candle-add3-inplace-cached-batch8-runs5.json`,
     `benchmark-results/rust-candle-demo5-local-candle-add3-inplace-cached.json`,
     and `benchmark-results/python-encoder-current-batch8-runs5.json`.
   - Record any new benchmark output under a new filename; do not overwrite the
     baseline unless intentionally refreshing all comparisons.
   - Always run with:
     `CUDA_ROOT=/usr/local/cuda-12.8 CUDA_COMPUTE_CAP=75 CUDA_HOME=/usr/local/cuda-12.8 NVCC=/usr/local/cuda-12.8/bin/nvcc LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:/usr/local/cuda-12.8/targets/x86_64-linux/lib:$LD_LIBRARY_PATH PATH=/usr/local/cuda-12.8/bin:$PATH`.

2. Build a side-by-side encoder operation table.
   - Extend or add an encoder comparison script that prints:
     `op`, `rust_s`, `python_s`, `rust/python`.
   - Compare at least:
     `patch_embed`, absolute position add, window partition, window
     unpartition, `norm1`, `qkv`, `qk matmul`, relative position add,
     softmax, `av matmul`, projection, residual add, `norm2`, MLP `lin1`,
     GELU, MLP `lin2`, MLP residual, and neck.
   - Treat fully synchronized detailed timings as localization signals only.
     Final decisions should use non-instrumented or minimally synchronized
     microbenchmarks for the suspected op.

3. Add focused Rust/Candle microbenchmarks for suspicious ops.
   - Reuse real SAM tensor shapes from batch 8, tile size 256, window size 14,
     embedding dim 1024, MLP dim 4096, and 16 heads.
   - Start with likely remaining candidates:
     layernorm, GELU, small/medium GEMM selection, tensor layout copies around
     `permute`/`reshape`/`contiguous`, and neck conv/layernorm.
   - Each microbenchmark should have a matching Python/Torch measurement with
     identical shapes, dtype F32, warmup count, run count, and CUDA sync points.

4. Classify the bottleneck before patching.
   - If the loser is a generic Candle op, fix it in Candle-core or Candle-nn.
   - If the loser is specific to SAM tensor layout, fix it in
     `candle-transformers/src/models/segment_anything/image_encoder.rs`.
   - If the loser only appears in full Cellpose inference and not in encoder
     microbenchmarks, return to dynamics/postprocessing profiling before
     changing Candle.

5. Candidate fixes to investigate in order.
   - LayerNorm CUDA kernel launch overhead or memory bandwidth for
     `[batch_windows, 14, 14, 1024]` and `[batch, 32, 32, 1024]`.
   - GELU implementation cost in the SAM MLP path.
   - GEMM algorithm choice for QKV/projection/MLP shapes on `sm75`.
   - Avoidable `contiguous` or layout materialization around attention window
     partition/unpartition.
   - Neck convolution and neck layernorm layout behavior.

6. Acceptance criteria.
   - Encoder-only batch-8 Rust/Python ratio is at or below `1.03x` on the
     Quadro RTX 5000, or profiling shows the remaining gap is benchmark noise
     or PyTorch library advantage outside Candle's practical control.
   - Full demo5 Rust/Python ratio is at or below `1.05x`.
   - Exact demo5 cell-count parity remains unchanged.
   - Peak RSS remains below Python on the same run.
   - Any upstreamable Candle fix has a focused test or benchmark that is not
     Cellpose-specific.

7. What not to do in this phase.
   - Do not trade accuracy for speed.
   - Do not change Cellpose thresholds or mask filtering.
   - Do not switch dtype to BF16/FP16 on `sm75`.
   - Do not remove the faithful Python-equivalent dynamics work unless a fresh
     benchmark proves it is no longer relevant.
   - Do not keep `ImageEncoderViTTiming` as a permanent public API unless we
     deliberately decide it belongs upstream.

Risks and constraints:

- `grid_sample(align_corners=False)` parity is the highest-risk part. A fast
  sampler that changes masks is not acceptable.
- `masks_to_flows_gpu` includes center-of-mass snapping and boundary-gradient
  details that affect exact masks. Treat CPU code and Python fixtures as the
  oracle.
- The first implementation should prefer correctness and isolated kernels over
  clever fusion. Fuse only after parity is locked down.
- Keep the existing CPU path as the reference implementation and fallback.

## Phase 1: Reproducible Benchmark Harness

Build a benchmark harness that separates compilation, model load, preprocessing,
network forward, postprocessing, and save time.

Status:

- Initial JSON harness implemented:
  - Rust/Candle: `examples/inference_benchmark.rs`
  - Python/PyTorch: `tools/bench_inference.py`
- Makefile entry points implemented:
  - `make bench-inference-rust`
  - `make bench-inference-python`
  - `make bench-inference-demo5-mask-parity`
  - `make profile-inference-rust-nsys`
- The current harness records model load time, per-image read/eval time,
  cell count, tensor shapes, dtype/backend/device metadata, current RSS, and
  peak RSS.
- The current harness supports warmup runs, measured runs, single image,
  explicit image-list, or directory input, full masks or flows-only mode, and
  `--output` JSON files.
- The harness can optionally export predicted masks as `.npy` artifacts with
  `--mask-output-dir`, and `tools/compare_benchmarks.py` can gate both
  foreground IoU and symmetric best-label IoU between Rust and Python outputs.
- The Rust harness also supports `--no-timing` for throughput measurement
  without internal profiling synchronization.
- Benchmark artifacts are written under `benchmark-results/`, which is ignored
  by `.gitignore`.
- Fine-grained Rust timing is available through `CellposeModel::eval_with_timing`.

Commands:

```sh
make bench-inference-rust
make bench-inference-python
make bench-inference-demo5-mask-parity
make compare-inference-benchmarks
make profile-inference-rust-nsys
```

Override defaults with Make variables, for example:

```sh
make bench-inference-rust BENCH_IMAGE=demodata/demo_images/img01.png BENCH_RUNS=1
make bench-inference-rust BENCH_IMAGE_LIST=demodata/demo5_images.txt BENCH_RUNS=1
make bench-inference-rust BENCH_DIR=demodata/demo_images BENCH_RUNS=1
make bench-inference-rust BENCH_RUST_EXTRA_ARGS=--no-timing
make compare-inference-benchmarks \
  BENCH_RUST_JSON=benchmark-results/rust-candle-demo5-dense-lookup.json \
  BENCH_PYTHON_JSON=benchmark-results/python-pytorch-demo5.json
make compare-inference-benchmarks \
  BENCH_RUST_JSON=benchmark-results/rust-candle-demo5-mask-parity-warm.json \
  BENCH_PYTHON_JSON=benchmark-results/python-pytorch-demo5-mask-parity-warm.json \
  BENCH_MIN_FOREGROUND_IOU=1.0 BENCH_MIN_MEAN_BEST_IOU=1.0
```

Tasks:

- Done: add a Rust benchmark command or integration tool that emits JSON with:
  model load time, preprocess time, forward time, dynamics time, save time,
  total time, cell count, output shapes, RSS, and device/dtype metadata.
- Done: add a matching Python benchmark script for Cellpose with the same image set,
  diameter, thresholds, dtype flags, and output metrics.
- Done: include at least:
  `img00.png`, 3-5 representative demo images, and a batch directory run.
- Done: add warm and cold modes:
  cold includes model load, warm excludes model load.
- Done: store benchmark outputs under an ignored or explicit artifact path, and keep
  checked-in expected summaries small.
- Done: add a JSON comparison gate:
  `tools/compare_benchmarks.py` checks cell-count parity, summed per-image eval
  speed ratio, and RSS ratio while reporting per-image timings. It also reports
  wall-loop ratio separately so optional artifact I/O does not pollute the
  inference-speed gate.
- Done: Makefile benchmark targets accept `BENCH_IMAGE_LIST=...` for fixed
  parity sets and `BENCH_DIR=...` for directory/batch runs instead of requiring
  manual benchmark invocation.
- Done: optional mask artifact export and mask-overlap gates are available via
  `BENCH_MASK_OUT_DIR=...`, `BENCH_MIN_FOREGROUND_IOU=...`, and
  `BENCH_MIN_MEAN_BEST_IOU=...`.
- Done: `make bench-inference-demo5-mask-parity` runs the warmed Rust/Candle
  CUDA and Python/PyTorch CUDA demo5 benchmarks with mask export, then gates
  exact cell-count parity, speed/RSS, foreground IoU, and symmetric
  best-label IoU.

Acceptance:

- Initial: one command per implementation produces comparable Rust and Python
  JSON summaries.
- Initial: the Rust harness compiles with CUDA 12.8 and `CUDA_COMPUTE_CAP=75`.
- Done: both harnesses were run on `img00.png` and the measured summary values
  are recorded in this plan.
- Done: internal Rust stage timers were added for preprocess, forward,
  dynamics, and output-side work.
- Done: `make compare-inference-benchmarks` passes on explicit
  `BENCH_IMAGE_LIST=demodata/demo5_images.txt` CUDA artifacts with exact cell
  parity for `img00.png`-`img04.png`, total speed ratio `1.669x`, and peak RSS
  ratio `0.718x`.
- Done: `make bench-inference-demo5-mask-parity` passes exact mask-overlap
  gates on `img00.png`-`img04.png`: foreground IoU `1.0000`, symmetric
  best-label IoU `1.0000`, summed eval-speed ratio `1.910x`, wall-loop ratio
  `2.120x` because mask `.npy` artifact I/O is included there, and peak RSS
  ratio `0.718x`.

## Phase 2: Profile Candle Forward Precisely

Identify where the 100s+ runtime is spent inside Candle.

Status:

- Initial Rust timing instrumentation implemented:
  - `cellpose::models::EvalTiming`
  - `cellpose::core::RunNetTiming`
  - `cellpose::network::TransformerForwardTiming`
- `CellposeModel::eval_with_timing` exposes opt-in profiling without changing
  the existing `CellposeModel::eval` behavior.
- `examples/inference_benchmark.rs` now writes nested timing data for each
  measured image.
- Profiling synchronizes Candle devices only when timing is requested, so normal
  inference avoids the extra synchronization points.
- Nsight Systems is available locally (`2025.6.3`) and a repeatable profile
  target has been added:
  `make profile-inference-rust-nsys`.
- A repeatable Candle batching probe has been added:
  `make probe-candle-batching`.
- First `nsys` attempt failed after the benchmark child finished because the
  profiler tried to write temporary termination state under
  `/tmp/nvidia/nsight_systems`, and `/tmp` had no free space available to the
  caller. The Makefile target now sets `TMPDIR=$(CURDIR)/benchmark-results`
  and uses `target/cuda12` for CUDA builds to avoid depending on `/tmp`.
- After adding CUDA 12.8 `LD_LIBRARY_PATH`, load-only benchmark reports actual
  model device `Cuda(CudaDevice(...))`.
- A full `nsys` run completed for the current real-CUDA configuration and
  generated:
  `benchmark-results/rust-candle-img00-nsys.nsys-rep` and
  `benchmark-results/rust-candle-img00-nsys.sqlite`.
- For one profiled `img00.png` flows-only run, Nsight recorded 7,874
  `cuLaunchKernel` calls, 1,764 `cudaLaunchKernel` calls, 4,670 H2D copies,
  4 D2H copies, and 14,303 async alloc/free pairs. GPU kernel time is dominated
  by SGEMM and elementwise F32 kernels:
  `volta_sgemm_128x32_tn` 30.3%, `volta_sgemm_64x64_tn` 24.1%,
  `badd_f32` 20.8%, and `softmax_f32` 9.2%.

Initial profile before fixing CUDA library loading, `img00.png`, requested CUDA
but actual Candle model device `Cpu`, F32, `--diameter 30`, `--flows-only`,
warmup 0, runs 1:

| Stage | Time |
| --- | ---: |
| Total eval | 108.537s |
| `run_net` | 108.458s |
| Transformer forward | 108.389s |
| SAM encoder | 107.837s |
| Transposed convolution readout | 0.515s |
| Readout convolution | 0.035s |
| Tiling/prep | 0.020s |
| Tensor upload | 0.009s |
| Prediction download | 0.001s |

This profile made the hidden CPU fallback visible once the benchmark started
recording actual model device.

Current real-CUDA profile, `img00.png`, F32, `--diameter 30`, full masks,
warmup 0, runs 1:

| Stage | Time |
| --- | ---: |
| Total full eval | 4.617s |
| `run_net` | 2.065s |
| Transformer forward | 2.041s |
| SAM encoder | 2.033s |
| Dynamics / mask extraction | 2.438s |
| Cleanup | 0.042s |
| Flow RGB | 0.041s |

Flows-only eval is ~`2.15s`. Full eval is now dominated by dynamics/mask
extraction, not by the SAM encoder.

After parallelizing 2D `steps_interp` and instrumenting flow-error QC, warm
full eval is ~`2.83-2.91s`:

| Stage | Time |
| --- | ---: |
| `run_net` | ~2.05-2.07s |
| Dynamics / mask extraction | ~0.75-0.80s |
| `follow_flows` | ~0.28-0.31s |
| Flow-error QC | ~0.38-0.42s |
| QC `masks_to_flows` recomputation | ~0.38-0.42s |
| QC error accumulation + label removal | ~0.002s |

Candle source check:

- In Candle `0.8.4`, `Add3::cpu_fwd` exists for CPU tensors and only supports
  F32.
- For non-CPU tensors, `add_decomposed_rel_pos` uses normal Candle tensor
  reshape/broadcast/add operations instead of `Add3::cpu_fwd`.
- Therefore the observed FP16 failure was caused by Candle routing FP16 through
  that CPU custom-op path, but F32 CUDA is not directly using `Add3::cpu_fwd`.

Tasks:

- Add opt-in timing around:
  tiling, tensor upload, encoder blocks, attention, relative-position add,
  readout convolution, transposed convolution, tensor download, and tile
  averaging.
- Profile with `nsys` or `nvprof` if available; otherwise use targeted timers
  and CUDA synchronization around suspicious operations.
- Confirm whether `Add3::cpu_fwd` is only a dtype limitation or also executes
  during F32 CUDA inference.
- Measure the cost of the per-sample loop in `Transformer::forward` versus true
  batched execution once broadcasting is fixed.
- Record kernel launch count and host-device transfer count for one image.

Acceptance:

- Done: a short profile report names the top runtime contributors.
- Done: we know the F32 CUDA relative-position path is not the `Add3::cpu_fwd`
  custom op.
- Done: reran `nsys` with the CUDA library-path fix and recorded kernel launch
  count plus host-device transfer count.
- Done: profile and optimize the largest part of
  `dynamics::compute_masks_with_final_pixels`; flow-error QC is now the largest
  remaining dynamics substep.

## Phase 3: Short-Path Candle Fixes

Try fixes that preserve Candle as the backend if they can plausibly close most
of the gap.

Status:

- The first large gap was silent CPU fallback caused by CUDA library loading.
  Real CUDA forward is now preserved and reported explicitly by the benchmark
  harness.
- After dynamics fixes, the immediate optimization target shifted back to SAM
  encoder tile throughput.
- 2D `steps_interp` foreground-pixel updates are now parallelized with Rayon.
  This reduced dynamics/mask extraction to ~`0.75-0.80s` on `img00.png`.
- Flow-error QC now reports substage timing and uses parallel per-row error
  accumulation plus a direct bad-label bitmap for removal. The measured limiter
  remains `masks_to_flows` diffusion rather than accumulation/removal.
- The 2D QC `masks_to_flows` setup now uses a dense padded-grid coordinate
  lookup instead of a `HashMap`, reducing the measured QC diffusion/setup
  substep while preserving parity.
- Candle's SAM absolute-position add is patched locally through
  `[patch.crates-io]` to use `broadcast_add`, allowing batched encoder forward.
  `Transformer::forward` now runs encoder/readout/deconvolution on full tile
  batches. Five-image throughput improved from `10.15s` to `9.36s`.

Tasks:

- Done: profile `dynamics::compute_masks_with_final_pixels` into thresholding,
  Euler flow following, mask construction, bad-flow filtering, and final cleanup.
- Done: reduce host-side `follow_flows` work by parallelizing per-pixel updates
  per iteration with Rayon.
- Done: reduce host-side QC setup work with dense coordinate lookup while
  preserving exact Python mask parity.
- Deferred: move the remaining hot QC diffusion iterations to CUDA only if the
  current Candle path regresses above the speed gate. The measured production
  gate is already inside 2x Python with exact mask parity, and a simpler
  host-side direct-output diffusion variant did not improve throughput.
- Done: vendor/patch the SAM image encoder while keeping the public model API
  unchanged.
- Done: replace positional-embedding addition with explicit
  broadcast-compatible CUDA tensor ops.
- Done for F32 CUDA: no relative-position `Add3` patch is needed for the
  production path because F32 CUDA stays on device; `Add3::cpu_fwd` is the FP16
  custom-op failure path.
- Deferred: re-test FP16 only on a GPU/backend path where the relative-position
  op supports non-F32 execution. On the validated `sm75` hardware, F32 is the
  production dtype because BF16 is unsupported and FP16 currently fails before
  parity can be measured.
- Done for the current benchmark path: intermediate host transfers are measured
  and limited to the tiled network output needed by CPU postprocessing. Further
  reduction requires moving postprocessing/QC diffusion to CUDA, which is
  deferred while the current path meets the gates.
- Done: revisit full tile batching after the encoder supports batch > 1
  efficiently. The batched path is now enabled for Candle.

Acceptance:

- Done: warm Rust CUDA inference on `img00.png` stays on actual CUDA and
  improves from ~`4.62s` to `2.58s` timed / `2.63s` warm throughput.
- Done: five-image warm throughput improves from `10.15s` to `9.36s`, with
  total speed ratio `1.84x` vs Python and RSS ratio `0.715x`.
- Parity remains at 222 cells on `img00.png`.
- No CPU or non-CUDA tests regress. Latest validation:
  `cargo test --offline --lib` passed 227 tests and
  `cargo test --offline -p cellpose-cli` passed 14 tests.
- CUDA integration still passes:
  `CELLPOSE_RS_CUDA_TESTS=1 ... cargo test --features cuda --test integration_cuda -- --nocapture`.
  This test now also asserts the batched Candle path by checking that the
  `img00.png` 3x3 tile set runs in two tile batches and avoids per-sample
  prediction concatenation. Latest `make test-cuda-inference
  CUDA_TARGET_DIR=target/cuda12-patched` run passed on the Quadro RTX 5000.

Decision gate:

- If full eval remains above 2x Python after dynamics optimization, evaluate a
  deeper backend change or custom CUDA kernels before starting a full Burn port.

## Phase 4: Burn Backend Prototype

Prototype the CP-SAM forward path in Burn behind a feature flag.

Status:

- Burn is now in prototype state. After fixing CUDA library loading, optimizing
  CPU dynamics, and patching Candle SAM batching, Rust/Candle full eval is
  `2.58s` timed / `2.63s` warm throughput versus Python/PyTorch `1.45s` on
  `img00.png`, satisfying the narrow within-2x target, so Candle remains the
  active production backend while Burn stays behind feature flags.
- The five-image demo batch is now inside the broader target
  (`9.36s` Rust throughput vs `5.09s` Python, `1.84x`). This defers Burn again,
  but keeps it relevant if larger image sets miss the target.
- The tiled inference runner now calls a backend-neutral
  `InferenceNetwork::forward_tiles` contract returning `InferenceBatchOutput`
  arrays. The current `Transformer` implements that contract by handling Candle
  tensor upload, dtype conversion, forward execution, and download internally.
  Unit tests exercise this path with a fake backend and validate output-shape
  errors before backend-specific failures can panic downstream.
- Burn `0.21.0` is the current crates.io release checked with `cargo info burn`
  on July 27, 2026. The repository now has a feature-gated Burn prototype:
  `cellpose/burn` adds the optional `burn = "0.21"` dependency, `burn-cuda`,
  `burn-wgpu`, and `burn-ndarray` select Burn's concrete backend feature sets,
  the CLI forwards all of those features, and `src/burn_backend.rs` owns the
  prototype `BurnCpsamModel` that implements `InferenceNetwork`, so Burn tensor
  execution has a compile-checked integration point in the shared tiled runner.
- The CP-SAM checkpoint tensor contract is now explicit in
  `CpSamWeightManifest`, and `inspect_cp_sam_checkpoint` builds a
  backend-neutral `CpSamCheckpointIndex` from `.pth`/extensionless PyTorch
  checkpoints or safetensors headers. The index records logical key, source key,
  dtype, shape, and contiguity, normalizes `module.` prefixes, and validates the
  manifest before backend-specific tensor loading.
- Candle validates the checkpoint index before model construction. The Burn
  prototype loads the same index into `BurnCpsamModel`, so weight conversion can
  target a shared contract instead of duplicating key lists. The index was
  verified against the real `cpsam` checkpoint with a CUDA load-only benchmark
  and with the feature-gated Burn checkpoint-inspection test.
- Selected CP-SAM checkpoint tensors can now be materialized as owned F32 data
  via `load_cp_sam_checkpoint_tensor_f32`. This path uses the normalized source
  key, handles the existing non-contiguous PyTorch tensor fallback, applies the
  same relative-position interpolation policy as the Candle loader, and has a
  real-checkpoint smoke test for `W2`.
- The Burn prototype now includes `checkpoint_tensor_to_burn`, which converts
  the owned checkpoint tensor representation into a typed Burn tensor on a
  requested device. The `burn-ndarray` feature has smoke tests for successful
  conversion and rank validation.
- `BurnCpSamWeights` now stages every required CP-SAM checkpoint tensor as owned
  F32 data when `load_cpsam_model` is called. The prototype also has typed Burn
  tensor conversion for the readout head (`out.weight`, `out.bias`) and
  transposed convolution weight (`W2`), with ndarray tests proving the expected
  ranks and shapes.
- The Burn readout/deconvolution head is now executable through low-level Burn
  `conv2d` and `conv_transpose2d` tensor ops. The ndarray test exercises the
  CP-SAM head shape contract from encoded SAM features
  `[batch, 256, h/ps, w/ps]` to Cellpose predictions
  `[batch, nout, h, w]`.
- The first Burn encoder stage is now executable. `BurnPatchEmbedTensors`
  loads `encoder.patch_embed.proj.{weight,bias}` and `encoder.pos_embed`,
  applies the patch projection with stride `ps`, permutes NCHW to the Candle
  SAM pre-block NHWC layout, and adds the absolute positional embedding. The
  `burn-ndarray` tests validate tensor conversion, output shape
  `[batch, bsize/ps, bsize/ps, embed_dim]`, and positional-add behavior.
- The Burn neck path is now executable after the transformer-block placeholder
  boundary. `BurnNeckTensors` loads `encoder.neck.{0,1,2,3}` weights, permutes
  NHWC back to NCHW, runs the 1x1 conv, Candle-compatible channel-wise
  `LayerNorm2d`, 3x3 padded conv, and second `LayerNorm2d`. The ndarray tests
  validate staged tensor shapes and the no-block neck output contract
  `[batch, 256, h/ps, w/ps]`.
- The non-attention MLP half of a Burn transformer block is now executable.
  `BurnBlockMlpTensors` loads `norm2` and `mlp.lin{1,2}` weights for a block,
  transposes PyTorch/Candle linear weights into Burn's `[input, output]`
  layout, applies last-dimension layer norm on NHWC tensors, exact GELU, the
  two linear ops, and the residual add. The ndarray tests validate linear
  weight transposition, staged tensor shapes, and the residual MLP output
  contract.
- The first attention-side Burn block slice is now executable.
  `BurnBlockAttentionTensors` loads `norm1`, `attn.qkv`, `attn.proj`, and
  relative-position tensors, transposes qkv/proj weights into Burn's linear
  layout, applies last-dimension `norm1`, produces the Candle qkv layout
  `[3, batch * heads, h*w, head_dim]`, splits q/k/v, and validates the
  no-relative-position score/value matmul plus output projection shape. The
  no-relative-position attention path is executable through softmax, value
  matmul, and output projection. The decomposed relative-position score
  addition is also implemented with Burn tensor ops using Candle/SAM's
  `r_h[q_h, k_h]` and `r_w[q_w, k_w]` index layout, with a deterministic
  ndarray test covering the flattened attention-score order.
- Burn window partition/unpartition now mirrors Candle's NHWC window layout,
  including bottom/right zero padding for non-divisible spatial dimensions and
  final crop back to the original shape. `burn-ndarray` round-trip tests cover
  both exact-window and padded cases.
- The no-relative-position Burn transformer block shell is now executable.
  `BurnBlockNoRelPosTensors` combines the attention and MLP halves with the
  SAM residual order, supports both global attention and optional window
  partition/unpartition, and has deterministic `burn-ndarray` shape/value tests
  for both paths. This intentionally still omits decomposed relative-position
  score addition.
- The full relative-position Burn transformer block shell is now executable.
  `BurnBlockTensors` uses the relative-position attention path, preserves the
  same residual/window routing as the no-rel-position block, and has a focused
  ndarray smoke/value test.
- The Burn image encoder container is now assembled. `BurnImageEncoderTensors`
  runs patch embedding, every transformer block, and the neck in the same order
  as Candle's `ImageEncoderViT`. The loader builds all CP-SAM blocks as global
  attention to match this repo's current Candle configuration. Ndarray tests
  cover full ViT-B weight conversion/loading and a tiny executable
  patch/block/neck flow.
- `BurnCpsamModel::forward_tiles` now has a real `burn-ndarray` prototype path.
  It initializes typed Burn tensors lazily, reuses them through a per-model
  cache, runs encoder + head, converts the predictions back to
  `InferenceBatchOutput`, returns zero style vectors to match the Candle
  contract, and records basic timing counters. A fake-weight ndarray test
  validates the model-level tiled forward shape contract and verifies repeated
  forwards reuse the same cached tensor container.
- `BurnCpsamModel::forward_tiles` now also has a `burn-cuda` branch using
  `burn_cuda::CudaDevice::default()`. CUDA and ndarray share the same generic
  cached tensor-forward/download helper. An opt-in fake-weight CUDA smoke test
  (`CELLPOSE_BURN_CUDA_SMOKE=1`) validates actual GPU execution on the Quadro
  RTX 5000/CUDA 12.8 setup; the cached fake-weight path completed in `16.37s`
  in the latest enabled smoke run. WGPU still compiles but intentionally
  retains the unsupported forward path.
- The real-checkpoint Burn CUDA prototype loads successfully through the public
  benchmark harness with `--backend burn --load-only`: model load took `3.98s`
  and reported `actual_model_device = BurnCuda(default)` with `1,264,196 KB`
  peak RSS.
- The real-checkpoint Burn CUDA prototype also completes one `img00.png`
  flows-only forward, but it is currently a performance dead end: `75.29s`
  eval, `2,749,280 KB` peak RSS, and no masks because `--flows-only` disables
  postprocessing. `nvidia-smi` reported 99% GPU utilization during the run, so
  this is an inefficient Burn CUDA graph rather than a fallback to CPU.
- The remaining Burn model work is therefore not basic execution. Burn is
  stopped as a production candidate unless a future profile identifies a small,
  local fix for the CUDA graph that removes the `75.29s` flows-only bottleneck.
- A post-refactor Rust/Candle CUDA directory benchmark on `img00.png`-`img04.png`
  with `--no-timing` measured `9.69s` vs the existing Python `5.09s`, exact
  cell-count parity, total speed ratio `1.904x`, and RSS ratio `0.715x`.

Initial scope:

- Inference only.
- CUDA/WGPU backend first, depending on which Burn backend supports this model
  best on the target machine.
- CP-SAM ViT encoder, readout convolution, and transposed convolution.
- Keep existing Rust preprocessing, dynamics, I/O, and CLI paths.

Tasks:

- Done: add a backend abstraction around model construction and selection.
  `InferenceBackend::{Auto,Candle,Burn}` is now part of the public library API,
  `CellposeModelOptions` carries it, and the CLI routes `--backend` through it.
  Existing Candle implementation remains default.
- Done for scaffolding: add a backend abstraction around model forward. The shared
  tiling runner now depends on `InferenceNetwork`, not directly on
  `Transformer`, while existing public entry points still accept `Transformer`
  for API compatibility. Under `--features burn`, `BurnCpsamModel` also
  implements this trait and now has ndarray/CUDA prototype execution paths;
  unsupported Burn feature combinations still return explicit model errors.
- Done for tiled network output: define a backend-neutral output contract:
  `InferenceBatchOutput { predictions: Array4<f32>, styles: Array2<f32> }`
  per batched tile group. `CellposeModel::eval` still returns the existing
  Python-compatible `EvalOutput`.
- Done for prototype: implement CP-SAM weight loading for Burn from the existing
  `cpsam` checkpoint or an explicit conversion step. The shared
  `CpSamCheckpointIndex` now defines, normalizes, and validates the required
  checkpoint keys without constructing a Candle model. Selected tensors can now
  be loaded as owned F32 buffers, `load_cpsam_model` stages every required
  tensor in `BurnCpSamWeights`, and the readout/deconvolution tensors can be
  converted into typed Burn tensors and executed as a Burn head forward. The
  Burn image encoder parameters can also be loaded into typed Burn tensors, and
  the ndarray and CUDA prototype paths can run them through the model-level
  tiled forward path with lazy per-model typed tensor caching. Real-checkpoint
  CUDA load and flows-only execution now complete through the public benchmark
  harness; deeper Burn parity and performance profiling are deferred because
  Burn is not the winning backend.
- Port or implement the required SAM blocks:
  patch embedding, window/global attention, relative positional embeddings,
  MLP, layer norms, neck, readout, and deconvolution.
  Patch embedding, the no-block neck path, and the readout/deconvolution head
  are implemented as Burn tensor ops. The block `norm2` plus MLP residual path
  is implemented; `norm1`, qkv projection, no-relative-position score/value
  matmuls, decomposed relative-position score addition, softmax/value
  application, and output projection are implemented as shape-checked Burn
  tensor ops. Window partition/unpartition is implemented, and both
  no-relative-position and relative-position block residual wrappers are
  implemented. The image encoder container now assembles patch embedding, all
  blocks, and the neck. The ndarray and CUDA prototypes wire encoder + head
  into `BurnCpsamModel::forward_tiles`.
- Deferred for Burn: add deterministic tensor-level parity tests only if Burn
  profiling shows a credible path to beating Candle. The current Burn CUDA path
  is a performance dead end, so deeper Burn parity fixture work is not on the
  production path.
- Deferred for Burn: add end-to-end `img00.png` Burn mask parity only if Burn
  becomes a candidate production backend. Current exact end-to-end parity gates
  cover the winning Candle backend against Python.

Acceptance:

- Done for prototype compile surface: Burn backend compiles behind
  `--features burn`.
  Verified with:
  `cargo check --offline --features burn --all-targets` and
  `cargo test --offline --features burn burn_backend -- --nocapture`.
- Done for CLI feature parsing:
  `cargo test --offline -p cellpose-cli --features burn backend_accepts_burn_for_future_feature_gating`
  passes.
- Done for backend feature wiring: `burn-cuda`, `burn-wgpu`, and
  `burn-ndarray` are feature-gated and compile with `cargo check --all-targets`
  on the validation machine. `burn-cuda` was checked with the CUDA 12.8
  environment and `CARGO_TARGET_DIR=target/burn-cuda`. Latest validation also
  passed `cargo check --offline --features burn-wgpu --all-targets` and
  `CUDA_ROOT=/usr/local/cuda-12.8 CUDA_COMPUTE_CAP=75 CARGO_TARGET_DIR=target/burn-cuda cargo check --features burn-cuda --all-targets`.
- Done for staged Burn weights: `cargo test --offline --features burn
  burn_backend -- --nocapture` validates full real-checkpoint staging when the
  local `cpsam` model is present, and `cargo test --offline --features
  burn-ndarray burn_backend -- --nocapture` validates typed Burn conversion for
  the staged patch embedding/neck/readout/deconvolution/block-MLP/block-attention
  tensors plus executable patch embedding, neck, block MLP, qkv projection,
  no-relative-position attention forward, decomposed relative-position attention
  score addition, window partition/unpartition, and global/window block residual
  paths. Latest focused run: 28 Burn ndarray tests passed.
- Done for default test safety: `cargo test --offline --lib` passed with 227
  library tests, and `cargo test --offline -p cellpose-cli` passed with 14 CLI
  tests.
- Rejected for production: `cellpose --use_gpu --backend burn --image_path
  demodata/demo_images/img00.png --diameter 30` is not promoted to a required
  production acceptance gate because Burn CUDA is far slower than Candle before
  postprocessing.
- Deferred for Burn: forward-output MAE versus Python should be measured only
  if Burn profiling identifies a small fix for the CUDA bottleneck. The
  production parity gate is the Candle/Python mask-artifact comparison.
- Failed as a production candidate: warm Burn inference is not materially faster
  than Candle. The first real Burn CUDA flows-only benchmark took `75.29s`
  versus ~`2.15s` for Candle CUDA flows-only.

Decision gate:

- Continue with Burn only if profiling shows a clear path to removing the
  current `75.29s` flows-only bottleneck without large custom CUDA kernels.
- Stop the Burn port if backend operator coverage forces large custom kernels
  and it is not faster than Candle on the benchmark harness.

## Phase 5: Productionize The Winning Backend

Once either patched Candle or Burn reaches the speed target, make it maintainable.

Tasks:

- Done: add CLI/library backend selection:
  `--backend auto|candle|burn` and `InferenceBackend::{Auto,Candle,Burn}`.
  `auto` and `candle` currently select Candle; `burn` selects the feature-gated
  Burn prototype when compiled with a supported Burn backend.
- Done for current backends: keep `auto` conservative. It resolves to Candle,
  the fastest validated backend for the current feature set.
- Done: add dtype policy:
  F32 on `sm75` by default unless FP16 passes parity and speed gates;
  BF16 only for devices with reliable BF16 support.
- Done: add CI-safe tests that do not require a GPU, plus optional CUDA
  integration tests gated by environment variables. The optional test command
  is `make test-cuda-inference`; it loads CP-SAM on CUDA and asserts the
  `img00.png` 222-cell baseline plus the BF16/F32 dtype policy.
- Done: document required CUDA toolkit variables and known GPU capability
  behavior.
- Done: preserve Candle as the default/winning backend. Burn remains
  feature-gated and is not selected by `auto`.

Acceptance:

- Done: the README documents backend selection, dtype behavior, CUDA 12.8
  setup, and expected benchmark command.
- Done: GPU backend tests can be run locally without changing source.
- Done: the default CLI path stays parity-safe on unsupported GPUs by resolving
  `auto` to Candle, refusing explicit accelerator initialization failures
  instead of silently falling back to CPU, and using F32 on `sm75`.

Latest validation:

- `cargo fmt --check`
- `git diff --check`
- `cargo test --offline --lib` (`227 passed`)
- `cargo test --offline -p cellpose-cli` (`14 passed`)
- `cargo check --offline --features burn --all-targets`
- `cargo test --offline --features burn burn_backend -- --nocapture` (`4 passed`)
- `cargo test --offline --features burn-ndarray burn_backend -- --nocapture`
  (`28 passed`)
- `cargo check --offline --features burn-wgpu --all-targets`
- `CUDA_ROOT=/usr/local/cuda-12.8 CUDA_COMPUTE_CAP=75
  CARGO_TARGET_DIR=target/burn-cuda cargo check --features burn-cuda
  --all-targets`
- `make test-cuda-inference CUDA_TARGET_DIR=target/cuda12-patched` (`1 passed`)
- `make bench-inference-demo5-mask-parity CUDA_TARGET_DIR=target/cuda12-patched`
  passed exact cell count, foreground IoU, symmetric best-label IoU, speed, and
  RSS gates.

## Risks

- Burn may not support all required SAM operators efficiently on the target CUDA
  backend.
- Weight conversion may become a maintenance burden if it diverges from the
  Python checkpoint layout.
- Custom kernels may be required for relative-position attention or layout
  transforms.
- FP16 on `sm75` may be fast but mask-unstable; this must be judged by mask
  outputs, not just tensor MAE.
- Candle upgrades may fix some issues, but upgrading can change operator
  behavior and needs the same parity harness.

## Immediate Next Step

Keep Candle as the active backend. The simple production-path Candle work is
implemented: the minimal batching reproducer proved the first blocker was
absolute-position plain add, and the local patched Candle SAM encoder fixes it.
The repository keeps the local `[patch.crates-io]` vendor strategy for now
because the functional patch is one line, documented in
`vendor/candle-transformers-0.8.4/PATCHES.md`, and validated by the CUDA
batching probe, CUDA integration test, and demo5 mask-parity benchmark. Carrying
the same patch upstream is optional follow-up; replacing Candle with a local SAM
encoder wrapper or Burn backend is not justified by the current speed/parity
evidence.

Burn should stay feature-gated until either deterministic parity fixtures are
needed for confidence or a Burn CUDA profile identifies a small, local fix for
the `75.29s` flows-only runtime. Patch embedding, block MLP, attention
projection, relative-position attention score addition, window round-trip,
block residual flow, image-encoder assembly, ndarray model-level forward, typed
tensor caching, fake-weight CUDA model-level forward, and real-checkpoint CUDA
load/flows-only execution are already covered.
