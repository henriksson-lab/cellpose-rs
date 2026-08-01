# Candle Fix Extraction Notes

This file summarizes the Candle/cudarc fixes this repo has depended on so another agent can extract them into upstreamable PRs. The active dependency is now `https://github.com/mahogny/candle.git`, branch `stardist-integration`; the vendored 0.8.4 crates are historical patch references.

## Context

The target machine is a Quadro RTX 5000, compute capability 7.5, CUDA 12.8. The original problem was that Candle 0.8.4 CUDA builds and runtime performance were poor or broken for this setup compared with PyTorch. Those fixes were first developed against local `[patch.crates-io]` vendored crates:

- `vendor/candle-core-0.8.4`
- `vendor/candle-kernels-0.8.4`
- `vendor/candle-nn-0.8.4`
- `vendor/candle-transformers-0.8.4`
- `vendor/cudarc-0.13.9`

## Build / Compatibility Fixes

### BF16 and CUDA 12.8 on sm75

Files:

- `vendor/candle-kernels-0.8.4/src/compatibility.cuh`

Purpose:

- Make `candle-kernels` build on CUDA 12.8 for compute capability 7.5.
- Avoid relying on BF16 device behavior that is not available on Turing/sm75.
- Keep BF16-related compilation paths from breaking the whole CUDA build.

Upstream PR shape:

- This should likely be a `candle-kernels` compatibility PR.
- Include CUDA version and architecture notes in the PR description.
- Test at least `CUDA_COMPUTE_CAP=75` and ideally a newer BF16-capable GPU too.

### CUDA 12.8 cudarc feature and dynamic library lookup

Files:

- `vendor/candle-core-0.8.4/Cargo.toml`
- `vendor/cudarc-0.13.9/src/lib.rs`

Purpose:

- Use cudarc with the CUDA 12.8 feature.
- Prefer `/usr/local/cuda-12.8` dynamic library locations when loading CUDA libraries.

Upstream PR shape:

- The `cudarc` path lookup change may belong upstream in cudarc, not Candle.
- The Candle `Cargo.toml` feature selection should be handled carefully because upstream may support multiple CUDA versions through feature flags rather than hardcoding 12.8.

## SGEMM / Matmul Fixes

### F32 broadcasted matmul batch collapse

Files:

- `vendor/candle-core-0.8.4/src/cuda_backend/mod.rs`

Purpose:

- Fix a slow F32 SGEMM case where Candle treated a broadcasted RHS batch as a strided batched GEMM with inefficient parameters.
- The patch detects the layout case where the RHS is broadcast across batch and the LHS can be viewed as one larger contiguous batch.
- It collapses `(b, m, n, k)` into `(1, b * m, n, k)` for the SGEMM call when layout constraints prove that this is equivalent.

Important constraints:

- This must preserve numerical output exactly within normal FP32 tolerance.
- Only collapse when the LHS layout proves the combined `b*m` rows are contiguous and compatible.
- Do not generalize this blindly to arbitrary non-contiguous layouts.

Related test added:

- In `vendor/candle-core-0.8.4/src/cuda_backend/mod.rs`
- `f32_matmul_broadcast_rhs_batch_stride_zero`
- It constructs a small broadcast RHS matmul and compares each batch against an explicit per-batch matmul.
- The test skips cleanly if CUDA is not visible.

### F32 reduced precision path correction

Files:

- `vendor/candle-core-0.8.4/src/cuda_backend/mod.rs`

Purpose:

- Ensure the true-FP32 path uses ordinary cuBLAS SGEMM when reduced precision is disabled.
- Avoid forcing the slower or less appropriate `gemm_ex` path for normal F32 work.

Debug aid:

- `CANDLE_LOG_F32_GEMM` logs unique F32 GEMM configurations.
- This is useful for profiling but should be reviewed before upstreaming. It may be better behind a proper tracing/debug feature or omitted from a performance PR.

Upstream PR shape:

- One PR could focus only on correctness/performance of F32 GEMM choice and broadcast collapse.
- Keep any logging separate or remove it before upstreaming unless maintainers want it.

## Kernel Fast Paths

### F32 softmax for last dimension 1024

Files:

- `vendor/candle-kernels-0.8.4/src/reduce.cu`
- `vendor/candle-nn-0.8.4/src/ops.rs`

Purpose:

- Add a specialized CUDA kernel for contiguous F32 softmax when the last dimension is exactly 1024.
- This targets the SAM/image encoder attention path where repeated 1024-wide softmax was a major gap versus PyTorch.
- `softmax_last_dim` dispatches to the specialized kernel only for `F32` and `n_cols == 1024`; all other cases use the existing generic path.

Related test added:

- In `vendor/candle-nn-0.8.4/src/ops.rs`
- `softmax_last_dim_1024_f32`
- Compares the fast path against a generic stable softmax expression.
- Runs on CPU and CUDA; CUDA skips if no device is visible.

Upstream PR shape:

- Good standalone PR for `candle-kernels` + `candle-nn`.
- Include benchmark numbers for 1024-wide rows and a correctness comparison against the generic expression.
- Consider whether upstream wants a more general block softmax rather than only 1024.

### F32 linear output plus bias add

Files:

- `vendor/candle-kernels-0.8.4/src/binary.cu`
- `vendor/candle-nn-0.8.4/src/linear.rs`

Purpose:

- Add a CUDA fast path that fuses contiguous F32 linear output plus 1D bias addition.
- `Linear::forward` still performs matmul first, then calls `linear_bias_add`.
- `linear_bias_add` tries the CUDA custom op and falls back to `broadcast_add` for unsupported dtype/layout/device cases.

Related tests added:

- In `vendor/candle-nn-0.8.4/src/linear.rs`
- `linear_bias_add_matches_broadcast_add_2d_*`
- `linear_bias_add_matches_broadcast_add_4d_*`
- Compare `Linear::forward` against explicit `matmul(...).broadcast_add(...)`.
- Run on CPU and CUDA; CUDA skips if no device is visible.

Upstream PR shape:

- Could be separate from softmax because it touches different kernels and API paths.
- The fallback behavior is important for safety.
- Maintainers may prefer putting the helper somewhere more general than `linear.rs` if they want this as a reusable fused add-bias op.

## Candle Transformers Timing Helpers

Files:

- `vendor/candle-transformers-0.8.4/src/models/segment_anything/image_encoder.rs`
- `vendor/candle-transformers-0.8.4/src/models/with_tracing.rs`

Purpose:

- Add timing/probing helpers for SAM image encoder performance analysis.
- Add accessors for traced `Linear` weight/bias so the timing helper can split matmul and bias timing.

Upstream PR shape:

- This is probably not an upstreamable performance fix as-is.
- It may be useful as a local diagnostic patch or a separate optional instrumentation PR.
- Do not mix this with kernel optimization PRs unless maintainers explicitly want profiling hooks.

## What Was Tried But Not Kept

- cuBLASLt experiments for these shapes were tested and backed out because they did not improve this workload.
- The current staged implementation should not contain cuBLASLt integration for the SGEMM fix.

## Suggested PR Split

The extracting agent can decide the final split, but a reasonable starting point is:

1. `candle-kernels`: CUDA 12.8 / sm75 BF16 compatibility.
2. `cudarc`: CUDA 12.8 dynamic library lookup support, if still needed upstream.
3. `candle-core`: F32 SGEMM path and broadcasted RHS batch-collapse optimization.
4. `candle-kernels` + `candle-nn`: 1024-wide F32 softmax CUDA fast path.
5. `candle-kernels` + `candle-nn`: F32 linear output plus bias add fast path.
6. Optional/local only: SAM encoder timing helpers in `candle-transformers`.

## Current Branch Integration

`cellpose-rs` now depends directly on:

- `candle-core`
- `candle-nn`
- `candle-transformers`

from `https://github.com/mahogny/candle.git`, branch `stardist-integration`, currently resolved in `Cargo.lock` to commit `0a4fd6291c835ce7ebbc4b5c9bab011c4f941a7b`.

The local `cellpose-rs` changes needed for Candle 0.11 are API compatibility changes, not new model behavior:

- custom CUDA op launches now use `get_or_load_custom_func` and the cudarc builder API;
- CUDA allocations use the Candle 0.11 device allocation helpers;
- local `candle-transformers` SAM encoder timing extensions were removed from `cellpose-rs` because this branch does not expose those helpers;
- zip errors are wrapped explicitly where Candle 0.11 and this crate use different `zip` versions.

## Validation Already Run Locally

The source-local Candle regressions were run through a temporary isolated copy of the vendored crates with CUDA features enabled:

- `candle-core`: `f32_matmul_broadcast_rhs_batch_stride_zero` passed.
- `candle-nn`: `softmax_last_dim_1024_f32` passed on CPU and CUDA.
- `candle-nn`: `linear_bias_add_matches_broadcast_add_*` passed on CPU and CUDA.

The local environment used:

- `CUDA_COMPUTE_CAP=75`
- `LD_LIBRARY_PATH=/usr/local/cuda-12.8/targets/x86_64-linux/lib:$LD_LIBRARY_PATH`
