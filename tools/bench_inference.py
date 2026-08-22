#!/usr/bin/env python3
"""End-to-end Python Cellpose inference benchmark.

The JSON schema mirrors `examples/inference_benchmark.rs` closely enough for
backend comparisons. Use this for current Python/PyTorch CUDA baselines.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image-path", "--image_path", type=Path)
    group.add_argument("--image-list", "--image_list", type=Path)
    group.add_argument("--dir", type=Path)
    parser.add_argument("--pretrained-model", "--pretrained_model", default="cpsam_v2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--diameter", type=float, default=None)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=8)
    parser.add_argument("--flow-threshold", "--flow_threshold", type=float, default=0.4)
    parser.add_argument("--cellprob-threshold", "--cellprob_threshold", type=float, default=0.0)
    parser.add_argument("--min-size", "--min_size", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--flows-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mask-output-dir", "--mask_output_dir", type=Path)
    return parser.parse_args()


def collect_images(args: argparse.Namespace) -> list[Path]:
    if args.image_path is not None:
        if not args.image_path.exists():
            raise SystemExit(f"image not found: {args.image_path}")
        return [args.image_path]

    if args.image_list is not None:
        if not args.image_list.exists():
            raise SystemExit(f"image list not found: {args.image_list}")
        image_paths = []
        for line_index, line in enumerate(args.image_list.read_text().splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line)
            if not path.exists():
                raise SystemExit(
                    f"image list {args.image_list} line {line_index} not found: {path}"
                )
            image_paths.append(path)
        return image_paths

    if not args.dir.exists():
        raise SystemExit(f"directory not found: {args.dir}")
    suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return sorted(
        p
        for p in args.dir.iterdir()
        if p.is_file() and p.suffix.lower() in suffixes and "_masks" not in p.stem
    )


def rss_peak_kb() -> int:
    # Linux reports ru_maxrss in KB.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def rss_current_kb() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def cell_count(masks) -> int:
    if masks is None:
        return 0
    arr = np.asarray(masks)
    if arr.size == 0:
        return 0
    return int(arr.max())


def shape_of(value) -> list[int]:
    return list(np.asarray(value).shape)


def write_mask_artifact(
    output_dir: Path | None, image_path: Path, run_index: int, masks
) -> str | None:
    if output_dir is None or masks is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_path.stem}-run{run_index}-masks.npy"
    np.save(output_path, np.asarray(masks, dtype=np.int32))
    return str(output_path)


def main() -> None:
    args = parse_args()
    image_paths = collect_images(args)

    import torch
    from cellpose import io, models

    use_gpu = args.device.startswith("cuda")
    load_start = time.perf_counter()
    model = models.CellposeModel(
        gpu=use_gpu,
        pretrained_model=args.pretrained_model,
        use_bfloat16=False,
    )
    model_load_s = time.perf_counter() - load_start

    for _ in range(args.warmup):
        for path in image_paths:
            img = io.imread(str(path))
            model.eval(
                img,
                diameter=args.diameter,
                batch_size=args.batch_size,
                flow_threshold=args.flow_threshold,
                cellprob_threshold=args.cellprob_threshold,
                min_size=args.min_size,
                compute_masks=not args.flows_only,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    images = []
    total_start = time.perf_counter()
    for run_index in range(args.runs):
        for path in image_paths:
            read_start = time.perf_counter()
            img = io.imread(str(path))
            read_s = time.perf_counter() - read_start

            eval_start = time.perf_counter()
            masks, flows, _styles = model.eval(
                img,
                diameter=args.diameter,
                batch_size=args.batch_size,
                flow_threshold=args.flow_threshold,
                cellprob_threshold=args.cellprob_threshold,
                min_size=args.min_size,
                compute_masks=not args.flows_only,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            eval_s = time.perf_counter() - eval_start

            images.append(
                {
                    "path": str(path),
                    "run_index": run_index,
                    "read_s": read_s,
                    "eval_s": eval_s,
                    "cells": cell_count(masks),
                    "mask_shape": shape_of(masks),
                    "flow_shape": shape_of(flows[1]) if len(flows) > 1 else [],
                    "cellprob_shape": shape_of(flows[2]) if len(flows) > 2 else [],
                    "mask_path": write_mask_artifact(
                        args.mask_output_dir, path, run_index, masks
                    ),
                    "timing": None,
                    "rss_current_kb": rss_current_kb(),
                    "rss_peak_kb": rss_peak_kb(),
                }
            )

    summary = {
        "implementation": "cellpose-python",
        "backend": "pytorch",
        "timestamp_unix_s": int(time.time()),
        "device": args.device,
        "requested_dtype": "F32",
        "execution_dtype": "F32",
        "cuda_compute_capability": (
            torch.cuda.get_device_capability(0)[0] * 10
            + torch.cuda.get_device_capability(0)[1]
            if torch.cuda.is_available() and use_gpu
            else None
        ),
        "model_path": args.pretrained_model,
        "diameter": args.diameter,
        "batch_size": args.batch_size,
        "flow_threshold": args.flow_threshold,
        "cellprob_threshold": args.cellprob_threshold,
        "min_size": args.min_size,
        "compute_masks": not args.flows_only,
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "model_load_s": model_load_s,
        "images": images,
        "total_eval_s": time.perf_counter() - total_start,
        "rss_current_kb": rss_current_kb(),
        "rss_peak_kb": rss_peak_kb(),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n")
    else:
        json.dump(summary, sys.stdout, indent=2)
        print()


if __name__ == "__main__":
    main()
