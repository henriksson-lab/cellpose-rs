#!/usr/bin/env python3
"""Compare Rust and Python Cellpose benchmark JSON summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--max-speed-ratio", type=float, default=2.0)
    parser.add_argument("--max-image-speed-ratio", type=float, default=None)
    parser.add_argument("--max-rss-ratio", type=float, default=1.25)
    parser.add_argument("--allow-cell-delta", type=int, default=0)
    parser.add_argument("--min-foreground-iou", type=float, default=None)
    parser.add_argument("--min-mean-best-iou", type=float, default=None)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except OSError as exc:
        raise SystemExit(f"failed to read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"failed to parse {path}: {exc}") from exc


def image_key(image: dict) -> tuple[str, int]:
    return (Path(str(image["path"])).name, int(image.get("run_index", 0)))


def index_images(summary: dict, label: str) -> dict[tuple[str, int], dict]:
    indexed = {}
    for image in summary.get("images", []):
        key = image_key(image)
        if key in indexed:
            raise SystemExit(f"{label}: duplicate image/run entry: {key}")
        indexed[key] = image
    return indexed


def ratio(numerator: float | int | None, denominator: float | int | None) -> float | None:
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def fmt_ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}x"


def fmt_score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def mask_metrics(rust_image: dict, python_image: dict) -> dict[str, float] | None:
    rust_mask_path = rust_image.get("mask_path")
    python_mask_path = python_image.get("mask_path")
    if not rust_mask_path and not python_mask_path:
        return None
    if not rust_mask_path or not python_mask_path:
        raise SystemExit(
            f"mask artifact missing for {image_key(rust_image)}: "
            f"rust={rust_mask_path}, python={python_mask_path}"
        )

    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit("mask comparison requires numpy") from exc

    rust_mask = np.load(rust_mask_path)
    python_mask = np.load(python_mask_path)
    if rust_mask.shape != python_mask.shape:
        raise SystemExit(
            f"mask shape mismatch for {image_key(rust_image)}: "
            f"rust={rust_mask.shape}, python={python_mask.shape}"
        )

    rust_mask = rust_mask.astype(np.int64, copy=False)
    python_mask = python_mask.astype(np.int64, copy=False)
    rust_fg = rust_mask > 0
    python_fg = python_mask > 0
    fg_union = np.logical_or(rust_fg, python_fg).sum()
    foreground_iou = (
        1.0
        if fg_union == 0
        else float(np.logical_and(rust_fg, python_fg).sum()) / float(fg_union)
    )

    rust_max = int(rust_mask.max(initial=0))
    python_max = int(python_mask.max(initial=0))
    if rust_max == 0 and python_max == 0:
        return {
            "foreground_iou": foreground_iou,
            "mean_best_iou": 1.0,
            "rust_mean_best_iou": 1.0,
            "python_mean_best_iou": 1.0,
        }
    if rust_max == 0 or python_max == 0:
        return {
            "foreground_iou": foreground_iou,
            "mean_best_iou": 0.0,
            "rust_mean_best_iou": 0.0,
            "python_mean_best_iou": 0.0,
        }

    rust_areas = np.bincount(rust_mask.ravel(), minlength=rust_max + 1).astype(np.float64)
    python_areas = np.bincount(python_mask.ravel(), minlength=python_max + 1).astype(np.float64)
    both_fg = rust_fg & python_fg
    if not np.any(both_fg):
        return {
            "foreground_iou": foreground_iou,
            "mean_best_iou": 0.0,
            "rust_mean_best_iou": 0.0,
            "python_mean_best_iou": 0.0,
        }

    pair_ids = rust_mask[both_fg] * (python_max + 1) + python_mask[both_fg]
    pair_ids, intersections = np.unique(pair_ids, return_counts=True)
    rust_labels = pair_ids // (python_max + 1)
    python_labels = pair_ids % (python_max + 1)

    rust_best = np.zeros(rust_max + 1, dtype=np.float64)
    python_best = np.zeros(python_max + 1, dtype=np.float64)
    for rust_label, python_label, intersection in zip(rust_labels, python_labels, intersections):
        if rust_label == 0 or python_label == 0:
            continue
        union = rust_areas[rust_label] + python_areas[python_label] - intersection
        iou = 0.0 if union == 0 else float(intersection) / float(union)
        if iou > rust_best[rust_label]:
            rust_best[rust_label] = iou
        if iou > python_best[python_label]:
            python_best[python_label] = iou

    rust_present = rust_areas[1:] > 0
    python_present = python_areas[1:] > 0
    rust_mean = float(rust_best[1:][rust_present].mean()) if np.any(rust_present) else 1.0
    python_mean = float(python_best[1:][python_present].mean()) if np.any(python_present) else 1.0
    return {
        "foreground_iou": foreground_iou,
        "mean_best_iou": (rust_mean + python_mean) / 2.0,
        "rust_mean_best_iou": rust_mean,
        "python_mean_best_iou": python_mean,
    }


def main() -> int:
    args = parse_args()
    rust = load_json(args.rust)
    python = load_json(args.python)

    rust_images = index_images(rust, "rust")
    python_images = index_images(python, "python")
    if set(rust_images) != set(python_images):
        only_rust = sorted(set(rust_images) - set(python_images))
        only_python = sorted(set(python_images) - set(rust_images))
        raise SystemExit(
            "benchmark image sets differ: "
            f"only rust={only_rust}, only python={only_python}"
        )

    failed = False
    compare_masks = args.min_foreground_iou is not None or args.min_mean_best_iou is not None
    rust_eval_total = 0.0
    python_eval_total = 0.0
    header = "image\trun\trust_cells\tpython_cells\trust_s\tpython_s\tspeed_ratio"
    if compare_masks:
        header += "\tfg_iou\tmean_best_iou"
    print(header)
    for key in sorted(rust_images):
        rust_image = rust_images[key]
        python_image = python_images[key]
        rust_eval_total += float(rust_image["eval_s"])
        python_eval_total += float(python_image["eval_s"])
        cell_delta = abs(int(rust_image["cells"]) - int(python_image["cells"]))
        speed_ratio = ratio(rust_image["eval_s"], python_image["eval_s"])
        row_failed = cell_delta > args.allow_cell_delta or speed_ratio is None
        if args.max_image_speed_ratio is not None and speed_ratio is not None:
            row_failed = row_failed or speed_ratio > args.max_image_speed_ratio
        metrics = mask_metrics(rust_image, python_image) if compare_masks else None
        if compare_masks and metrics is None:
            raise SystemExit(
                f"mask comparison requested but no mask artifacts found for {key}"
            )
        if metrics is not None and args.min_foreground_iou is not None:
            row_failed = row_failed or metrics["foreground_iou"] < args.min_foreground_iou
        if metrics is not None and args.min_mean_best_iou is not None:
            row_failed = row_failed or metrics["mean_best_iou"] < args.min_mean_best_iou
        failed |= row_failed
        marker = " FAIL" if row_failed else ""
        row = (
            f"{key[0]}\t{key[1]}\t{rust_image['cells']}\t{python_image['cells']}\t"
            f"{rust_image['eval_s']:.3f}\t{python_image['eval_s']:.3f}\t"
            f"{fmt_ratio(speed_ratio)}{marker}"
        )
        if compare_masks:
            row += (
                f"\t{fmt_score(metrics['foreground_iou'])}"
                f"\t{fmt_score(metrics['mean_best_iou'])}"
            )
        print(row)

    total_ratio = ratio(rust_eval_total, python_eval_total)
    wall_ratio = ratio(rust.get("total_eval_s"), python.get("total_eval_s"))
    rss_ratio = ratio(rust.get("rss_peak_kb"), python.get("rss_peak_kb"))
    if total_ratio is None or total_ratio > args.max_speed_ratio:
        failed = True
    if rss_ratio is not None and rss_ratio > args.max_rss_ratio:
        failed = True

    print()
    print(f"total_speed_ratio\t{fmt_ratio(total_ratio)}")
    print(f"wall_loop_ratio\t{fmt_ratio(wall_ratio)}")
    print(f"peak_rss_ratio\t{fmt_ratio(rss_ratio)}")
    print(f"max_speed_ratio\t{args.max_speed_ratio:.3f}x")
    print(
        "max_image_speed_ratio\t"
        + ("not enforced" if args.max_image_speed_ratio is None else f"{args.max_image_speed_ratio:.3f}x")
    )
    print(f"max_rss_ratio\t{args.max_rss_ratio:.3f}x")
    print(f"allow_cell_delta\t{args.allow_cell_delta}")
    if args.min_foreground_iou is not None:
        print(f"min_foreground_iou\t{args.min_foreground_iou:.4f}")
    if args.min_mean_best_iou is not None:
        print(f"min_mean_best_iou\t{args.min_mean_best_iou:.4f}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
