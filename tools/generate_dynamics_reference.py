#!/usr/bin/env python3
"""Generate small Python Cellpose dynamics reference fixtures.

The fixtures are intentionally tiny and JSON-encoded so Rust tests can load
them without adding numpy/npz parsing dependencies. They cover the behavior
that the CUDA dynamics path must preserve.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def load_cellpose_dynamics(repo_root: Path):
    sys.path.insert(0, str(repo_root / "orig-cellpose"))
    from cellpose import dynamics  # type: ignore

    return dynamics


def flatten(array: np.ndarray) -> list[float] | list[int]:
    return array.reshape(-1).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tests/fixtures/dynamics_reference.json"),
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dynamics = load_cellpose_dynamics(repo_root)
    device = torch.device(args.device)

    d_p = np.array(
        [
            [
                [0.00, 0.08, -0.05, 0.11, -0.07, 0.03],
                [0.04, 0.15, -0.09, 0.20, -0.13, 0.02],
                [-0.03, 0.06, 0.18, -0.22, 0.09, -0.04],
                [0.12, -0.18, 0.07, 0.16, -0.11, 0.05],
                [-0.06, 0.10, -0.14, 0.08, 0.04, -0.02],
            ],
            [
                [0.03, -0.10, 0.06, 0.14, -0.04, 0.02],
                [-0.08, 0.11, 0.17, -0.15, 0.05, -0.09],
                [0.10, -0.03, 0.04, 0.19, -0.12, 0.07],
                [-0.05, 0.13, -0.16, 0.02, 0.09, -0.11],
                [0.06, -0.07, 0.12, -0.04, 0.15, -0.03],
            ],
        ],
        dtype=np.float32,
    )
    inds_y = np.array([0, 0, 1, 2, 3, 4, 4], dtype=np.int64)
    inds_x = np.array([0, 5, 2, 3, 1, 0, 5], dtype=np.int64)
    niter = 9
    steps = dynamics.steps_interp(d_p, (inds_y, inds_x), niter, device=device)
    if torch.is_tensor(steps):
        steps = steps.detach().cpu().numpy()

    masks = np.array(
        [
            [0, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 0, 2],
            [0, 0, 1, 0, 2, 2],
            [3, 0, 0, 0, 2, 0],
            [3, 3, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    mask_flows = dynamics.masks_to_flows_gpu(masks, device=device)
    if torch.is_tensor(mask_flows):
        mask_flows = mask_flows.detach().cpu().numpy()
    mask_flows = np.asarray(mask_flows, dtype=np.float32)

    fixture = {
        "device": args.device,
        "steps_interp": {
            "d_p_shape": list(d_p.shape),
            "d_p": flatten(d_p),
            "inds_y": inds_y.tolist(),
            "inds_x": inds_x.tolist(),
            "niter": niter,
            "output_shape": list(steps.shape),
            "output": flatten(np.asarray(steps, dtype=np.float32)),
        },
        "masks_to_flows_gpu": {
            "masks_shape": list(masks.shape),
            "masks": flatten(masks),
            "output_shape": list(mask_flows.shape),
            "output": flatten(mask_flows),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    main()
