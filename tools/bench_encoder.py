#!/usr/bin/env python3
"""Isolated Cellpose-SAM encoder/forward benchmark for PyTorch."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained-model", "--pretrained_model", default="cpsam")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--bsize", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def rss_peak_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def rss_current_kb() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def sync(device: str) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_step(device: str, totals: dict[str, float], key: str, fn):
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    totals[key] = totals.get(key, 0.0) + (time.perf_counter() - t0)
    return out


def detailed_encoder_timing(model, x, device: str) -> dict:
    from segment_anything.modeling.image_encoder import add_decomposed_rel_pos

    totals: dict[str, float] = {}
    block_timings = []
    total_start = time.perf_counter()
    encoder = model.net.encoder

    y = timed_step(device, totals, "patch_embed_s", lambda: encoder.patch_embed(x))
    if encoder.pos_embed is not None:
        y = timed_step(device, totals, "pos_embed_s", lambda: y + encoder.pos_embed)

    blocks_start = time.perf_counter()
    for block_index, block in enumerate(encoder.blocks):
        block_totals: dict[str, float] = {"block_index": block_index}
        block_start = time.perf_counter()

        shortcut = y
        y_norm = timed_step(device, block_totals, "norm1_s", lambda: block.norm1(y))
        b, h, w, c = y_norm.shape
        attn_mod = block.attn
        attn_start = time.perf_counter()

        qkv = timed_step(
            device,
            block_totals,
            "attention_qkv_s",
            lambda: attn_mod.qkv(y_norm)
            .reshape(b, h * w, 3, attn_mod.num_heads, -1)
            .permute(2, 0, 3, 1, 4)
            .reshape(3, b * attn_mod.num_heads, h * w, -1),
        )
        q, k, v = qkv.unbind(0)
        attn = timed_step(
            device,
            block_totals,
            "attention_qk_matmul_s",
            lambda: (q * attn_mod.scale) @ k.transpose(-2, -1),
        )
        if getattr(attn_mod, "use_rel_pos", False):
            attn = timed_step(
                device,
                block_totals,
                "attention_rel_pos_s",
                lambda: add_decomposed_rel_pos(
                    attn,
                    q,
                    attn_mod.rel_pos_h,
                    attn_mod.rel_pos_w,
                    (h, w),
                    (h, w),
                ),
            )
        attn = timed_step(
            device,
            block_totals,
            "attention_softmax_s",
            lambda: attn.softmax(dim=-1),
        )
        attn_out = timed_step(
            device,
            block_totals,
            "attention_av_matmul_s",
            lambda: (attn @ v)
            .view(b, attn_mod.num_heads, h, w, -1)
            .permute(0, 2, 3, 1, 4)
            .reshape(b, h, w, -1),
        )
        attn_out = timed_step(
            device,
            block_totals,
            "attention_proj_s",
            lambda: attn_mod.proj(attn_out),
        )
        block_totals["attention_s"] = time.perf_counter() - attn_start

        y = timed_step(device, block_totals, "residual_s", lambda: shortcut + attn_out)
        norm2 = timed_step(device, block_totals, "norm2_s", lambda: block.norm2(y))
        mlp = timed_step(device, block_totals, "mlp_lin1_s", lambda: block.mlp.lin1(norm2))
        mlp = timed_step(device, block_totals, "mlp_activation_s", lambda: block.mlp.act(mlp))
        mlp = timed_step(device, block_totals, "mlp_lin2_s", lambda: block.mlp.lin2(mlp))
        y = timed_step(device, block_totals, "norm2_mlp_s", lambda: y + mlp)
        block_totals["total_s"] = time.perf_counter() - block_start
        block_timings.append(block_totals)

    totals["blocks_s"] = time.perf_counter() - blocks_start
    y = timed_step(device, totals, "neck_s", lambda: encoder.neck(y.permute(0, 3, 1, 2)))
    totals["total_s"] = time.perf_counter() - total_start
    del y

    block_sum_keys = [
        "norm1_s",
        "attention_s",
        "residual_s",
        "norm2_mlp_s",
        "attention_qkv_s",
        "attention_qk_matmul_s",
        "attention_rel_pos_s",
        "attention_softmax_s",
        "attention_av_matmul_s",
        "attention_proj_s",
        "norm2_s",
        "mlp_lin1_s",
        "mlp_activation_s",
        "mlp_lin2_s",
    ]
    for key in block_sum_keys:
        totals[key if key.startswith("attention_") else f"block_{key}"] = float(
            sum(float(b.get(key, 0.0)) for b in block_timings)
        )
    totals["block_count"] = len(block_timings)
    totals["block_total_s"] = float(sum(float(b["total_s"]) for b in block_timings))
    totals["slowest_blocks"] = [
        {
            "block_index": int(b["block_index"]),
            "total_s": float(b["total_s"]),
            "attention_s": float(b["attention_s"]),
            "norm2_mlp_s": float(b["norm2_mlp_s"]),
            "norm2_s": float(b["norm2_s"]),
            "mlp_lin1_s": float(b["mlp_lin1_s"]),
            "mlp_activation_s": float(b["mlp_activation_s"]),
            "mlp_lin2_s": float(b["mlp_lin2_s"]),
            "rel_pos_s": float(b.get("attention_rel_pos_s", 0.0)),
            "softmax_s": float(b["attention_softmax_s"]),
        }
        for b in sorted(block_timings, key=lambda item: item["total_s"], reverse=True)[:5]
    ]
    return totals


def main() -> None:
    args = parse_args()
    if args.batch <= 0:
        raise SystemExit("--batch must be greater than zero")
    if args.runs <= 0:
        raise SystemExit("--runs must be greater than zero")

    import torch
    from cellpose import models

    use_gpu = args.device.startswith("cuda")
    load_start = time.perf_counter()
    model = models.CellposeModel(
        gpu=use_gpu,
        pretrained_model=args.pretrained_model,
        use_bfloat16=False,
    )
    model.net.eval()
    model_load_s = time.perf_counter() - load_start

    torch_device = model.device
    x = torch.zeros(
        (args.batch, 3, args.bsize, args.bsize),
        dtype=torch.float32,
        device=torch_device,
    )

    with torch.no_grad():
        for _ in range(args.warmup):
            _ = model.net.encoder(x)
            sync(args.device)
            pred, style = model.net(x)
            sync(args.device)
            del pred, style

        encoder_runs = []
        forward_runs = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            enc = model.net.encoder(x)
            sync(args.device)
            encoder_runs.append(time.perf_counter() - t0)
            del enc

            t0 = time.perf_counter()
            pred, style = model.net(x)
            sync(args.device)
            forward_runs.append(time.perf_counter() - t0)
            del pred, style

        detailed = detailed_encoder_timing(model, x, args.device)

    summary = {
        "implementation": "cellpose-python",
        "backend": "pytorch",
        "timestamp_unix_s": int(time.time()),
        "device": args.device,
        "actual_device": str(torch_device),
        "requested_dtype": "F32",
        "execution_dtype": "F32",
        "cuda_compute_capability": (
            torch.cuda.get_device_capability(0)[0] * 10
            + torch.cuda.get_device_capability(0)[1]
            if torch.cuda.is_available() and use_gpu
            else None
        ),
        "model_path": args.pretrained_model,
        "batch": args.batch,
        "bsize": args.bsize,
        "warmup_runs": args.warmup,
        "measured_runs": args.runs,
        "model_load_s": model_load_s,
        "encoder_runs": encoder_runs,
        "forward_runs": forward_runs,
        "encoder_sum_s": float(sum(encoder_runs)),
        "forward_sum_s": float(sum(forward_runs)),
        "detailed_encoder_timing": detailed,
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
