#!/usr/bin/env python3
"""Run Rust/Python Cellpose inference benchmarks as a model/device matrix.

The script intentionally records failures and skipped combinations instead of
aborting the whole matrix. That makes it suitable for README tables on machines
where some model weights, Python extras, or GPU backends are unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_MODELS = ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]


@dataclass(frozen=True)
class RustConfig:
    backend: str
    features: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--image-path", "--image_path", type=Path)
    input_group.add_argument("--image-list", "--image_list", type=Path)
    input_group.add_argument("--dir", type=Path)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--devices", default="cpu,cuda")
    parser.add_argument("--diameter", type=float, default=30.0)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out-dir", "--out_dir", type=Path, default=Path("benchmark-results/matrix"))
    parser.add_argument("--markdown", type=Path, default=Path("benchmark-results/matrix/README-benchmark.md"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--pythonpath", type=Path, default=Path("orig-cellpose"))
    parser.add_argument("--cargo", default=os.environ.get("CARGO", "cargo +1.98.0"))
    parser.add_argument("--cargo-target-dir", default=os.environ.get("CARGO_TARGET_DIR"))
    parser.add_argument("--python-cache-dir", type=Path, default=Path(".tmp/benchmark-python"))
    parser.add_argument("--cuda-root", default=os.environ.get("CUDA_ROOT", "/usr/local/cuda-13.4"))
    parser.add_argument("--cuda-compute-cap", default=os.environ.get("CUDA_COMPUTE_CAP", "75"))
    parser.add_argument("--rust-cpu-features", default="")
    parser.add_argument("--rust-cuda-features", default="cuda")
    parser.add_argument("--rust-burn-cpu-features", default="burn-flex")
    parser.add_argument("--rust-burn-cuda-features", default="burn-cuda,cuda")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--flows-only", action="store_true")
    parser.add_argument("--mask-artifacts", action="store_true")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    parser.add_argument(
        "--only-incomplete",
        action="store_true",
        help="skip Rust/Python rows that already have ok results in matrix-summary.json",
    )
    parser.add_argument(
        "--check-complete",
        action="store_true",
        help="read matrix-summary.json and fail unless every requested row has real Rust/Python results",
    )
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def input_args(args: argparse.Namespace) -> list[str]:
    if args.image_path is not None:
        return ["--image-path", str(args.image_path)]
    if args.image_list is not None:
        return ["--image-list", str(args.image_list)]
    if args.dir is not None:
        return ["--dir", str(args.dir)]
    return ["--image-list", "demodata/demo5_images.txt"]


def rust_config(model: str, device: str, args: argparse.Namespace) -> RustConfig:
    is_dino = model.startswith("cpdino")
    if is_dino and device == "cuda":
        return RustConfig("burn", args.rust_burn_cuda_features)
    if is_dino:
        return RustConfig("burn", args.rust_burn_cpu_features)
    if device == "cuda":
        return RustConfig("candle", args.rust_cuda_features)
    return RustConfig("candle", args.rust_cpu_features)


def model_cache_dir() -> Path:
    override = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH")
    if override:
        return Path(override)
    return Path.home() / ".cellpose" / "models"


def model_cache_name(model: str) -> str:
    if model == "cpdino_vitb":
        return "cpdino-vitb"
    if model in ("cpdino_vitl", "cpdino-vitl"):
        return "cpdino"
    return model


def model_is_available(model: str) -> bool:
    path = Path(model)
    if path.exists():
        return True
    if model in DEFAULT_MODELS or model in ("cpdino_vitb", "cpdino_vitl", "cpdino-vitl"):
        return (model_cache_dir() / model_cache_name(model)).exists()
    return True


def result_path(args: argparse.Namespace, implementation: str, model: str, device: str) -> Path:
    safe_model = model.replace("/", "_")
    return args.out_dir / f"{implementation}-{device}-{safe_model}.json"


def mask_dir(args: argparse.Namespace, implementation: str, model: str, device: str) -> Path:
    safe_model = model.replace("/", "_")
    return args.out_dir / "masks" / f"{implementation}-{device}-{safe_model}"


def run_command(
    command: list[str],
    env: dict[str, str],
    cwd: Path,
    timeout: int,
) -> tuple[str, str | None]:
    printable = " ".join(shlex.quote(part) for part in command)
    print(f"+ {printable}", flush=True)
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout", f"timed out after {timeout}s"
    if completed.returncode != 0:
        tail = "\n".join(completed.stdout.splitlines()[-20:])
        return "failed", tail
    return "ok", None


def run_rust(args: argparse.Namespace, model: str, device: str, repo: Path) -> dict[str, Any]:
    if not args.allow_downloads and not model_is_available(model):
        config = rust_config(model, device, args)
        return {
            "status": "skipped",
            "error": f"missing cached model {model_cache_dir() / model_cache_name(model)}",
            "backend": config.backend,
            "features": config.features,
        }
    output = result_path(args, "rust", model, device)
    config = rust_config(model, device, args)
    command = [*shlex.split(args.cargo), "run", "--release"]
    if config.features:
        command += ["--features", config.features]
    command += [
        "--example",
        "inference_benchmark",
        "--",
        *input_args(args),
        "--pretrained-model",
        model,
        "--backend",
        config.backend,
        "--device",
        device,
        "--diameter",
        str(args.diameter),
        "--batch-size",
        str(args.batch_size),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--no-timing",
        "--output",
        str(output),
    ]
    if args.flows_only:
        command.append("--flows-only")
    if args.mask_artifacts:
        command += ["--mask-output-dir", str(mask_dir(args, "rust", model, device))]

    env = os.environ.copy()
    if args.cargo_target_dir:
        env["CARGO_TARGET_DIR"] = args.cargo_target_dir
    if device == "cuda":
        env["CUDA_ROOT"] = args.cuda_root
        env["CUDA_HOME"] = args.cuda_root
        env["CUDA_PATH"] = args.cuda_root
        env["CUDA_COMPUTE_CAP"] = args.cuda_compute_cap
        env.setdefault("CUDARC_CUDA_VERSION", cuda_version_env_value(args.cuda_root))
        env["PATH"] = f"{args.cuda_root}/bin:{env.get('PATH', '')}"
        env["LD_LIBRARY_PATH"] = f"{args.cuda_root}/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    status, error = run_command(command, env, repo, args.timeout)
    return load_run_result(output, status, error, config.backend, config.features)


def cuda_version_env_value(cuda_root: str) -> str:
    version = Path(cuda_root).name.removeprefix("cuda-")
    parts = version.split(".", 1)
    if len(parts) == 2 and all(part.isdigit() for part in parts):
        major, minor = parts
        if int(major) == 13:
            # cudarc lags behind new 13.x toolkits; its 13.0 bindings work with them.
            return "13000"
        return f"{int(major)}0{int(minor)}0"
    return "13000"


def run_python(args: argparse.Namespace, model: str, device: str, repo: Path) -> dict[str, Any]:
    if not args.allow_downloads and not model_is_available(model):
        return {
            "status": "skipped",
            "error": f"missing cached model {model_cache_dir() / model_cache_name(model)}",
            "backend": "pytorch",
            "features": "",
        }
    output = result_path(args, "python", model, device)
    command = [
        args.python,
        "tools/bench_inference.py",
        *input_args(args),
        "--pretrained-model",
        model,
        "--device",
        device,
        "--diameter",
        str(args.diameter),
        "--batch-size",
        str(args.batch_size),
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--output",
        str(output),
    ]
    if args.flows_only:
        command.append("--flows-only")
    if args.mask_artifacts:
        command += ["--mask-output-dir", str(mask_dir(args, "python", model, device))]

    env = os.environ.copy()
    cache_dir = args.python_cache_dir
    matplotlib_dir = cache_dir / "matplotlib"
    xdg_cache_dir = cache_dir / "xdg-cache"
    torch_dir = cache_dir / "torch"
    for path in (matplotlib_dir, xdg_cache_dir, torch_dir):
        path.mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(matplotlib_dir))
    env.setdefault("XDG_CACHE_HOME", str(xdg_cache_dir))
    env.setdefault("TORCH_HOME", str(torch_dir))
    if args.pythonpath:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            str(args.pythonpath)
            if not existing
            else f"{args.pythonpath}{os.pathsep}{existing}"
        )
    status, error = run_command(command, env, repo, args.timeout)
    return load_run_result(output, status, error, "pytorch", "")


def load_run_result(
    output: Path, status: str, error: str | None, backend: str, features: str
) -> dict[str, Any]:
    if status == "ok":
        try:
            data = json.loads(output.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "status": "failed",
                "error": f"could not read result JSON {output}: {exc}",
                "backend": backend,
                "features": features,
            }
        data["status"] = "ok"
        data["features"] = features
        return data
    return {"status": status, "error": error, "backend": backend, "features": features}


def image_eval(summary: dict[str, Any]) -> float | None:
    """Mean over images of each image's median evaluation time across runs."""
    if summary.get("status") != "ok":
        return None
    times: dict[str, list[float]] = {}
    for image in summary.get("images", []):
        times.setdefault(image["path"], []).append(float(image["eval_s"]))
    if not times:
        return None
    return statistics.mean(statistics.median(values) for values in times.values())


def peak_rss(summary: dict[str, Any]) -> int | None:
    if summary.get("status") != "ok":
        return None
    value = summary.get("rss_peak_kb")
    return None if value is None else int(value)


def cell_counts(summary: dict[str, Any]) -> list[int] | None:
    if summary.get("status") != "ok":
        return None
    return [int(image.get("cells", 0)) for image in summary.get("images", [])]


def fmt_seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"


def fmt_mib(value_kb: int | None) -> str:
    return "n/a" if value_kb is None else f"{value_kb / 1024.0:.0f} MiB"


def fmt_ratio(a: float | int | None, b: float | int | None) -> str:
    if a is None or b in (None, 0):
        return "n/a"
    return f"{float(a) / float(b):.2f}x"


def status_label(summary: dict[str, Any]) -> str:
    if summary.get("status") == "ok":
        return "ok"
    error = str(summary.get("error") or summary.get("status"))
    first = error.splitlines()[0] if error else str(summary.get("status"))
    return f"{summary.get('status')}: {first[:80]}"


def parity_label(rust: dict[str, Any], python: dict[str, Any]) -> str:
    rust_counts = cell_counts(rust)
    python_counts = cell_counts(python)
    if rust_counts is None or python_counts is None:
        return "n/a"
    if len(rust_counts) != len(python_counts):
        return "different image count"
    deltas = [abs(a - b) for a, b in zip(rust_counts, python_counts)]
    if not deltas:
        return "n/a"
    max_delta = max(deltas)
    return "exact cells" if max_delta == 0 else f"max cell delta {max_delta}"


def markdown_table(results: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    rows = [
        "| Model | Device | Rust backend | Rust s/image | Python s/image | Speed Rust/Python | Rust peak RSS | Python peak RSS | RSS Rust/Python | Parity | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    models = sorted(
        {key[1] for key in results},
        key=lambda m: DEFAULT_MODELS.index(m) if m in DEFAULT_MODELS else 99,
    )
    devices = sorted(
        {key[2] for key in results},
        key=lambda d: ["cpu", "cuda"].index(d) if d in ["cpu", "cuda"] else 99,
    )
    for model in models:
        for device in devices:
            rust = results.get(("rust", model, device), {"status": "missing"})
            python = results.get(("python", model, device), {"status": "missing"})
            rust_s = image_eval(rust)
            python_s = image_eval(python)
            rust_rss = peak_rss(rust)
            python_rss = peak_rss(python)
            backend = str(rust.get("backend", "n/a"))
            features = str(rust.get("features", ""))
            if features:
                backend = f"{backend} ({features})"
            status = "ok" if rust.get("status") == "ok" and python.get("status") == "ok" else f"Rust {status_label(rust)}; Python {status_label(python)}"
            rows.append(
                "| "
                + " | ".join(
                    [
                        model,
                        device,
                        backend,
                        fmt_seconds(rust_s),
                        fmt_seconds(python_s),
                        fmt_ratio(rust_s, python_s),
                        fmt_mib(rust_rss),
                        fmt_mib(python_rss),
                        fmt_ratio(rust_rss, python_rss),
                        parity_label(rust, python),
                        status.replace("|", "/"),
                    ]
                )
                + " |"
            )
    return "\n".join(rows) + "\n"


def write_outputs(
    args: argparse.Namespace, results: dict[tuple[str, str, str], dict[str, Any]]
) -> tuple[Path, str]:
    summary_path = args.out_dir / "matrix-summary.json"
    serializable = {
        f"{impl}/{model}/{device}": result
        for (impl, model, device), result in sorted(results.items())
    }
    summary_path.write_text(json.dumps(serializable, indent=2) + "\n")

    markdown = markdown_table(results)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(markdown)
    return summary_path, markdown


def incomplete_rows(
    models: list[str],
    devices: list[str],
    results: dict[tuple[str, str, str], dict[str, Any]],
) -> list[str]:
    incomplete = []
    for model in models:
        for device in devices:
            rust = results.get(("rust", model, device), {"status": "missing"})
            python = results.get(("python", model, device), {"status": "missing"})
            problems = []
            if rust.get("status") != "ok":
                problems.append(f"Rust {status_label(rust)}")
            if python.get("status") != "ok":
                problems.append(f"Python {status_label(python)}")
            if rust.get("status") == "ok" and image_eval(rust) is None:
                problems.append("Rust missing eval_s")
            if python.get("status") == "ok" and image_eval(python) is None:
                problems.append("Python missing eval_s")
            if rust.get("status") == "ok" and peak_rss(rust) is None:
                problems.append("Rust missing rss_peak_kb")
            if python.get("status") == "ok" and peak_rss(python) is None:
                problems.append("Python missing rss_peak_kb")
            if parity_label(rust, python) == "n/a":
                problems.append("missing parity")
            if problems:
                incomplete.append(f"{model}/{device}: {'; '.join(problems)}")
    return incomplete


def load_existing_results(summary_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    if not summary_path.exists():
        return {}
    try:
        data = json.loads(summary_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    results: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, result in data.items():
        parts = key.split("/")
        if len(parts) != 3 or not isinstance(result, dict):
            continue
        results[(parts[0], parts[1], parts[2])] = result
    return results


def main() -> int:
    args = parse_args()
    repo = Path.cwd()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = split_csv(args.models)
    devices = split_csv(args.devices)
    results = load_existing_results(args.out_dir / "matrix-summary.json")

    if args.check_complete:
        missing = incomplete_rows(models, devices, results)
        if missing:
            print("Benchmark matrix is incomplete:", file=sys.stderr)
            for row in missing:
                print(f"- {row}", file=sys.stderr)
            return 1
        print(markdown_table(results))
        return 0

    for model in models:
        for device in devices:
            rust_key = ("rust", model, device)
            python_key = ("python", model, device)
            if args.only_incomplete and results.get(rust_key, {}).get("status") == "ok":
                print(f"+ skip existing ok Rust row {model}/{device}", flush=True)
            else:
                results[rust_key] = run_rust(args, model, device, repo)
            summary_path, markdown = write_outputs(args, results)
            if args.only_incomplete and results.get(python_key, {}).get("status") == "ok":
                print(f"+ skip existing ok Python row {model}/{device}", flush=True)
            else:
                results[python_key] = run_python(args, model, device, repo)
            summary_path, markdown = write_outputs(args, results)
    print()
    print(markdown)
    print(f"Wrote {summary_path}")
    print(f"Wrote {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
