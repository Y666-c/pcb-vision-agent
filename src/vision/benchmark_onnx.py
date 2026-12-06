"""Same-hardware PyTorch vs ONNX Runtime benchmark for PCB-Vision-Agent.

Measures both:
1. Model-only forward latency (fixed FP32 1x3xHxW tensor, excluding I/O and NMS).
2. End-to-end per-board latency (letterbox preprocess + device copy + forward + NMS).

Strictly enforces same-device comparison (CPU vs CPU, GPU vs GPU) and verifies
the active ONNX Runtime Execution Provider so GPU PyTorch is never accidentally
benchmarked against CPU fallback ONNX Runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PT = PROJECT_ROOT / "weights" / "pcb_yolo11s_best.pt"
DEFAULT_ONNX = PROJECT_ROOT / "weights" / "pcb_yolo11s_best.onnx"
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "data" / "yolo" / "images" / "test"
DEFAULT_OUT_JSON = PROJECT_ROOT / "eval" / "week1_local_benchmark.json"


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    """Compute mean, P50, P95 latency (ms) and throughput (FPS)."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def make_ort_session(onnx_path: Path, device: str, cpu_threads: int) -> tuple[ort.InferenceSession, list[str]]:
    """Create an ONNX Runtime session and return (session, active_providers)."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = cpu_threads
    opts.inter_op_num_threads = 1

    requested = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device == "cuda"
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=requested)
    return sess, sess.get_providers()


def bench_pytorch_model_only(
    pt_path: Path,
    imgsz: int,
    device: str,
    warmup: int,
    runs: int,
    cpu_threads: int,
) -> dict:
    """Benchmark pure PyTorch FP32 forward pass on a fixed tensor."""
    if device == "cpu":
        torch.set_num_threads(cpu_threads)

    torch_dev = torch.device("cuda:0" if device == "cuda" else "cpu")
    model = YOLO(str(pt_path))
    net = model.model.eval().float().to(torch_dev)
    dummy = torch.randn(1, 3, imgsz, imgsz, dtype=torch.float32, device=torch_dev)

    def _step() -> None:
        with torch.no_grad():
            _ = net(dummy)
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(warmup):
        _step()

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _step()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "backend": "PyTorch FP32",
        "device": device,
        "scope": "model_only",
        "sync_method": "torch.cuda.synchronize()" if device == "cuda" else "cpu_synchronous",
        "threads": cpu_threads if device == "cpu" else None,
        **summarize_latencies(times_ms),
    }


def bench_onnx_model_only(
    onnx_path: Path,
    imgsz: int,
    device: str,
    warmup: int,
    runs: int,
    cpu_threads: int,
) -> dict | None:
    """Benchmark pure ONNX Runtime FP32 session.run() on a fixed tensor."""
    sess, active_providers = make_ort_session(onnx_path, device=device, cpu_threads=cpu_threads)
    if device == "cuda" and "CUDAExecutionProvider" not in active_providers:
        print(
            f"[warn] Requested CUDAExecutionProvider for ONNX, but active providers={active_providers}. "
            "Skipping GPU ONNX to avoid comparing GPU PyTorch against CPU ONNX."
        )
        return None

    input_name = sess.get_inputs()[0].name
    dummy = np.random.default_rng(42).random((1, 3, imgsz, imgsz), dtype=np.float32)

    for _ in range(warmup):
        _ = sess.run(None, {input_name: dummy})

    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {input_name: dummy})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "backend": "ONNX Runtime FP32",
        "device": device,
        "scope": "model_only",
        "active_providers": active_providers,
        "sync_method": "ort_session_run_sync",
        "threads": cpu_threads if device == "cpu" else None,
        **summarize_latencies(times_ms),
    }


def bench_ultralytics_e2e(
    model_path: Path,
    backend_label: str,
    image_paths: list[Path],
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    warmup: int,
    runs: int,
    cpu_threads: int,
) -> dict | None:
    """Benchmark end-to-end per-board inference (read + letterbox + transfer + forward + NMS)."""
    if device == "cpu":
        torch.set_num_threads(cpu_threads)
    if backend_label.startswith("ONNX") and device == "cuda":
        _, active = make_ort_session(model_path, device="cuda", cpu_threads=cpu_threads)
        if "CUDAExecutionProvider" not in active:
            return None

    model = YOLO(str(model_path), task="detect")
    dev_arg = 0 if device == "cuda" else "cpu"

    for i in range(warmup):
        _ = model.predict(
            str(image_paths[i % len(image_paths)]),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=dev_arg,
            half=False,
            verbose=False,
        )
        if device == "cuda":
            torch.cuda.synchronize()

    times_ms: list[float] = []
    for i in range(runs):
        img = str(image_paths[i % len(image_paths)])
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.predict(
            img,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=dev_arg,
            half=False,
            verbose=False,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "backend": backend_label,
        "device": device,
        "scope": "e2e_per_board",
        "includes": "imread + letterbox + H2D/D2H + forward + NMS",
        "threads": cpu_threads if device == "cpu" else None,
        **summarize_latencies(times_ms),
    }


def attach_speedups(records: list[dict]) -> list[dict]:
    """Compute ONNX speedup relative to same-device, same-scope PyTorch baseline."""
    pt_lookup = {
        (r["device"], r["scope"]): r["mean_ms"]
        for r in records
        if r["backend"].startswith("PyTorch")
    }
    for r in records:
        base_ms = pt_lookup.get((r["device"], r["scope"]))
        if base_ms and r["mean_ms"] > 0:
            r["speedup_vs_pt"] = round(base_ms / r["mean_ms"], 2)
        else:
            r["speedup_vs_pt"] = None
    return records


def format_markdown_table(records: list[dict]) -> str:
    """Render benchmark results as a GitHub Markdown table."""
    lines = [
        "| Device | Scope | Backend | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Speedup vs PT |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        sp = f"{r['speedup_vs_pt']:.2f}x" if r.get("speedup_vs_pt") is not None else "-"
        lines.append(
            f"| {r['device']} | {r['scope']} | {r['backend']} | "
            f"{r['mean_ms']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['fps']:.2f} | {sp} |"
        )
    return "\n".join(lines)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Same-hardware PyTorch vs ONNX Runtime benchmark.")
    parser.add_argument("--pt-model", type=Path, default=DEFAULT_PT)
    parser.add_argument("--onnx-model", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--cpu-threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--devices", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUT_JSON)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.pt_model.exists():
        raise FileNotFoundError(f"PyTorch weights not found: {args.pt_model}")
    if not args.onnx_model.exists():
        raise FileNotFoundError(f"ONNX model not found: {args.onnx_model}")

    image_paths = sorted(args.images_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg test images found in {args.images_dir}")

    target_devices = ["cpu", "cuda"] if args.devices == "both" else [args.devices]
    if "cuda" in target_devices and not torch.cuda.is_available():
        print("[warn] CUDA not available on this machine; running CPU benchmark only.")
        target_devices = [d for d in target_devices if d != "cuda"]

    results: list[dict] = []
    for dev in target_devices:
        print(f"\n--- Benchmarking on {dev.upper()} (warmup={args.warmup}, runs={args.runs}) ---")
        results.append(
            bench_pytorch_model_only(args.pt_model, args.imgsz, dev, args.warmup, args.runs, args.cpu_threads)
        )
        ox_m = bench_onnx_model_only(args.onnx_model, args.imgsz, dev, args.warmup, args.runs, args.cpu_threads)
        if ox_m is not None:
            results.append(ox_m)

        pt_e2e = bench_ultralytics_e2e(
            args.pt_model, "PyTorch FP32", image_paths, args.imgsz, args.conf, args.iou,
            dev, args.warmup, args.runs, args.cpu_threads,
        )
        if pt_e2e is not None:
            results.append(pt_e2e)
        ox_e2e = bench_ultralytics_e2e(
            args.onnx_model, "ONNX Runtime FP32", image_paths, args.imgsz, args.conf, args.iou,
            dev, args.warmup, args.runs, args.cpu_threads,
        )
        if ox_e2e is not None:
            results.append(ox_e2e)

    attach_speedups(results)
    md_table = format_markdown_table(results)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
            "ort_available_providers": ort.get_available_providers(),
        },
        "config": {
            "pt_model": os.path.relpath(args.pt_model, PROJECT_ROOT).replace("\\", "/"),
            "onnx_model": os.path.relpath(args.onnx_model, PROJECT_ROOT).replace("\\", "/"),
            "images_dir": os.path.relpath(args.images_dir, PROJECT_ROOT).replace("\\", "/"),
            "num_unique_test_images": len(image_paths),
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "warmup": args.warmup,
            "runs": args.runs,
            "cpu_threads": args.cpu_threads,
        },
        "results": results,
        "markdown_table": md_table,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Same-Hardware Benchmark Summary ===")
    print(md_table)
    print(f"\nSaved full JSON report -> {args.output_json}")


if __name__ == "__main__":
    main()
