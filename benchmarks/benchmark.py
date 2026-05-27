#!/usr/bin/env python
"""Comprehensive latency and throughput benchmark.

Measures:
- Single-item latency (mean, p50, p95, p99)
- Batch throughput at various batch sizes (1, 2, 4, 8, 16, 32)
- Concurrent request throughput (thread-pool simulation)
- Live server throughput via HTTP (if --server-url is supplied)

Usage::

    # Benchmark the ONNX model directly
    python benchmarks/benchmark.py --model-path models/model_quantized.onnx

    # Benchmark a running server
    python benchmarks/benchmark.py --server-url http://localhost:8000 --runs 500
"""

from __future__ import annotations

import argparse
import concurrent.futures
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BENCHMARK_TEXTS = [
    "This movie was absolutely fantastic!",
    "Terrible film, a complete waste of time.",
    "The performance was mediocre at best.",
    "Outstanding direction and superb acting.",
    "I fell asleep halfway through.",
    "A masterpiece of modern cinema.",
    "Dull, predictable, and painfully long.",
    "Surprisingly moving and beautifully shot.",
]


def _header(title: str) -> None:
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}")


def _row(label: str, value: str) -> None:
    print(f"  {label:<30} {value}")


def _stats_block(latencies_ms: list[float], label: str) -> dict[str, float]:
    arr = np.array(latencies_ms)
    stats = {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "throughput_rps": 1000 / float(arr.mean()),
    }
    _header(label)
    _row("Mean latency",   f"{stats['mean']:.2f} ms")
    _row("Median (p50)",   f"{stats['median']:.2f} ms")
    _row("p95 latency",    f"{stats['p95']:.2f} ms")
    _row("p99 latency",    f"{stats['p99']:.2f} ms")
    _row("Std dev",        f"{stats['std']:.2f} ms")
    _row("Min / Max",      f"{stats['min']:.2f} / {stats['max']:.2f} ms")
    _row("Throughput",     f"{stats['throughput_rps']:.1f} req/s")
    return stats


# ── Local ONNX engine benchmark ───────────────────────────────────────────────


def benchmark_local(model_path: str, runs: int) -> None:
    """Benchmark the ONNX engine directly (no HTTP overhead)."""
    from app.inference import OnnxInferenceEngine

    print(f"\nLoading engine from {model_path} ...")
    engine = OnnxInferenceEngine(
        model_path=model_path,
        intra_op_num_threads=1,  # single-threaded for reproducibility
        warmup_runs=20,
    )

    texts_cycle = (BENCHMARK_TEXTS * (runs // len(BENCHMARK_TEXTS) + 1))[:runs]

    # ── Single-item latency ───────────────────────────────────────────────────
    latencies: list[float] = []
    for text in texts_cycle:
        t0 = time.perf_counter()
        engine.predict(text)
        latencies.append((time.perf_counter() - t0) * 1000)
    _stats_block(latencies, f"Single-item latency  ({runs} runs, 1 thread)")

    # ── Batch throughput at increasing batch sizes ────────────────────────────
    _header("Batch throughput")
    for bs in [1, 2, 4, 8, 16, 32]:
        batch = (BENCHMARK_TEXTS * (bs // len(BENCHMARK_TEXTS) + 1))[:bs]
        lats: list[float] = []
        n_batches = max(runs // bs, 20)
        for _ in range(n_batches):
            t0 = time.perf_counter()
            engine.predict_batch(batch)
            lats.append((time.perf_counter() - t0) * 1000)
        mean_ms = statistics.mean(lats)
        throughput = (bs * 1000) / mean_ms
        _row(f"Batch size {bs:>3}", f"{mean_ms:.2f} ms/batch  |  {throughput:.1f} items/s")

    # ── Concurrent throughput ─────────────────────────────────────────────────
    _header("Concurrent throughput (8 threads × 50 requests each)")
    n_workers = 8
    n_each = 50

    def _worker(_: int) -> list[float]:
        lats_w: list[float] = []
        for text in (BENCHMARK_TEXTS * (n_each // len(BENCHMARK_TEXTS) + 1))[:n_each]:
            t0 = time.perf_counter()
            engine.predict(text)
            lats_w.append((time.perf_counter() - t0) * 1000)
        return lats_w

    wall_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        all_lats: list[float] = []
        for worker_lats in pool.map(_worker, range(n_workers)):
            all_lats.extend(worker_lats)
    wall_elapsed = time.perf_counter() - wall_start
    total_requests = n_workers * n_each
    _row("Wall-clock time",  f"{wall_elapsed:.2f}s")
    _row("Total requests",   str(total_requests))
    _row("Throughput",       f"{total_requests / wall_elapsed:.1f} req/s")
    _row("Mean latency",     f"{statistics.mean(all_lats):.2f} ms")
    _row("p99 latency",      f"{float(np.percentile(all_lats, 99)):.2f} ms")


# ── HTTP server benchmark ─────────────────────────────────────────────────────


def benchmark_server(server_url: str, runs: int) -> None:
    """Benchmark a running FastAPI server via HTTP."""
    try:
        import httpx
    except ImportError:
        print("Install httpx: pip install httpx")
        return

    url = f"{server_url.rstrip('/')}/predict"
    texts_cycle = (BENCHMARK_TEXTS * (runs // len(BENCHMARK_TEXTS) + 1))[:runs]

    # ── Sequential ───────────────────────────────────────────────────────────
    latencies: list[float] = []
    with httpx.Client(timeout=30) as client:
        for text in texts_cycle:
            t0 = time.perf_counter()
            resp = client.post(url, json={"text": text})
            latencies.append((time.perf_counter() - t0) * 1000)
            resp.raise_for_status()
    _stats_block(latencies, f"HTTP /predict — sequential ({runs} requests)")

    # ── Concurrent ───────────────────────────────────────────────────────────
    n_workers = 8
    n_each = max(runs // n_workers, 10)

    def _http_worker(_: int) -> list[float]:
        lats_w: list[float] = []
        with httpx.Client(timeout=30) as c:
            for text in (BENCHMARK_TEXTS * (n_each // len(BENCHMARK_TEXTS) + 1))[:n_each]:
                t0 = time.perf_counter()
                c.post(url, json={"text": text}).raise_for_status()
                lats_w.append((time.perf_counter() - t0) * 1000)
        return lats_w

    wall_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        all_lats = [lat for lats in pool.map(_http_worker, range(n_workers)) for lat in lats]
    wall_elapsed = time.perf_counter() - wall_start
    total = n_workers * n_each

    _header(f"HTTP /predict — {n_workers} concurrent clients")
    _row("Wall-clock time",  f"{wall_elapsed:.2f}s")
    _row("Total requests",   str(total))
    _row("Throughput",       f"{total / wall_elapsed:.1f} req/s")
    _row("Mean latency",     f"{statistics.mean(all_lats):.2f} ms")
    _row("p99 latency",      f"{float(np.percentile(all_lats, 99)):.2f} ms")


# ── Entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG / inference benchmark")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to ONNX model for local benchmarking",
    )
    parser.add_argument(
        "--server-url",
        default=None,
        help="Base URL of a running FastAPI server (e.g. http://localhost:8000)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=200,
        help="Number of inference runs (default: 200)",
    )
    args = parser.parse_args()

    if args.model_path:
        benchmark_local(args.model_path, args.runs)
    if args.server_url:
        benchmark_server(args.server_url, args.runs)
    if not args.model_path and not args.server_url:
        parser.error("Provide --model-path and/or --server-url")

    print("\n✓ Benchmark complete.\n")


if __name__ == "__main__":
    main()
