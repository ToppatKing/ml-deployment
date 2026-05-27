#!/usr/bin/env python
"""Apply INT8 dynamic quantization to an exported ONNX model.

Dynamic quantization:
- Quantizes weight tensors to INT8 at export time (no calibration data needed).
- Quantizes activation tensors at runtime using per-tensor scale factors.
- Typically yields ~50% model size reduction and ~2× CPU throughput improvement.

Usage::

    python model/quantize.py \\
        --input  models/model.onnx \\
        --output models/model_quantized.onnx \\
        --benchmark

Requirements: pip install ".[export]" (onnxruntime-tools or onnxruntime >= 1.16)
"""

from __future__ import annotations

import argparse
import logging
import statistics
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

_BENCHMARK_TEXTS = [
    "This movie was absolutely fantastic and I loved every minute of it.",
    "Terrible film, a complete waste of two hours.",
    "It was okay, nothing special but not bad either.",
    "One of the best performances I have seen in years.",
    "I walked out halfway through, it was that dreadful.",
]

_BENCHMARK_RUNS = 200
_MAX_SEQ_LEN = 128
_TOKENIZER_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


def quantize(input_path: Path, output_path: Path) -> None:
    """Apply ONNX Runtime dynamic INT8 quantization.

    Uses ``onnxruntime.quantization.quantize_dynamic`` which:
    - Targets MatMul and Embed operations (the dominant cost in BERT).
    - Uses per-channel weight quantization for better accuracy.
    - Produces a standard ONNX file consumable by any ORT runtime.
    """
    from onnxruntime.quantization import (  # type: ignore[import-untyped]
        QuantType,
        quantize_dynamic,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Quantizing %s → %s", input_path.name, output_path.name)
    t0 = time.perf_counter()

    quantize_dynamic(
        model_input=str(input_path),
        model_output=str(output_path),
        weight_type=QuantType.QInt8,
        optimize_model=True,
        # Quantize these op types (the expensive ones in Transformers)
        op_types_to_quantize=["MatMul", "Gather"],
        per_channel=True,
        reduce_range=True,    # Improves accuracy on some AVX2 CPUs
    )

    elapsed = time.perf_counter() - t0

    orig_mb = input_path.stat().st_size / (1024 ** 2)
    quant_mb = output_path.stat().st_size / (1024 ** 2)
    reduction_pct = (1 - quant_mb / orig_mb) * 100

    logger.info("Quantization complete in %.1fs", elapsed)
    logger.info("  Original:    %.1f MB", orig_mb)
    logger.info("  Quantized:   %.1f MB (%.0f%% reduction)", quant_mb, reduction_pct)


def _make_dummy_inputs(tokenizer: object, text: str) -> dict[str, np.ndarray]:
    """Tokenize a single text for benchmarking."""
    enc = tokenizer(  # type: ignore[operator]
        text,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=_MAX_SEQ_LEN,
    )
    return {k: v.astype(np.int64) for k, v in enc.items()}


def _benchmark_model(
    onnx_path: Path,
    label: str,
    n_runs: int = _BENCHMARK_RUNS,
) -> dict[str, float]:
    """Benchmark a single ONNX model.

    Args:
        onnx_path: Path to the ``.onnx`` file.
        label: Human-readable label for log output.
        n_runs: Number of inference calls.

    Returns:
        Dict with latency statistics (all in ms).
    """
    import onnxruntime as ort
    from transformers import AutoTokenizer  # type: ignore[import-untyped]

    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_NAME)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1   # single-threaded for fair comparison
    session = ort.InferenceSession(str(onnx_path), sess_options=opts)
    input_names = [i.name for i in session.get_inputs()]

    # Build all inputs upfront to avoid measuring tokenization
    inputs_list = [
        {k: v for k, v in _make_dummy_inputs(tokenizer, t).items() if k in input_names}
        for t in (_BENCHMARK_TEXTS * (n_runs // len(_BENCHMARK_TEXTS) + 1))[:n_runs]
    ]

    # Warmup
    for inp in inputs_list[:10]:
        session.run(None, inp)

    latencies_ms: list[float] = []
    for inp in inputs_list:
        t0 = time.perf_counter()
        session.run(None, inp)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

    stats = {
        "mean_ms": statistics.mean(latencies_ms),
        "median_ms": statistics.median(latencies_ms),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "min_ms": min(latencies_ms),
        "max_ms": max(latencies_ms),
        "throughput_rps": 1000 / statistics.mean(latencies_ms),
    }

    logger.info("─── Benchmark: %s (%d runs) ───────────────────", label, n_runs)
    logger.info("  Mean:       %.2f ms", stats["mean_ms"])
    logger.info("  Median:     %.2f ms", stats["median_ms"])
    logger.info("  p95:        %.2f ms", stats["p95_ms"])
    logger.info("  p99:        %.2f ms", stats["p99_ms"])
    logger.info("  Throughput: %.1f req/s", stats["throughput_rps"])

    return stats


def compare(
    baseline_path: Path,
    quantized_path: Path,
    n_runs: int,
) -> None:
    """Run benchmark on both models and print a comparison table."""
    base_stats = _benchmark_model(baseline_path, "FP32 ONNX", n_runs)
    quant_stats = _benchmark_model(quantized_path, "INT8 ONNX", n_runs)

    speedup = base_stats["mean_ms"] / quant_stats["mean_ms"]
    logger.info("═══════════════════════════════════════════════════")
    logger.info("  Speedup (mean latency):  %.2f×", speedup)
    logger.info("  INT8 throughput:         +%.0f%%",
                (quant_stats["throughput_rps"] / base_stats["throughput_rps"] - 1) * 100)
    logger.info("═══════════════════════════════════════════════════")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize ONNX model to INT8")
    parser.add_argument(
        "--input",
        default="models/model.onnx",
        help="Path to the FP32 ONNX model",
    )
    parser.add_argument(
        "--output",
        default="models/model_quantized.onnx",
        help="Output path for the quantized model",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Compare FP32 vs INT8 latency after quantization",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=_BENCHMARK_RUNS,
        help=f"Number of benchmark inference calls (default: {_BENCHMARK_RUNS})",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        logger.error("Input model not found: %s", input_path)
        logger.error("Run: python model/export_onnx.py --output-dir models/ first.")
        raise SystemExit(1)

    quantize(input_path, output_path)

    if args.benchmark:
        compare(input_path, output_path, n_runs=args.benchmark_runs)

    logger.info(
        "Done! Start the server: MODEL_PATH=%s uvicorn app.main:app", output_path
    )


if __name__ == "__main__":
    main()
