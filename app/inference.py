"""ONNX Runtime inference engine.

Provides a thread-safe :class:`OnnxInferenceEngine` that:

* Loads a quantized ONNX model from disk.
* Tokenises inputs with a HuggingFace fast tokeniser.
* Runs inference via ONNX Runtime.
* Tracks per-request latency for percentile reporting.
* Exposes Prometheus histograms for tokenisation and session latency.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer  # type: ignore[import-untyped]

from app.metrics import BATCH_SIZE_HISTOGRAM, ONNX_LATENCY, TOKENIZATION_LATENCY

logger = logging.getLogger(__name__)

# SST-2 label mapping (index → human label)
_SST2_LABELS = {0: "NEGATIVE", 1: "POSITIVE"}


class LatencyTracker:
    """Thread-safe rolling window of latency samples (milliseconds).

    Args:
        maxlen: Maximum number of samples retained (default 10 000).
    """

    def __init__(self, maxlen: int = 10_000) -> None:
        self._lock = threading.Lock()
        self._samples: deque[float] = deque(maxlen=maxlen)

    def record(self, latency_ms: float) -> None:
        with self._lock:
            self._samples.append(latency_ms)

    def percentile(self, p: float) -> float:
        """Return the p-th percentile latency (0–100)."""
        with self._lock:
            if not self._samples:
                return 0.0
            arr = np.array(self._samples, dtype=np.float64)
        return float(np.percentile(arr, p))

    @property
    def mean(self) -> float:
        with self._lock:
            if not self._samples:
                return 0.0
            return float(np.mean(self._samples))

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._samples)


class OnnxInferenceEngine:
    """Thread-safe ONNX inference engine for DistilBERT sentiment classification.

    Args:
        model_path: Path to the ``.onnx`` model file.
        tokenizer_name: HuggingFace tokeniser identifier or local directory.
        max_sequence_length: Tokeniser truncation / padding length.
        intra_op_num_threads: ONNX Runtime intra-op threads.
        inter_op_num_threads: ONNX Runtime inter-op threads.
        warmup_runs: Number of dummy inferences to run on startup.
    """

    def __init__(
        self,
        model_path: str,
        tokenizer_name: str = "distilbert-base-uncased-finetuned-sst-2-english",
        max_sequence_length: int = 128,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        warmup_runs: int = 10,
    ) -> None:
        self.model_path = str(model_path)
        self.tokenizer_name = tokenizer_name
        self.max_sequence_length = max_sequence_length
        self.labels = _SST2_LABELS

        self._latency_tracker = LatencyTracker()
        self._loaded = False

        self._session = self._create_session(
            model_path=self.model_path,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )
        self._tokenizer = self._load_tokenizer(tokenizer_name)
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._loaded = True

        logger.info(
            "ONNX engine loaded | model=%s | inputs=%s | providers=%s",
            Path(self.model_path).name,
            self._input_names,
            self._session.get_providers(),
        )

        if warmup_runs > 0:
            self._warmup(warmup_runs)

    # ── Setup helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _create_session(
        model_path: str,
        intra_op_num_threads: int,
        inter_op_num_threads: int,
    ) -> ort.InferenceSession:
        """Create a configured ONNX Runtime inference session."""
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_num_threads
        opts.inter_op_num_threads = inter_op_num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Disable telemetry
        opts.enable_profiling = False

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        try:
            session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        except Exception:
            # Fall back to CPU-only if CUDA not available
            session = ort.InferenceSession(
                model_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        return session

    @staticmethod
    def _load_tokenizer(name: str) -> Any:
        logger.info("Loading tokenizer: %s", name)
        return AutoTokenizer.from_pretrained(name)

    def _warmup(self, n: int) -> None:
        """Run n dummy inferences to initialise ONNX Runtime thread pools."""
        logger.info("Running %d warmup inferences...", n)
        dummy = ["warmup text"] * 1
        for _ in range(n):
            self._run_batch(dummy)
        logger.info("Warmup complete.")

    # ── Inference ─────────────────────────────────────────────────────────────

    def _tokenize(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Tokenise a batch of texts and return numpy arrays."""
        t0 = time.perf_counter()
        encoding = self._tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_sequence_length,
            return_tensors="np",
        )
        TOKENIZATION_LATENCY.observe(time.perf_counter() - t0)
        # Convert to int64 as expected by the ONNX model
        return {k: v.astype(np.int64) for k, v in encoding.items()}

    def _run_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run a single batched inference pass.

        Args:
            texts: Non-empty list of input strings.

        Returns:
            List of ``{"label": str, "score": float}`` dicts.
        """
        inputs = self._tokenize(texts)
        # Only pass inputs the model expects
        feed = {k: inputs[k] for k in self._input_names if k in inputs}

        t0 = time.perf_counter()
        [logits] = self._session.run(None, feed)
        ONNX_LATENCY.observe(time.perf_counter() - t0)

        # Softmax
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)

        results: list[dict[str, Any]] = []
        for prob_row in probs:
            class_idx = int(prob_row.argmax())
            results.append(
                {
                    "label": self.labels.get(class_idx, str(class_idx)),
                    "score": float(prob_row[class_idx]),
                }
            )
        return results

    def predict(self, text: str) -> dict[str, Any]:
        """Predict a single text.

        Args:
            text: Input string.

        Returns:
            Dict with ``label`` (str) and ``score`` (float).
        """
        t0 = time.perf_counter()
        result = self._run_batch([text])[0]
        latency_ms = (time.perf_counter() - t0) * 1000
        self._latency_tracker.record(latency_ms)
        BATCH_SIZE_HISTOGRAM.observe(1)
        return result

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict a batch of texts.

        Args:
            texts: Non-empty list of input strings.

        Returns:
            List of ``{"label": str, "score": float}`` dicts.
        """
        t0 = time.perf_counter()
        results = self._run_batch(texts)
        latency_ms = (time.perf_counter() - t0) * 1000
        self._latency_tracker.record(latency_ms)
        BATCH_SIZE_HISTOGRAM.observe(len(texts))
        return results

    # ── Stats ─────────────────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def providers(self) -> list[str]:
        return self._session.get_providers()

    def latency_stats(self) -> dict[str, float]:
        """Return a dict of latency statistics (all in ms)."""
        return {
            "total_requests": self._latency_tracker.count,
            "avg_latency_ms": round(self._latency_tracker.mean, 3),
            "p50_latency_ms": round(self._latency_tracker.percentile(50), 3),
            "p95_latency_ms": round(self._latency_tracker.percentile(95), 3),
            "p99_latency_ms": round(self._latency_tracker.percentile(99), 3),
        }
