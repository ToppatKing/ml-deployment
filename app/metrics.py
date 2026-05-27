"""Prometheus metrics instrumentation.

Exposes counters, histograms, and gauges that can be scraped by any
Prometheus-compatible collector (e.g. Prometheus server, Grafana Agent).

All metric names are prefixed with the configured ``metrics_prefix``
(default: ``ml_serving``).
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# ── Metric definitions ────────────────────────────────────────────────────────

_PREFIX = "ml_serving"

REQUEST_COUNTER = Counter(
    f"{_PREFIX}_requests_total",
    "Total number of inference requests",
    labelnames=["endpoint", "status"],
)

BATCH_SIZE_HISTOGRAM = Histogram(
    f"{_PREFIX}_batch_size",
    "Distribution of batch sizes",
    buckets=[1, 2, 4, 8, 16, 32],
)

INFERENCE_LATENCY = Histogram(
    f"{_PREFIX}_inference_latency_seconds",
    "End-to-end inference latency",
    labelnames=["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0],
)

TOKENIZATION_LATENCY = Histogram(
    f"{_PREFIX}_tokenization_latency_seconds",
    "Tokenization latency",
    buckets=[0.001, 0.002, 0.005, 0.01, 0.025, 0.05],
)

ONNX_LATENCY = Histogram(
    f"{_PREFIX}_onnx_session_latency_seconds",
    "Raw ONNX Runtime session.run() latency",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25],
)

ACTIVE_REQUESTS = Gauge(
    f"{_PREFIX}_active_requests",
    "Number of requests currently being processed",
)

MODEL_INFO = Gauge(
    f"{_PREFIX}_model_info",
    "Static metadata about the loaded model (value always 1)",
    labelnames=["model_version", "tokenizer"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────


def set_model_info(model_version: str, tokenizer: str) -> None:
    """Set the static model-info gauge (called once on startup)."""
    MODEL_INFO.labels(model_version=model_version, tokenizer=tokenizer).set(1)


@contextmanager
def track_inference(endpoint: str) -> Generator[None, None, None]:
    """Context manager: increment active gauge, record latency, update counter."""
    ACTIVE_REQUESTS.inc()
    start = time.perf_counter()
    status = "success"
    try:
        yield
    except Exception:
        status = "error"
        raise
    finally:
        elapsed = time.perf_counter() - start
        ACTIVE_REQUESTS.dec()
        INFERENCE_LATENCY.labels(endpoint=endpoint).observe(elapsed)
        REQUEST_COUNTER.labels(endpoint=endpoint, status=status).inc()


def prometheus_response() -> tuple[bytes, str]:
    """Return raw Prometheus metrics bytes and the correct content-type header."""
    return generate_latest(), CONTENT_TYPE_LATEST
