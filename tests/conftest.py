"""Shared pytest fixtures — no ONNX model or API keys required."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


# ── Fake inference engine ─────────────────────────────────────────────────────


class FakeEngine:
    """A deterministic stand-in for :class:`OnnxInferenceEngine`."""

    is_loaded = True
    labels = {0: "NEGATIVE", 1: "POSITIVE"}
    providers = ["CPUExecutionProvider"]
    model_path = "models/fake.onnx"

    def predict(self, text: str) -> dict[str, Any]:
        # Simple heuristic: positive if text contains "good" / "great" / "love"
        positive = any(w in text.lower() for w in ("good", "great", "love", "fantastic"))
        label = "POSITIVE" if positive else "NEGATIVE"
        return {"label": label, "score": 0.95 if positive else 0.92}

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        return [self.predict(t) for t in texts]

    def latency_stats(self) -> dict[str, float]:
        return {
            "total_requests": 42,
            "avg_latency_ms": 11.2,
            "p50_latency_ms": 10.8,
            "p95_latency_ms": 15.1,
            "p99_latency_ms": 18.4,
        }


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def test_client(fake_engine: FakeEngine):
    """Return a TestClient with patches active for the full fixture lifetime.

    Patches are held open via context managers around the yield so that every
    request made during a test hits the fake engine rather than attempting to
    load a real ONNX model.
    """
    import app.main as main_module

    mock_settings = MagicMock()
    mock_settings.model_path = "models/fake.onnx"
    mock_settings.tokenizer_name = "distilbert-base-uncased-finetuned-sst-2-english"
    mock_settings.model_version = "distilbert-sst2-int8-test"
    mock_settings.max_batch_size = 8
    mock_settings.max_sequence_length = 128
    mock_settings.enable_metrics = True

    with (
        patch.object(main_module, "_engine", fake_engine),
        patch.object(main_module, "get_engine", return_value=fake_engine),
        patch.object(main_module, "get_settings", return_value=mock_settings),
    ):
        with TestClient(main_module.app, raise_server_exceptions=True) as client:
            yield client
