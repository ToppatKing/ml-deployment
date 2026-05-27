"""FastAPI integration tests — no ONNX model needed."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FakeEngine


# ── Per-class client fixture ──────────────────────────────────────────────────


@pytest.fixture
def client():
    """Build a TestClient with the fake engine injected, patches held open."""
    fake = FakeEngine()

    import app.main as main_module

    mock_settings = MagicMock()
    mock_settings.model_path = "models/fake.onnx"
    mock_settings.tokenizer_name = "distilbert-base-uncased"
    mock_settings.model_version = "test-v0"
    mock_settings.max_batch_size = 8
    mock_settings.max_sequence_length = 128
    mock_settings.enable_metrics = True

    with (
        patch.object(main_module, "_engine", fake),
        patch.object(main_module, "get_engine", return_value=fake),
        patch.object(main_module, "get_settings", return_value=mock_settings),
    ):
        with TestClient(main_module.app, raise_server_exceptions=True) as c:
            yield c


# ── Root ──────────────────────────────────────────────────────────────────────


class TestRoot:
    def test_root_200(self, client: TestClient) -> None:
        resp = client.get("/")
        assert resp.status_code == 200

    def test_root_contains_docs_link(self, client: TestClient) -> None:
        resp = client.get("/")
        data = resp.json()
        assert "docs" in data


# ── Health ────────────────────────────────────────────────────────────────────


class TestHealth:
    def test_healthy(self, client: TestClient) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True
        assert body["uptime_s"] >= 0.0

    def test_503_when_engine_missing(self) -> None:
        import app.main as main_module

        mock_settings = MagicMock()
        mock_settings.enable_metrics = False

        with (
            patch.object(main_module, "_engine", None),
            patch.object(main_module, "get_settings", return_value=mock_settings),
        ):
            c = TestClient(main_module.app, raise_server_exceptions=False)
            resp = c.get("/health")
        assert resp.status_code == 503


# ── Single prediction ─────────────────────────────────────────────────────────


class TestPredict:
    def test_positive_prediction(self, client: TestClient) -> None:
        resp = client.post("/predict", json={"text": "This is a great movie!"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["label"] == "POSITIVE"
        assert 0.0 <= body["score"] <= 1.0
        assert body["latency_ms"] >= 0.0
        assert "model_version" in body

    def test_negative_prediction(self, client: TestClient) -> None:
        resp = client.post("/predict", json={"text": "Absolutely dreadful film."})
        assert resp.status_code == 200
        body = resp.json()
        assert body["label"] == "NEGATIVE"

    def test_empty_text_422(self, client: TestClient) -> None:
        resp = client.post("/predict", json={"text": ""})
        assert resp.status_code == 422

    def test_missing_text_field_422(self, client: TestClient) -> None:
        resp = client.post("/predict", json={"input": "hello"})
        assert resp.status_code == 422

    def test_response_schema_fields(self, client: TestClient) -> None:
        resp = client.post("/predict", json={"text": "lovely film"})
        body = resp.json()
        for field in ("label", "score", "latency_ms", "model_version"):
            assert field in body, f"Missing field: {field}"


# ── Batch prediction ──────────────────────────────────────────────────────────


class TestPredictBatch:
    def test_batch_returns_correct_count(self, client: TestClient) -> None:
        texts = ["great", "terrible", "mediocre"]
        resp = client.post("/predict/batch", json={"texts": texts})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["predictions"]) == len(texts)

    def test_batch_prediction_schema(self, client: TestClient) -> None:
        resp = client.post("/predict/batch", json={"texts": ["good film"]})
        body = resp.json()
        assert "predictions" in body
        assert "latency_ms" in body
        assert "model_version" in body
        pred = body["predictions"][0]
        assert "label" in pred
        assert "score" in pred

    def test_batch_exceeds_max_size_422(self, client: TestClient) -> None:
        # max_batch_size patched to 8
        texts = ["text"] * 9
        resp = client.post("/predict/batch", json={"texts": texts})
        assert resp.status_code == 422

    def test_empty_texts_list_422(self, client: TestClient) -> None:
        resp = client.post("/predict/batch", json={"texts": []})
        assert resp.status_code == 422

    def test_single_item_batch(self, client: TestClient) -> None:
        resp = client.post("/predict/batch", json={"texts": ["one item"]})
        assert resp.status_code == 200
        assert len(resp.json()["predictions"]) == 1


# ── Metrics ───────────────────────────────────────────────────────────────────


class TestMetrics:
    def test_metrics_endpoint_200(self, client: TestClient) -> None:
        resp = client.get("/metrics")
        assert resp.status_code == 200
        # Prometheus format
        assert b"ml_serving" in resp.content or b"#" in resp.content

    def test_metrics_disabled_404(self) -> None:
        fake = FakeEngine()
        import app.main as main_module

        mock_settings = MagicMock()
        mock_settings.enable_metrics = False
        mock_settings.max_batch_size = 8

        with (
            patch.object(main_module, "_engine", fake),
            patch.object(main_module, "get_engine", return_value=fake),
            patch.object(main_module, "get_settings", return_value=mock_settings),
        ):
            c = TestClient(main_module.app, raise_server_exceptions=False)
            resp = c.get("/metrics")
        assert resp.status_code == 404
