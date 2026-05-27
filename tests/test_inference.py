"""Unit tests for the inference engine (no ONNX model required)."""

from __future__ import annotations

from tests.conftest import FakeEngine


class TestLatencyTracker:
    def test_empty_tracker_returns_zero(self) -> None:
        from app.inference import LatencyTracker

        tracker = LatencyTracker()
        assert tracker.mean == 0.0
        assert tracker.count == 0
        assert tracker.percentile(95) == 0.0

    def test_records_and_computes_mean(self) -> None:
        from app.inference import LatencyTracker

        tracker = LatencyTracker()
        tracker.record(10.0)
        tracker.record(20.0)
        tracker.record(30.0)
        assert tracker.mean == 20.0
        assert tracker.count == 3

    def test_percentile_single_sample(self) -> None:
        from app.inference import LatencyTracker

        tracker = LatencyTracker()
        tracker.record(42.0)
        assert tracker.percentile(50) == 42.0
        assert tracker.percentile(99) == 42.0

    def test_rolling_window_evicts_old(self) -> None:
        from app.inference import LatencyTracker

        tracker = LatencyTracker(maxlen=3)
        for v in [1.0, 2.0, 3.0, 100.0]:
            tracker.record(v)
        # 1.0 should have been evicted
        assert tracker.count == 3
        assert tracker.mean > 30.0

    def test_thread_safety(self) -> None:
        import threading
        from app.inference import LatencyTracker

        tracker = LatencyTracker()
        n = 500

        def _add() -> None:
            for _ in range(n):
                tracker.record(1.0)

        threads = [threading.Thread(target=_add) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert tracker.count == 4 * n


class TestFakeEngine:
    """Smoke-test the fake engine used in API tests."""

    def test_predict_positive(self) -> None:
        engine = FakeEngine()
        result = engine.predict("This is a great movie!")
        assert result["label"] == "POSITIVE"
        assert 0.0 <= result["score"] <= 1.0

    def test_predict_negative(self) -> None:
        engine = FakeEngine()
        result = engine.predict("Absolutely terrible experience.")
        assert result["label"] == "NEGATIVE"

    def test_predict_batch_length(self) -> None:
        engine = FakeEngine()
        texts = ["great", "terrible", "okay"]
        results = engine.predict_batch(texts)
        assert len(results) == len(texts)

    def test_latency_stats_keys(self) -> None:
        engine = FakeEngine()
        stats = engine.latency_stats()
        for key in ("total_requests", "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms"):
            assert key in stats
