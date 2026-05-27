"""FastAPI inference server.

Exposes:
    POST /predict             — single-item classification
    POST /predict/batch       — batched classification (up to max_batch_size)
    GET  /health              — liveness probe (used by Docker / k8s)
    GET  /metrics             — Prometheus text-format metrics
    GET  /model/info          — model metadata + runtime latency stats
    GET  /                    — welcome JSON (useful sanity-check)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.inference import OnnxInferenceEngine
from app.metrics import prometheus_response, set_model_info, track_inference
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    PredictionResult,
)

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Global state ──────────────────────────────────────────────────────────────

_engine: OnnxInferenceEngine | None = None
_start_time: float = 0.0


# ── Lifespan (replaces deprecated @app.on_event) ─────────────────────────────


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    """Load the ONNX engine on startup and tear it down on shutdown."""
    global _engine, _start_time
    settings = get_settings()
    _start_time = time.perf_counter()

    logger.info("Loading ONNX inference engine from %s", settings.model_path)
    try:
        _engine = OnnxInferenceEngine(
            model_path=settings.model_path,
            tokenizer_name=settings.tokenizer_name,
            max_sequence_length=settings.max_sequence_length,
            intra_op_num_threads=settings.intra_op_num_threads,
            inter_op_num_threads=settings.inter_op_num_threads,
            warmup_runs=settings.warmup_runs,
        )
        set_model_info(
            model_version=settings.model_version,
            tokenizer=settings.tokenizer_name,
        )
        logger.info("Engine ready. Providers: %s", _engine.providers)
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        _engine = None

    yield

    logger.info("Shutting down inference server.")
    _engine = None


# ── Application factory ───────────────────────────────────────────────────────


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    s = settings or get_settings()

    application = FastAPI(
        title="ML Inference API",
        description=(
            "High-performance sentiment classification using DistilBERT "
            "quantized to INT8 via ONNX Runtime."
        ),
        version=s.model_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    return application


app = create_app()


# ── Dependency ────────────────────────────────────────────────────────────────


def get_engine() -> OnnxInferenceEngine:
    if _engine is None or not _engine.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Check server logs.",
        )
    return _engine


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get("/", tags=["Meta"])
async def root() -> dict[str, str]:
    return {
        "service": "ML Inference API",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get("/health", response_model=HealthResponse, tags=["Meta"])
async def health() -> HealthResponse:
    """Liveness probe — returns 200 when the model is loaded, 503 otherwise."""
    loaded = _engine is not None and _engine.is_loaded
    if not loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )
    return HealthResponse(
        status="healthy",
        model_loaded=loaded,
        uptime_s=round(time.perf_counter() - _start_time, 1),
    )


@app.get("/metrics", tags=["Observability"])
async def metrics(request: Request) -> Response:
    """Prometheus text-format metrics endpoint."""
    settings = get_settings()
    if not settings.enable_metrics:
        raise HTTPException(status_code=404, detail="Metrics endpoint disabled")
    data, content_type = prometheus_response()
    return Response(content=data, media_type=content_type)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Meta"])
async def model_info(
    engine: OnnxInferenceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> ModelInfoResponse:
    """Return model metadata and runtime latency statistics."""
    stats = engine.latency_stats()
    return ModelInfoResponse(
        model_version=settings.model_version,
        model_path=settings.model_path,
        tokenizer=settings.tokenizer_name,
        max_sequence_length=settings.max_sequence_length,
        max_batch_size=settings.max_batch_size,
        labels=list(engine.labels.values()),
        onnx_providers=engine.providers,
        total_requests=stats["total_requests"],
        avg_latency_ms=stats["avg_latency_ms"],
        p50_latency_ms=stats["p50_latency_ms"],
        p95_latency_ms=stats["p95_latency_ms"],
        p99_latency_ms=stats["p99_latency_ms"],
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(
    body: PredictRequest,
    engine: OnnxInferenceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> PredictResponse:
    """Classify a single text input."""
    with track_inference("/predict"):
        t0 = time.perf_counter()
        result = engine.predict(body.text)
        latency_ms = (time.perf_counter() - t0) * 1000

    return PredictResponse(
        label=result["label"],
        score=result["score"],
        latency_ms=round(latency_ms, 2),
        model_version=settings.model_version,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
async def predict_batch(
    body: BatchPredictRequest,
    engine: OnnxInferenceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings),
) -> BatchPredictResponse:
    """Classify a batch of text inputs (max ``max_batch_size`` items)."""
    if len(body.texts) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Batch size {len(body.texts)} exceeds maximum "
                f"of {settings.max_batch_size}."
            ),
        )

    with track_inference("/predict/batch"):
        t0 = time.perf_counter()
        raw = engine.predict_batch(body.texts)
        latency_ms = (time.perf_counter() - t0) * 1000

    predictions = [PredictionResult(label=r["label"], score=r["score"]) for r in raw]
    return BatchPredictResponse(
        predictions=predictions,
        latency_ms=round(latency_ms, 2),
        model_version=settings.model_version,
    )
