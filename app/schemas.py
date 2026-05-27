"""Pydantic v2 request and response schemas for the inference API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


# ── Single-item prediction ────────────────────────────────────────────────────


class PredictRequest(BaseModel):
    """Request body for ``POST /predict``."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="Input text to classify.",
        examples=["This film was absolutely brilliant!"],
    )


class PredictionResult(BaseModel):
    """A single classification result."""

    label: str = Field(..., description="Predicted class label (e.g. POSITIVE).")
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score.")


class PredictResponse(BaseModel):
    """Response body for ``POST /predict``."""

    label: str = Field(..., description="Predicted class label.")
    score: float = Field(..., ge=0.0, le=1.0, description="Confidence score.")
    latency_ms: float = Field(..., ge=0.0, description="End-to-end latency in milliseconds.")
    model_version: str = Field(..., description="Model version tag.")


# ── Batch prediction ──────────────────────────────────────────────────────────


class BatchPredictRequest(BaseModel):
    """Request body for ``POST /predict/batch``."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        description="List of input texts (max configured batch size).",
        examples=[["Great film!", "Terrible waste of time."]],
    )

    @field_validator("texts")
    @classmethod
    def texts_not_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("texts must contain at least one item")
        for i, t in enumerate(v):
            if not t.strip():
                raise ValueError(f"texts[{i}] must be a non-empty string")
        return v


class BatchPredictResponse(BaseModel):
    """Response body for ``POST /predict/batch``."""

    predictions: list[PredictionResult] = Field(
        ..., description="Per-item prediction results."
    )
    latency_ms: float = Field(..., ge=0.0, description="Total batch latency in milliseconds.")
    model_version: str = Field(..., description="Model version tag.")


# ── Health & info ─────────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """Response body for ``GET /health``."""

    status: str = Field(..., description="'healthy' or 'degraded'.")
    model_loaded: bool = Field(..., description="Whether the ONNX model is loaded.")
    uptime_s: float = Field(..., ge=0.0, description="Server uptime in seconds.")


class ModelInfoResponse(BaseModel):
    """Response body for ``GET /model/info``."""

    model_version: str
    model_path: str
    tokenizer: str
    max_sequence_length: int
    max_batch_size: int
    labels: list[str]
    onnx_providers: list[str]
    # Benchmark statistics collected since startup
    total_requests: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
