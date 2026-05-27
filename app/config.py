"""Application configuration.

All settings are read from environment variables (with sensible defaults).
Set them in a `.env` file or pass them to Docker via `--env-file`.

Example .env::

    MODEL_PATH=models/model_quantized.onnx
    LOG_LEVEL=INFO
    MAX_BATCH_SIZE=16
    INTRA_OP_NUM_THREADS=4
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings — all fields can be overridden via environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model_path: str = Field(
        default="models/model_quantized.onnx",
        description="Path to the ONNX model file.",
    )
    tokenizer_name: str = Field(
        default="distilbert-base-uncased-finetuned-sst-2-english",
        description="HuggingFace tokenizer identifier or local path.",
    )
    model_version: str = Field(
        default="distilbert-sst2-int8-v1",
        description="Semantic version tag embedded in API responses.",
    )

    # ── Inference ─────────────────────────────────────────────────────────────
    max_batch_size: int = Field(
        default=32,
        ge=1,
        le=128,
        description="Maximum number of texts in a single /predict/batch request.",
    )
    max_sequence_length: int = Field(
        default=128,
        ge=16,
        le=512,
        description="Tokeniser truncation length.",
    )
    intra_op_num_threads: int = Field(
        default=4,
        ge=1,
        description="ONNX Runtime intra-op thread count.",
    )
    inter_op_num_threads: int = Field(
        default=1,
        ge=1,
        description="ONNX Runtime inter-op thread count.",
    )
    warmup_runs: int = Field(
        default=10,
        ge=0,
        description="Number of warmup inferences on startup.",
    )

    # ── Server ────────────────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0", description="Bind address.")
    port: int = Field(default=8000, ge=1024, le=65535, description="Bind port.")
    log_level: str = Field(default="INFO", description="Python logging level.")
    workers: int = Field(
        default=1,
        ge=1,
        description="Number of uvicorn worker processes.",
    )

    # ── Observability ─────────────────────────────────────────────────────────
    enable_metrics: bool = Field(default=True, description="Expose /metrics endpoint.")
    metrics_prefix: str = Field(default="ml_serving", description="Prometheus metric prefix.")

    @field_validator("model_path")
    @classmethod
    def model_must_exist_or_be_placeholder(cls, v: str) -> str:
        # Allow placeholder paths in CI/test environments
        path = Path(v)
        if not path.exists() and not str(v).startswith("models/"):
            raise ValueError(f"model_path does not exist: {v}")
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"log_level must be one of {valid}; got {v!r}")
        return upper


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton :class:`Settings` instance."""
    return Settings()
