# ──────────────────────────────────────────────────────────────────────────────
# Stage 1 — base: shared Python environment
# ──────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

# Security: run as non-root
RUN groupadd --gid 1001 appgroup && \
    useradd  --uid 1001 --gid 1001 --no-create-home appuser

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ──────────────────────────────────────────────────────────────────────────────
# Stage 2 — builder: install all dependencies into a virtual environment
# ──────────────────────────────────────────────────────────────────────────────
FROM base AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create venv in a predictable location so the runtime stage can copy it
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml .
# Install runtime deps only (not the [export] or [dev] extras)
RUN pip install --upgrade pip && \
    pip install -e "." && \
    pip install gunicorn

# ──────────────────────────────────────────────────────────────────────────────
# Stage 3 — model-exporter (optional utility stage — not used in production)
#
# Build this stage to generate models/model_quantized.onnx:
#   docker build --target model-exporter -t exporter .
#   docker run --rm -v $(pwd)/models:/app/models exporter
# ──────────────────────────────────────────────────────────────────────────────
FROM builder AS model-exporter

RUN pip install ".[export]"

COPY model/ model/

CMD ["sh", "-c", \
     "python model/export_onnx.py --output-dir models/ && \
      python model/quantize.py --input models/model.onnx --output models/model_quantized.onnx"]

# ──────────────────────────────────────────────────────────────────────────────
# Stage 4 — runtime: lean production image
# ──────────────────────────────────────────────────────────────────────────────
FROM base AS runtime

# Only the runtime deps (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy the pre-built venv from the builder stage
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application source
COPY app/ app/
COPY scripts/ scripts/

# The quantized model is expected to be volume-mounted or COPY'd here.
# For CI/CD, bake it in; for development, mount it.
# COPY models/model_quantized.onnx models/model_quantized.onnx

# Healthcheck — /health returns 200 when model is ready
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Non-root user
RUN chown -R appuser:appgroup /app
USER appuser

EXPOSE 8000

# Use gunicorn with uvicorn workers in production for graceful restarts
# Use uvicorn directly in development/single-container deployments
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "info", \
     "--access-log"]
