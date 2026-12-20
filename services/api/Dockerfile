# Multi-stage production Dockerfile for TT-Coach SOTA & Grounded Coaching XAI API
# Runs non-root on port 8000 (Azure Container Apps scale-to-zero & Kubernetes k3d/Helm ready)

FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY services/api/requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/ml/src:/app

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home --shell /bin/bash appuser
WORKDIR /app

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

# Copy clean-room MIT/Apache-2.0 service, SQL schema, XAI + Pass 1 modules, and pre-exported Step 3h SOTA manifest
COPY services/ ./services/
COPY infra/sql/001_schema.sql ./infra/sql/001_schema.sql
COPY ml/src/tt_epv/ ./ml/src/tt_epv/
COPY apps/web/public/models/sota_clips_manifest.json ./apps/web/public/models/sota_clips_manifest.json
COPY apps/web/public/models/stage4_xai_judge_benchmark.json ./apps/web/public/models/stage4_xai_judge_benchmark.json

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
