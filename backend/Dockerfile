# Production-oriented FastAPI + LangGraph backend image (Linux, non-root).
# Model weights (fastembed ONNX ~130 MB) are NOT baked into the image; they are
# cached on first use inside DATA_DIR (/app/data/models) on the persistent volume.
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# libgomp1 is required by onnxruntime (used by fastembed) on Debian slim.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY app ./app

RUN groupadd --system appuser \
    && useradd --system --gid appuser --home /app appuser \
    && mkdir -p /app/data/uploads /app/data/models \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
