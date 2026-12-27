# API image for a small free cloud host (Render free: 512 MB RAM, no GPU).
# No torch: embeddings, reranking and answers come from hosted APIs (Jina, Cohere,
# Groq); vectors and metadata live in Postgres + pgvector (e.g. Supabase).
# Built by render.yaml with backend/ as the build context.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RAGFORGE_DEPLOY_PROFILE=cloud \
    RAGFORGE_DATA_DIR=/data \
    RAGFORGE_LOG_TO_FILE=false \
    RAGFORGE_LOG_CONSOLE_COLOR=false \
    RAGFORGE_INGEST_WORKERS=1 \
    RAGFORGE_MAX_UPLOAD_FILES=5 \
    RAGFORGE_EMBEDDING_CACHE_SIZE=5000

# Tesseract = OCR for scanned pages and images without a deep-learning stack
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY app ./app
RUN pip install ".[cloud]"

RUN useradd --create-home ragforge && mkdir -p /data && chown ragforge /data
USER ragforge
EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD curl -fsS "http://localhost:${PORT:-10000}/api/v1/health" || exit 1

# Render sets PORT; one worker keeps memory low on 512 MB
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips='*'"]
