# Backend image. EXTRAS picks optional components, e.g.:
#   docker build --build-arg EXTRAS="ml,pdfplumber,ocr,qdrant" -t ragforge-api backend/
FROM python:3.11-slim

ARG EXTRAS="ml,pdfplumber,ocr,vectordbs,postgres"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RAGFORGE_DATA_DIR=/data \
    RAGFORGE_LOG_DIR=/data/logs \
    HF_HOME=/data/hf-cache

# Tesseract for the OCR fallback; libgl/libglib for OpenCV (EasyOCR)
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY app ./app
# CPU-only torch keeps the image ~2 GB smaller than the default CUDA build
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install ".[${EXTRAS}]"

RUN useradd --create-home ragforge && mkdir -p /data && chown ragforge /data
USER ragforge
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
