# RAGForge API for a Hugging Face Docker Space (free CPU tier).
# The deploy workflow copies this file, README.md and backend/ into the Space repo.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as uid 1000
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    RAGFORGE_DEPLOY_PROFILE=demo \
    RAGFORGE_DATA_DIR=/home/user/data \
    RAGFORGE_LOG_DIR=/home/user/data/logs \
    RAGFORGE_LOG_CONSOLE_COLOR=false \
    RAGFORGE_MAX_UPLOAD_MB=10 \
    RAGFORGE_CORS_ORIGINS='["https://ragforge-two.vercel.app","http://localhost:5173"]' \
    RAGFORGE_CORS_ORIGIN_REGEX='https://ragforge-[a-z0-9-]+\.vercel\.app'

WORKDIR /home/user/app
COPY --chown=user backend/pyproject.toml ./
COPY --chown=user backend/app ./app
RUN pip install --user --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --user ".[demo]"

# Bake the small demo models into the image so the first request is fast
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
