# RAGForge

[![CI](https://github.com/nithinemmadi012-arch/ragforge/actions/workflows/ci.yml/badge.svg)](https://github.com/nithinemmadi012-arch/ragforge/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![React + TypeScript](https://img.shields.io/badge/react-18%20%2B%20TypeScript-61dafb)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Live demo: [ragforge-two.vercel.app](https://ragforge-two.vercel.app)** · API docs: [ragforge-api-prvd.onrender.com/docs](https://ragforge-api-prvd.onrender.com/docs) (free host: the first request after a quiet spell takes about a minute)

**A modular RAG and Document AI workbench.** Pick a component for every stage of the pipeline
at runtime: parser, chunker, embedder, vector database, retriever, reranker, LLM. Then ask
questions with citations, compare setups side by side, benchmark them on a QA set, or pull
typed fields out of invoices and other documents.

```
 upload ──► Parser ──► Chunker ──► Embedder ──► Vector DB                 (fixed per collection)
                                                    │
 question ───────────────► Retriever ──► Reranker ──► LLM ──► answer + citations   (per query)

 document ──► Parser ──► Classifier ──► template ──► Extractor ──► typed fields + evidence
```

## What you can do

| Page | What it does |
|---|---|
| **Collections** | Build an ingestion pipeline from dropdowns, upload PDFs/images/DOCX, watch indexing live (server-sent events) |
| **Playground** | Ask questions; streamed answers with page citations and per-stage timings |
| **Compare** | Run one question through several retriever/reranker setups and see how the ranking changes |
| **Evaluate** | Import or LLM-generate a QA set, benchmark collections × configs: Recall@k, nDCG, MRR, reranker lift, answer F1, p50/p95 latency |
| **Document AI** | Classify a document and extract typed fields (invoice, receipt, resume or your own schema) with confidence scores and highlighted evidence |
| **Parser Lab** | Run one file through several parsers and compare text quality and speed |

## Components

Every option below is a plug-in that registers itself. The UI lists whatever is installed and
explains why the rest is unavailable (missing package or API key).

| Stage | Options |
|---|---|
| Parser | PyMuPDF (+ OCR fallback), pdfplumber, Docling, LlamaParse, Tesseract, EasyOCR, PaddleOCR, DOCX, plain text, Auto |
| Chunker | Fixed window, Recursive, Sentence, Markdown headers, Semantic (embedding breakpoints) |
| Embedder | BGE small / base / M3, E5, MiniLM, Ollama, Jina v3, Cohere Embed v4, OpenAI, Hashing (offline) |
| Vector DB | In-memory (NumPy), Postgres pgvector (Supabase, Neon), Qdrant, Milvus, Pinecone, Weaviate |
| Retriever | Dense, BM25, Hybrid (reciprocal rank fusion), MMR |
| Reranker | Cross-encoder (MiniLM, BGE), FlashRank, Bi-encoder, MMR, RRF ensemble, Cohere, Jina |
| LLM | Ollama (any local model), Groq, any OpenAI-compatible server |
| Classifier | Keyword lexicon, LLM zero-shot, RoBERTa and DiT fine-tuned on RVL-CDIP |
| Extractor | Label rules, LLM (JSON), Hybrid (rules first, LLM only for what they miss) |

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript<br/>TanStack Query, SSE"] -->|REST / SSE| API["FastAPI routers"]
    API --> SVC["Services (facades)<br/>collections · ingestion · query<br/>evaluation · document AI"]
    SVC --> PB["PipelineBuilder"]
    SVC --> JR["JobRunner<br/>(background jobs)"]
    SVC --> REPO["Repositories<br/>SQLAlchemy: SQLite / Postgres"]
    PB --> REG["Component registry<br/>(self-registering plug-ins)"]
    REG --> P["Parsers"] & C["Chunkers"] & E["Embedders"] & V["Vector DB adapters"]
    REG --> R["Retrievers"] & RR["Rerankers"] & L["LLMs"] & D["Classifiers / Extractors"]
    E -.-> MC["Model cache<br/>(load once per process)"]
    RR -.-> MC
    D -.-> MC
```

The backend is layered: **domain** models (Pydantic) → **components** (one interface per stage)
→ **pipeline** (builder, ingestion, query) → **services** → **API**. A single composition root
([`core/container.py`](backend/app/core/container.py)) wires the concrete classes together, so
tests can swap in their own settings, storage and fake LLM.

### Design patterns

| Pattern | Where |
|---|---|
| Strategy | Every stage is an interface ([`components/base.py`](backend/app/components/base.py)); implementations are interchangeable at runtime |
| Registry + Abstract Factory + Flyweight | [`components/registry.py`](backend/app/components/registry.py): `@registry.register(...)` adds a component without editing anything else; instances are cached per params |
| Builder | [`pipeline/builder.py`](backend/app/pipeline/builder.py) validates choices and assembles ingestion/query pipelines |
| Template Method | `Parser.parse`, OCR parsers, `TextSplitterChunker`, `Classifier.classify`, `Extractor.extract` (shared validation and grounding) |
| Chain of Responsibility | Auto parser (text layer → OCR per page); hybrid extractor (rules → LLM) |
| Observer | [`pipeline/events.py`](backend/app/pipeline/events.py): the event bus feeds live job progress over SSE |
| Decorator | `CachedEmbedder` adds an LRU cache around any embedder |
| Adapter | One adapter per vector database SDK behind the `VectorStore` interface |
| Composite | The RRF-ensemble reranker is built from other rerankers |
| Repository + Facade | Repositories hide SQLAlchemy; services give routers one call per use case |
| Dependency Injection | Composition root + FastAPI dependencies; no service builds its own collaborators |

Contract tests run one behavioural suite against every vector store, so each adapter can
replace any other (Liskov substitution). CI enforces this.

### Algorithms written by hand

| Algorithm | File | Notes |
|---|---|---|
| BM25 with an inverted index | [`algorithms/bm25.py`](backend/app/algorithms/bm25.py) | scores only documents that share a term with the query |
| Heap top-k | [`algorithms/topk.py`](backend/app/algorithms/topk.py) | O(n log k) instead of sorting everything |
| Reciprocal rank fusion, MMR | [`algorithms/fusion.py`](backend/app/algorithms/fusion.py) | hybrid retrieval and diversity reranking |
| Recursive / sentence / semantic splitting | [`algorithms/splitters.py`](backend/app/algorithms/splitters.py) | semantic breakpoints at a percentile of cosine distance |
| LRU cache | [`algorithms/lru.py`](backend/app/algorithms/lru.py) | O(1) get/put for the embedding cache |
| OCR reading order | [`algorithms/layout.py`](backend/app/algorithms/layout.py) | sweep-line clustering of word boxes into lines |
| IR metrics | [`algorithms/metrics.py`](backend/app/algorithms/metrics.py) | Recall/Precision/Hit@k, MRR, nDCG, percentiles, SQuAD-style F1/EM |
| Myers bit-parallel approximate matching | [`algorithms/fuzzy.py`](backend/app/algorithms/fuzzy.py) | finds extracted values in OCR text in O(n·⌈m/w⌉); tested against the O(mn) dynamic programme |
| Typed value parsing | [`algorithms/fieldtypes.py`](backend/app/algorithms/fieldtypes.py) | money (`₹1,00,000`, `1.234,56 €`, `$ 6 204,19`), dates in many formats, phones, emails |
| Reservoir sampling, JSON recovery | [`evaluation/generation.py`](backend/app/evaluation/generation.py), [`algorithms/jsonscan.py`](backend/app/algorithms/jsonscan.py) | uniform passage sampling; a brace-depth scan pulls JSON out of chatty LLM replies |

### How evaluation stays fair

Ground truth is **chunk-independent**: each question lists evidence spans (text the right
passage must contain), not chunk ids. A retrieved chunk counts as relevant if it contains a
span, or at least 80% of its tokens. That keeps recall comparable across parsers, chunk sizes
and embedders, which chunk-id labels cannot do.

### How Document AI scores a field

`confidence = extractor belief × grounding similarity × type validity`. Every value is located in
the document text, first by exact match and then by approximate matching to tolerate OCR noise.
A value that cannot be found is probably made up by the LLM, so it is flagged and its confidence
is halved.

## Quick start

Requirements: Python 3.11, Node 20. Optional: Docker, Ollama, Tesseract.

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                 # core; runs fully offline with the 'hashing' embedder
pip install -e ".[ml,pdfplumber,ocr]"   # real embedders, rerankers, classifiers and OCR
cp ../.env.example .env                 # optional: API keys, log location...
uvicorn app.main:app --reload           # http://localhost:8000/docs

# Frontend (second terminal)
cd frontend
npm install
npm run dev                             # http://localhost:5173 (proxies /api to :8000)
```

For local LLMs, install [Ollama](https://ollama.com) and run `ollama pull llama3.2:3b`.

### Everything in Docker

```bash
docker compose -f deploy/docker-compose.yml up -d web api qdrant ollama   # http://localhost:3000
```

The compose file also has Postgres, Milvus and Weaviate; start the services you need.

## Tests

```bash
cd backend
pytest                 # unit, API, pipeline and vector-store contract tests (no services needed)
pytest -m slow         # real models: embedders, rerankers, semantic chunking, RVL-CDIP classifiers
pytest -m integration  # vector DBs from docker compose
ruff check . && mypy app
```

On every push, CI runs lint, type checks, the tests with coverage, and the strict TypeScript build.

## Deploy

The live demo runs on free plans with no credit card:

```
 Vercel (React app) ──► Render free (FastAPI, Docker) ──► Supabase (Postgres + pgvector + Storage)
                                         │
                                         └──► Groq (Llama 3.3 70B) · Jina embeddings · Cohere rerank
```

A 512 MB server cannot hold PyTorch, so the API runs with `RAGFORGE_DEPLOY_PROFILE=cloud`:
the hosted models come from APIs, and components that need local models (BGE, cross-encoders,
RoBERTa/DiT, EasyOCR, Docling, Ollama) are listed as "runs locally or with Docker". The same
code runs every component on a laptop or with Docker compose.

1. **Supabase**: create a project. Copy the *Session pooler* connection string (Connect button)
   and, from Project Settings → API, the project URL and a secret key.
2. **Render**: New → Blueprint → this repo. [render.yaml](render.yaml) builds
   [deploy/render/Dockerfile](deploy/render/Dockerfile); fill in the database URL, Supabase URL
   and key, and the Groq, Jina and Cohere keys when asked.
3. **Vercel**: import the repo with root directory `frontend` and set
   `VITE_API_URL=https://<your-service>.onrender.com`.

The free Render service sleeps after 15 idle minutes; the web app shows a banner while the first
request wakes it (about a minute).

**Your own VM** (e.g. an Oracle Cloud Always Free Ampere instance) runs the full stack with local
models, Qdrant and Ollama behind automatic HTTPS: `bash deploy/oracle/setup.sh`
(see [deploy/oracle](deploy/oracle)).

## Project layout

```
backend/app/
  algorithms/    hand-written algorithms (no framework imports)
  components/    parsers, chunkers, embedders, vectorstores, retrievers, rerankers, llms,
                 classifiers, extractors; base.py interfaces + registry.py
  domain/        Pydantic models shared by every layer
  pipeline/      builder, ingestion and query pipelines, event bus
  evaluation/    scoring and synthetic QA generation
  idp/           field templates and grounding
  services/      use-case facades
  infra/         SQLAlchemy tables, repositories, upload storage, Supabase archive
  api/v1/        FastAPI routers
frontend/src/    API client + hooks, components, pages
deploy/          docker compose, Render image, VM setup (Caddy + Ollama)
```

## License

[MIT](LICENSE)
