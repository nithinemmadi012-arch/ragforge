# Progress / handoff notes

_Last updated: 2026-12-27_

## How to resume

```bash
# Backend (venv lives outside the repo, on the SSD; installed with .[dev,qdrant])
cd C:/dev/projects/ragforge/backend
C:/dev/envs/ragforge/Scripts/python.exe -m pytest -q          # all tests should pass
C:/dev/envs/ragforge/Scripts/python.exe -m uvicorn app.main:app --reload

# Frontend (node_modules already installed)
cd C:/dev/projects/ragforge/frontend
npm run dev      # http://localhost:5173, proxies /api to :8000
```

Disk layout: code and venvs on C: (`C:\dev`); bulky data on D: (`D:\dev`): HF/pip/npm caches,
Ollama models, Docker data. `~\.cache` is a junction to `D:\dev\cache\dotcache`.

## Deployment plan (chosen 2026-12-27: free, no credit card)

Vercel (frontend, live) -> Render free (API, `render.yaml`, `deploy/render/Dockerfile`, profile
`cloud`) -> Supabase (Postgres metadata + pgvector + Storage for originals). Models: Groq
Llama 3.3 70B, Jina embeddings v3, Cohere embed v4 / rerank 3.5. Measured peak memory in cloud
mode: ~215 MB (limit 512 MB); torch never loads. Oracle VM (`deploy/oracle`) kept as the
full-stack option. Hugging Face Spaces dropped (Docker Spaces now need a paid plan).

Added for it: `pgvector` store (contract-tested on embedded Postgres via `pgserver`),
`jina-embed` and `cohere-embed`, semantic chunker `embedder: auto`, `cloud` deploy profile,
Supabase Storage archive (`app/infra/archive.py`), frontend wake-up banner and cloud defaults.

## Status (~97%: code complete; going live is the last step)

| Area | State |
|---|---|
| Backend core: registry, pipelines, services, SQLAlchemy tables, API, logging | ✅ 154 tests + 7 real-model tests, ruff + mypy clean |
| Chunkers (fixed, recursive, sentence, markdown, semantic) | ✅ all verified (semantic with a real embedder) |
| Retrievers (dense, BM25, hybrid RRF, MMR) | ✅ tested |
| Rerankers (cross-encoder, FlashRank, bi-encoder, MMR, RRF ensemble, Cohere, Jina) | ✅ local models verified; Cohere/Jina need keys |
| Parsers | ✅ PyMuPDF, pdfplumber, EasyOCR, Auto verified; Docling/Paddle/Tesseract/LlamaParse not installed locally |
| Vector DBs (in-memory, pgvector, Qdrant, Milvus, Pinecone, Weaviate) | ✅ in-memory, pgvector, Qdrant embedded pass contract tests; others need Docker/keys |
| LLMs (Ollama, OpenAI-compatible, Groq) | ✅ code; tests use a fake LLM (no Ollama or Groq key on this machine yet) |
| Evaluation (Phase 6) | ✅ backend, API, Evaluate page |
| Document AI (Phase 7) | ✅ classifiers (keyword, LLM, RoBERTa, DiT verified), extractors (regex, LLM, hybrid), Document AI page; live-checked on the sample PDF and a scanned JPG |
| Deploy (Phase 8) | ✅ HF Space image + GitHub workflow, Vercel config, nginx web image + compose service, README, LICENSE. ⏳ not yet live; Docker images not built locally (no Docker installed) |

### Frontend: done
- `src/api/`: types, client, SSE reader (`streamQuery`, `watchJob`), React Query hooks
- `src/components/`: `ui.tsx`, `ParamsForm` (form generated from JSON schema), `ComponentPicker`,
  `QueryOptionsPanel`, `results.tsx` (`SourceCard` with rank shift, `TimingBar`)
- `src/hooks/useQueryStream.ts`
- Pages: `CollectionsPage` (+ Pipeline Builder), `CollectionDetailPage` (upload + live job progress), `PlaygroundPage` (+ reusable `AnswerView`)

### Frontend: verified 2026-12-19
Create collection → upload → live SSE job progress → streamed query (hybrid + MMR) → Parser Lab → delete,
all through the Vite proxy. Fixed: proxy target must be 127.0.0.1 (Node resolves localhost to IPv6).
Fixed: `auto` parser imported Pillow even for text-only PDFs.

### Evaluation (Phase 6): how it works
- QA datasets: import CSV/JSON (`question`, `reference_answer`, `evidence` spans) or LLM-generate from a collection
  (`app/evaluation/generation.py`: reservoir sampling, brace-scan JSON extraction, answer must appear in the chunk).
- Relevance is chunk-independent: a chunk counts if it contains an evidence span (token substring, or >= 80% token
  overlap), so recall is comparable across parsers / chunk sizes / embedders (`app/evaluation/scoring.py`).
- A run = collections × query configs, executed on the JobRunner; each cell stores recall/precision/hit/nDCG@k, MRR,
  MRR before rerank (reranker lift), answer F1/EM, and p50/p95 latency per stage. Unfinished runs are marked failed on restart.
- Frontend: `pages/EvaluatePage.tsx` (datasets, run builder, run list), `components/evaluation.tsx` (sortable
  leaderboard, best-in-column highlight, CSV export, per-question drill-down), `lib/datasetIO.ts` (RFC 4180 CSV parser).

### Document AI (Phase 7): how it works
- Component kinds `classifier` and `extractor` (`app/components/classifiers`, `app/components/extractors`).
- Typed values parsed by `app/algorithms/fieldtypes.py`; each value grounded in the text by `app/idp/grounding.py`
  (exact, then Myers approximate match from `app/algorithms/fuzzy.py`); confidence = belief × similarity × validity.
- Templates in `app/idp/templates.py`; "auto" picks one from the predicted document type.
- API: `GET /api/v1/idp/templates`, `POST /api/v1/idp/extract` (multipart: file + `options` JSON).
- Scanned invoices: OCR now reads two-column "Seller: / Client:" blocks column by column (split_label_columns), so the seller and buyer no longer merge.

### Next steps
1. Go live: HF Space (API) + Vercel (web). Steps in README "Deploy"; needs the owner's HF and Vercel accounts and a Groq key.
2. Browser pass over all pages + a demo GIF for the README.
3. Optional: install Docker Desktop/Ollama/Tesseract to `D:\dev\tools` and run `pytest -m integration`.

## Open items for the owner
- Git identity set for this repo (nithinemmadi012-arch). Code is on https://github.com/nithinemmadi012-arch/ragforge (branch `main`).
- Install Docker Desktop, Ollama, Tesseract to `D:\dev\tools` (data on D:); get free Pinecone / Groq keys when needed
- Rotate the LlamaParse key hardcoded in the old `IDC_IDP/idp/idp_core/parsers/llama_parser.py`
