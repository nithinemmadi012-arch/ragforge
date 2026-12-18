# Progress / handoff notes

_Last updated: 2026-12-19_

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

## Status (~65% overall)

| Area | State |
|---|---|
| Backend core: registry, pipelines, services, SQLAlchemy tables, API, logging | ✅ done: 95 tests, ruff + mypy clean, 81% coverage |
| Chunkers (fixed, recursive, sentence, markdown, semantic) | ✅ code; semantic needs `ml` extra |
| Retrievers (dense, BM25, hybrid RRF, MMR) | ✅ tested |
| Rerankers (none, cross-encoder ×3, FlashRank, bi-encoder, MMR, RRF ensemble, Cohere, Jina) | ✅ code; model ones untested (need `ml` extra) |
| Parsers (PyMuPDF, pdfplumber, Docling, LlamaParse, Tesseract, EasyOCR, PaddleOCR, Auto, plain-text, docx) + Parser Lab `/parse` | ✅ code; only PyMuPDF tested |
| Vector DBs (in-memory, Qdrant, Milvus, Pinecone, Weaviate) | ✅ code; in-memory + Qdrant embedded pass contract tests |
| LLMs (Ollama, OpenAI-compatible, Groq) | ✅ code; tests use a fake LLM |
| Frontend (React + TS + Vite + Tailwind + TanStack Query) | ✅ all 5 pages built; strict TS build passes; flow verified through the dev proxy |
| Evaluation (Phase 6) | ✅ backend + API + Evaluate page; API covered by tests; page builds but not yet checked in a browser |
| IDP extraction, deploy | ⏳ not started |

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

### Next steps
1. Visual pass in a browser + polish (user feedback)
2. Install `ml` extra into `C:\dev\envs\ragforge` (models download to D: via the `.cache` junction) and test real embedders/rerankers
3. Browser check of the Evaluate page with a real run
4. Phase 7: IDP field extraction (port from IDC_IDP)
5. Phase 8: deploy + README polish

## Open items for the owner
- Git identity set for this repo (nithinemmadi012-arch). Code is on https://github.com/nithinemmadi012-arch/ragforge (branch `main`).
- Install Docker Desktop, Ollama, Tesseract to `D:\dev\tools` (data on D:); get free Pinecone / Groq keys when needed
- Rotate the LlamaParse key hardcoded in the old `IDC_IDP/idp/idp_core/parsers/llama_parser.py`
