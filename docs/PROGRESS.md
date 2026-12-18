# Progress / handoff notes

_Last updated: 2026-12-19_

## How to resume

```bash
# Backend (venv lives outside the repo)
cd Desktop/ragforge/backend
../../Environmnets/ragforge/Scripts/python.exe -m pytest -q          # 72 tests should pass
../../Environmnets/ragforge/Scripts/python.exe -m uvicorn app.main:app --reload

# Frontend (node_modules already installed)
cd Desktop/ragforge/frontend
npm run dev      # http://localhost:5173, proxies /api to :8000
```

## Status (~55% overall)

| Area | State |
|---|---|
| Backend core: registry, pipelines, services, SQLAlchemy tables, API, logging | ✅ done: 72 tests, ruff + mypy clean, 80% coverage |
| Chunkers (fixed, recursive, sentence, markdown, semantic) | ✅ code; semantic needs `ml` extra |
| Retrievers (dense, BM25, hybrid RRF, MMR) | ✅ tested |
| Rerankers (none, cross-encoder ×3, FlashRank, bi-encoder, MMR, RRF ensemble, Cohere, Jina) | ✅ code; model ones untested (need `ml` extra) |
| Parsers (PyMuPDF, pdfplumber, Docling, LlamaParse, Tesseract, EasyOCR, PaddleOCR, Auto, plain-text, docx) + Parser Lab `/parse` | ✅ code; only PyMuPDF tested |
| Vector DBs (in-memory, Qdrant, Milvus, Pinecone, Weaviate) | ✅ code; in-memory + Qdrant embedded pass contract tests |
| LLMs (Ollama, OpenAI-compatible, Groq) | ✅ code; tests use a fake LLM |
| Frontend (React + TS + Vite + Tailwind + TanStack Query) | ✅ all 4 pages built; strict TS build passes; flow verified through the dev proxy |
| Evaluation, IDP extraction, deploy | ⏳ not started |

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

### Next steps
1. Visual pass in a browser + polish (user feedback)
2. Install `ml` extra (after pausing OneDrive) and test real embedders/rerankers
3. Phase 6: evaluation (QA set, Recall@k/MRR/nDCG benchmark grid, Evaluate page)
4. Phase 7: IDP field extraction (port from IDC_IDP)
5. Phase 8: deploy + README polish

## Open items for the owner
- Git identity set for this repo (nithinemmadi012-arch). Code is on https://github.com/nithinemmadi012-arch/ragforge (branch `main`).
- Pause OneDrive sync for `Desktop/Environmnets` before installing the `ml` extra (~2 GB)
- Install Docker Desktop, Ollama, Tesseract; get free Pinecone / Groq keys when needed
- Rotate the LlamaParse key hardcoded in the old `IDC_IDP/idp/idp_core/parsers/llama_parser.py`
