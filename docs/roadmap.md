# Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Scaffold: config, logging, CI, Dockerfile, docker-compose | ✅ |
| 1 | Walking skeleton: domain, registry, pipelines, services, DB, API, tests | ✅ |
| 2 | Parsers: pdfplumber, Docling, LlamaParse, Tesseract, EasyOCR, PaddleOCR, Auto + Parser Lab endpoint | ✅ PyMuPDF, pdfplumber, EasyOCR verified; Docling/Paddle/LlamaParse untested |
| 3 | Vector DBs: Qdrant, Milvus, Pinecone, Weaviate (+ contract tests) | ✅ Qdrant tested (embedded), ⏳ Milvus/Weaviate/Pinecone need docker / keys |
| 4 | Retrieval + reranking (dense/BM25/hybrid/MMR; cross-encoder, FlashRank, bi-encoder, MMR, RRF ensemble, Cohere, Jina) | ✅ local models verified (`pytest -m slow`); Cohere/Jina need keys |
| 5 | React + TypeScript frontend: builder, playground, compare, parser lab | ✅ |
| 6 | Evaluation: QA sets, metrics, benchmark grid, leaderboard | ✅ |
| 7 | Document AI: classification (keyword, LLM, RoBERTa, DiT) + typed field extraction with grounding | ✅ |
| 8 | Deploy configs (HF Space image + workflow, Vercel, nginx + compose), README | ✅ configs; ⏳ go live (needs HF + Vercel accounts), demo GIF |
