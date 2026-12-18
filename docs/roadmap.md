# Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Scaffold: config, logging, CI, Dockerfile, docker-compose | ✅ |
| 1 | Walking skeleton: domain, registry, pipelines, services, DB, API, tests | ✅ |
| 2 | Parsers: pdfplumber, Docling, LlamaParse, Tesseract, EasyOCR, PaddleOCR, Auto + Parser Lab endpoint | ✅ code, ⏳ real-engine tests |
| 3 | Vector DBs: Qdrant, Milvus, Pinecone, Weaviate (+ contract tests) | ✅ Qdrant tested (embedded), ⏳ Milvus/Weaviate/Pinecone need docker / keys |
| 4 | Retrieval + reranking (dense/BM25/hybrid/MMR; cross-encoder, FlashRank, bi-encoder, MMR, RRF ensemble, Cohere, Jina) | ✅ code, ⏳ model tests |
| 5 | React + TypeScript frontend: builder, playground, compare, parser lab | ✅ |
| 6 | Evaluation: QA sets, metrics, benchmark grid, charts | ⏳ |
| 7 | IDP mode: field extraction + document classification (ported from IDC_IDP) | ⏳ |
| 8 | Deploy (HF Spaces + Vercel), demo GIF, benchmark table | ⏳ |
