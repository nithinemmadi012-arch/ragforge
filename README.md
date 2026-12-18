# RAGForge

**A modular Document AI + RAG workbench.** Choose a component for every stage of the pipeline at runtime, then compare and benchmark the combinations:

```
 upload ──► Parser ──► Chunker ──► Embedder ──► Vector DB          (per collection)
                                                    │
 question ──────────────► Retriever ──► Reranker ──► LLM ──► answer + citations   (per query)
```

| Stage | Options |
|---|---|
| Parser | PyMuPDF (+Tesseract fallback), pdfplumber, Docling, LlamaParse, Tesseract, EasyOCR, PaddleOCR, Auto |
| Chunker | Fixed window, Recursive, Sentence, Markdown headers, Semantic |
| Embedder | BGE small / base / M3, E5, MiniLM, Ollama embeddings, OpenAI, Hashing (offline) |
| Vector DB | In-memory (numpy), Qdrant, Milvus, Pinecone, Weaviate |
| Retriever | Dense, BM25, Hybrid (RRF), MMR |
| Reranker | Cross-encoder (MiniLM, BGE), FlashRank, Bi-encoder, MMR, RRF ensemble, Cohere, Jina |
| LLM | Ollama (any local model), Groq, any OpenAI-compatible endpoint |

> 🚧 Work in progress. See [`docs/roadmap.md`](docs/roadmap.md).

## Quick start (backend)

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate      # or: source .venv/bin/activate
pip install -e ".[dev]"            # core: runs with the offline 'hashing' embedder
pip install -e ".[ml,pdfplumber]"  # real embedding + reranking models
cp ../.env.example .env            # optional: API keys, log location, etc.
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the interactive API.

```bash
pytest            # unit + contract + API tests, no external services needed
```

## Architecture highlights

- **Strategy + Registry**: every stage is an interface. Implementations self-register with a decorator, so adding one never touches existing code (Open/Closed).
- **Builder** assembles validated pipelines; **Observer** streams progress events; **Decorator** adds embedding caching; **Adapter** wraps each vector DB SDK; **Composite** builds the RRF-ensemble reranker out of other rerankers; **Repository** hides SQLAlchemy behind domain models.
- **Contract tests** run one behavioural suite against every vector store (Liskov substitution, enforced in CI).
- **Hand-written algorithms** with tests and Big-O notes: BM25 inverted index, heap top-k, RRF, MMR, recursive/semantic splitting, LRU cache, IR metrics (Recall@k, MRR, nDCG).

## License

MIT
