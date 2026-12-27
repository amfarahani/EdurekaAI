# Tasks 1–9 traceability

| Task | Primary implementation/evidence |
|---|---|
| 1 Project foundation | Repository, FastAPI, Streamlit, environment, pytest |
| 2 Interaction layer | Upload/query API and Streamlit flow |
| 3 Document ingestion | `app/ingestion.py`, format extractors, scanned-PDF detection |
| 4 Chunk preparation | `app/chunking.py`, 1,000-character chunks, 150-character overlap |
| 5 Vector store | `app/vector_store.py`, Chroma, OpenAI embeddings |
| 6 Retrieval | `/retrieval/search`, ranked top-3 results |
| 7 RAG | `app/rag.py`, `/rag/query`, citations |
| 8 Agent reasoning | `app/agent.py`, `/agent/query`, LangGraph trace |
| 9 Reliability/safety | `app/safety.py`, guardrails, retries, grounding |

## Evidence checklist

- Repository URL and commit history.
- Test output/screenshots.
- API health and OpenAPI page.
- Streamlit upload/extraction/chunk/search/RAG/agent screenshots.
- Evaluation documents, if used.
- Known limitations and unresolved risks.
