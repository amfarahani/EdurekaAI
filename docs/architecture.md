# Architecture and workflow

## Logical architecture

```text
Streamlit UI
    |
    v
FastAPI
    |
    +--> Upload and document management
    +--> Format-specific ingestion
    +--> Chunking
    +--> OpenAI embedding provider
    +--> Persistent Chroma vector store
    +--> Retrieval
    +--> RAG/chat generation
    +--> LangGraph agent
    +--> Safety/reliability checks
```

## Processing workflow

1. Upload PDF, TXT, CSV, or selected Excel sheet.
2. Validate format/signature and size.
3. Extract and normalize text.
4. Split text into 1,000-character chunks with 150-character overlap.
5. Generate OpenAI embeddings for chunks.
6. Persist vectors and source metadata in Chroma.
7. Embed a user query and retrieve the top 3 chunks.
8. Assemble retrieved evidence into a grounded prompt.
9. Generate a chat answer with citations.
10. Validate grounding/citations and expose agent trace.

## Deployment boundary

For local Windows deployment, FastAPI and Streamlit run as separate processes. Chroma uses a local persistent
directory. API keys remain in the local environment or `.env`, which is ignored by Git.
