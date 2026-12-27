# Edureka AI Capstone

Generative AI–powered enterprise document knowledge system.

## Task 1: project foundation

The initial foundation includes:

- A FastAPI backend.
- A Streamlit user interface shell.
- Pydantic-based environment configuration.
- A minimal pytest API test suite.

## Task 2: user interaction layer

The initial interaction flow includes:

- Streamlit upload and question controls.
- FastAPI upload and query endpoints.
- Validation for supported formats, 10 MB uploads, and 200-character questions.
- Structured placeholder responses until document ingestion and RAG are implemented.

Supported uploads: PDF, TXT, CSV, XLS, and XLSX.

## Task 3: document ingestion

The ingestion foundation includes:

- PDF text extraction with PyMuPDF.
- TXT and CSV text extraction with UTF-8/cp1252 decoding.
- XLS and XLSX sheet discovery and selected-sheet extraction.
- Normalized text and format-specific source metadata.
- Detection of image-only/scanned PDFs, which return an unsupported-OCR response.
- No chunking or embedding; these remain later tasks.

For Excel documents, upload the workbook, obtain the available sheet names from the upload response or
`GET /documents/{document_id}/sheets`, and extract with `POST /documents/extract` using `sheet`.

## Task 4: semantic-search preparation

Extracted text can be converted to retrieval-ready chunks with `POST /documents/chunk`.
The initial configuration uses 1,000-character chunks with 150-character overlap. Chunk responses include
character offsets, document/sheet metadata, source metadata, and chunk statistics.

Excel documents require a sheet name. The Streamlit UI also provides a chunk preview and statistics.

## Task 5: vector knowledge store

The Task 5 vector store uses persistent Chroma storage at `data/vector_store/` and the
`text-embedding-3-small` OpenAI embedding model.

- `POST /documents/index` indexes a document's extracted chunks.
- `GET /vectors/documents` lists indexed documents.
- `DELETE /vectors/documents/{document_id}` removes a document's vectors.

Set `LLM_API_KEY` locally for live indexing. Tests use a fake vector store and do not require credentials.
The default collection is `enterprise_files`.

## Task 6: intelligent document retrieval

`POST /retrieval/search` embeds a query and searches the `enterprise_files` Chroma collection. The default
retrieval count is 3 ranked chunks. Results include text, rank, distance/similarity, and source metadata.
Optional filters include document ID, format, and sheet.

Live search requires `LLM_API_KEY`; tests use a fake vector store and do not require credentials.

## Task 7: retrieval-augmented generation

`POST /rag/query` retrieves evidence, assembles a grounded prompt, and generates an answer with the
configured OpenAI chat model (`gpt-4o-mini` by default). Responses include citations/source metadata.
The prompt requires evidence citations and an explicit insufficient-evidence response.

Live RAG generation requires `LLM_API_KEY`. Tests use fake retrieval and chat providers.

## Task 8: agent-based reasoning

`POST /agent/query` runs an explicit LangGraph plan/retrieve/generate/validate workflow. The graph reuses
Task 6 retrieval and Task 7 RAG, and returns the plan, answer, sources, validation, and node trace.

Tests use fake agent tools; live execution requires configured retrieval and chat API access.

## Task 9: reliability and safety

The API includes request IDs, structured validation errors, prompt-injection/unsafe-request checks,
grounding/citation validation, and bounded chat-provider retries (2) with a 30-second timeout.
Provider failures and insufficient evidence are returned without presenting fallback text as a grounded answer.

## Task 10: deployment and documentation

- [Architecture and workflow](docs/architecture.md)
- [Local Windows deployment guide](docs/TASK_10_DEPLOYMENT.md)
- [Tasks 1–9 traceability](docs/TASK_1_9_TRACEABILITY.md)

The documented deployment target is local Windows. Docker and cloud deployment are not included.

## Prerequisites

- Python 3.11 or newer.
- Git.
- An OpenAI API key for later LLM features. The foundation does not call OpenAI.

## Local setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
Copy-Item .env.example .env
```

Edit `.env` locally. Never commit real API keys.

## Run locally

Start the API:

```powershell
python -m uvicorn app.api.main:app --reload
```

In another terminal, activate the environment and start Streamlit:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run ui/streamlit_app.py
```

- API: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Streamlit: http://127.0.0.1:8501

## Tests

```powershell
python -m pytest
```

## Environment variables

| Variable | Purpose |
|---|---|
| `LLM_API_KEY` | OpenAI API key for later LLM operations |
| `LLM_MODEL` | Chat model name |
| `EMBEDDING_MODEL` | Embedding model name |
| `VECTOR_STORE_PATH` | Persistent vector store location |

## Security

The repository is public. Do not commit `.env`, API keys, proprietary documents, personal data, or generated local vector stores. Use sanitized/synthetic files in public demonstrations.
