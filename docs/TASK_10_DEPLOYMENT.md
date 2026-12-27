# Task 10: Local Windows deployment and documentation

## Supported deployment

This Task 10 implementation documents local Windows deployment. Docker and cloud hosting are out of scope.

## Prerequisites

- Windows 10/11.
- Python 3.11 or newer.
- Git.
- OpenAI API access for live embeddings/chat.
- Network access to the configured API provider.

## Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
Copy-Item .env.example .env
```

Set secrets in `.env` locally. Do not commit the file.

## Run

Terminal 1:

```powershell
cd C:\Users\amf\Projects\EdurekaAI
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```powershell
cd C:\Users\amf\Projects\EdurekaAI
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS="false"
$env:STREAMLIT_SERVER_HEADLESS="true"
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

- API: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- UI: http://127.0.0.1:8501

Stop both processes with Ctrl+C.

## Persistence and secrets

- Chroma persists under `data/vector_store/`.
- Uploaded files are under `data/uploads/`.
- `.env` must remain local and ignored.
- Keep the public repository free of proprietary documents and API keys.

## Operational checks

```powershell
python -m pytest -q
curl.exe http://127.0.0.1:8000/health
```

If ports are occupied, stop the existing process or select alternate ports. If Streamlit API URL settings differ,
set `API_URL` to the FastAPI base URL.

## Known limitations

- Local, non-authenticated development deployment.
- Chroma local persistence is not designed for horizontal scale.
- Image-only/scanned PDFs require OCR, which is not implemented.
- No production identity, authorization, encryption-at-rest, or secrets vault.
- Retrieval/RAG quality depends on document extraction, chunking, embedding, and model behavior.
- OpenAI/Groq provider changes and API cost/rate limits require configuration review.
- Public-repository code must not be treated as a confidential document repository.
