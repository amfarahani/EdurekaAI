# Edureka AI Capstone

Generative AI–powered enterprise document knowledge system.

## Task 1: project foundation

The initial foundation includes:

- A FastAPI backend.
- A Streamlit user interface shell.
- Pydantic-based environment configuration.
- A minimal pytest API test suite.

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
