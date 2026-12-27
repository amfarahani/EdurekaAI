from fastapi.testclient import TestClient

from app.api.main import app, documents


client = TestClient(app)


def test_root() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_and_placeholder_query() -> None:
    documents.clear()
    upload = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"Enterprise policy notes.", "text/plain")},
    )

    assert upload.status_code == 200
    payload = upload.json()
    assert payload["status"] == "uploaded"
    assert payload["format"] == "txt"

    query = client.post(
        "/query",
        json={"document_id": payload["document_id"], "question": "What are the policy notes?"},
    )

    assert query.status_code == 200
    assert query.json()["status"] == "placeholder"
    assert query.json()["sources"][0]["filename"] == "notes.txt"


def test_upload_rejects_unsupported_format() -> None:
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.docx", b"fake", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )

    assert response.status_code == 415


def test_query_rejects_empty_question() -> None:
    response = client.post("/query", json={"document_id": "missing", "question": ""})

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_query_rejects_unknown_document() -> None:
    response = client.post("/query", json={"document_id": "missing", "question": "What is this?"})

    assert response.status_code == 404


def test_txt_extraction() -> None:
    documents.clear()
    upload = client.post(
        "/documents/upload",
        files={"file": ("policy.txt", b"First line.\n\nSecond   line.", "text/plain")},
    )
    document_id = upload.json()["document_id"]

    extracted = client.post("/documents/extract", json={"document_id": document_id})

    assert extracted.status_code == 200
    assert extracted.json()["status"] == "extracted"
    assert extracted.json()["text"] == "First line.\nSecond line."


def test_create_chunks_for_text_document() -> None:
    documents.clear()
    text = "x" * 1200
    upload = client.post(
        "/documents/upload",
        files={"file": ("long.txt", text.encode(), "text/plain")},
    )
    document_id = upload.json()["document_id"]

    chunked = client.post("/documents/chunk", json={"document_id": document_id})

    assert chunked.status_code == 200
    assert chunked.json()["status"] == "chunked"
    assert chunked.json()["chunk_size"] == 1000
    assert chunked.json()["overlap"] == 150
    assert chunked.json()["chunk_count"] == 2
    assert len(chunked.json()["chunks"][0]["text"]) == 1000

