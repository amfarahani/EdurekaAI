import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Literal
from starlette.requests import Request

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT, settings
from app.agent import AgentTools, build_agent_graph
from app.chunking import CHUNK_OVERLAP, CHUNK_SIZE, create_chunks
from app.ingestion import csv_text, delimited_text, excel_sheets, excel_text, pdf_text
from app.rag import OpenAIChatProvider, build_prompt
from app.safety import safety_message, validate_grounded_answer, with_retries
from app.vector_store import OpenAIEmbeddingProvider, VectorStore

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SUPPORTED_FORMATS = {"pdf", "txt", "csv", "xls", "xlsx"}
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

app = FastAPI(
    title="Edureka AI",
    description="Enterprise document knowledge and decision support API",
    version="0.1.0",
)

documents: dict[str, dict[str, object]] = {}


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


class QueryRequest(BaseModel):
    document_id: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=200)


class QueryResponse(BaseModel):
    status: Literal["placeholder"]
    request_id: str
    document_id: str
    answer: str
    sources: list[dict[str, str]]


class ExtractRequest(BaseModel):
    document_id: str = Field(min_length=1)
    sheet: str | None = None


class ChunkRequest(BaseModel):
    document_id: str = Field(min_length=1)
    sheet: str | None = None


class IndexRequest(BaseModel):
    document_id: str = Field(min_length=1)
    sheet: str | None = None
    collection: str = "enterprise_files"


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=20)
    document_id: str | None = None
    format: str | None = None
    sheet: str | None = None
    collection: str = "enterprise_files"


class RAGRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=20)
    document_id: str | None = None
    collection: str = "enterprise_files"


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    document_id: str | None = None
    collection: str = "enterprise_files"


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "code": "validation_error",
            "message": "One or more request fields are invalid.",
            "detail": exc.errors(),
        },
    )


def _extension(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


def _validate_signature(extension: str, content: bytes) -> bool:
    if extension == "pdf":
        return content.startswith(b"%PDF-")
    if extension == "xls":
        return content.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
    if extension == "xlsx":
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                return "xl/workbook.xml" in archive.namelist()
        except zipfile.BadZipFile:
            return False
    if extension in {"txt", "csv"}:
        try:
            content.decode("utf-8")
            return True
        except UnicodeDecodeError:
            try:
                content.decode("cp1252")
                return True
            except UnicodeDecodeError:
                return False
    return False


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Edureka AI API", "status": "running"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "llm_model": settings.llm_model}


@app.post("/documents/upload")
async def upload_document(file: UploadFile) -> dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=422, detail="A filename is required.")

    extension = _extension(file.filename)
    if extension not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file format. Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 10 MB upload limit.")
    if not content:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    if not _validate_signature(extension, content):
        raise HTTPException(status_code=422, detail="File content does not match the declared format.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    document_id = str(uuid.uuid4())
    stored_path = UPLOAD_DIR / f"{document_id}.{extension}"
    stored_path.write_bytes(content)
    documents[document_id] = {
        "filename": file.filename,
        "format": extension,
        "size": len(content),
        "path": stored_path,
    }
    await file.close()

    response: dict[str, object] = {
        "status": "uploaded",
        "document_id": document_id,
        "filename": file.filename,
        "format": extension,
        "size_bytes": len(content),
    }
    if extension in {"xls", "xlsx"}:
        response["sheets"] = excel_sheets(stored_path)
    return response


@app.get("/documents/{document_id}/sheets")
def document_sheets(document_id: str) -> dict[str, object]:
    document = documents.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if str(document["format"]) not in {"xls", "xlsx"}:
        raise HTTPException(status_code=400, detail="Sheet selection is only available for Excel documents.")
    return {"document_id": document_id, "sheets": excel_sheets(Path(str(document["path"])))}


@app.post("/documents/extract")
def extract_document(request: ExtractRequest) -> dict[str, object]:
    document = documents.get(request.document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    path = Path(str(document["path"]))
    extension = str(document["format"])
    if extension == "pdf":
        text, metadata, likely_scanned = pdf_text(path)
        if likely_scanned:
            raise HTTPException(
                status_code=422,
                detail="This PDF appears to be scanned/image-only and OCR is not enabled.",
            )
    elif extension in {"txt", "csv"}:
        if extension == "csv":
            text, metadata = csv_text(path)
        else:
            text = delimited_text(path.read_bytes())
            metadata = [{"characters": len(text)}]
    elif extension in {"xls", "xlsx"}:
        if not request.sheet:
            raise HTTPException(status_code=422, detail="A sheet name is required for Excel documents.")
        sheets = excel_sheets(path)
        if request.sheet not in sheets:
            raise HTTPException(status_code=422, detail="Sheet name is not present in the workbook.")
        text, metadata = excel_text(path, request.sheet)
    else:
        raise HTTPException(status_code=415, detail="Unsupported document format.")

    if not text:
        raise HTTPException(status_code=422, detail="No extractable text was found.")
    return {
        "status": "extracted",
        "document_id": request.document_id,
        "filename": document["filename"],
        "format": extension,
        "text": text,
        "metadata": metadata,
    }


@app.post("/documents/chunk")
def chunk_document(request: ChunkRequest) -> dict[str, object]:
    document = documents.get(request.document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    path = Path(str(document["path"]))
    extension = str(document["format"])
    if extension == "pdf":
        text, source_metadata, likely_scanned = pdf_text(path)
        if likely_scanned:
            raise HTTPException(
                status_code=422,
                detail="This PDF appears to be scanned/image-only and OCR is not enabled.",
            )
    elif extension == "csv":
        text, source_metadata = csv_text(path)
    elif extension == "txt":
        text = delimited_text(path.read_bytes())
        source_metadata = [{"characters": len(text)}]
    elif extension in {"xls", "xlsx"}:
        if not request.sheet:
            raise HTTPException(status_code=422, detail="A sheet name is required for Excel documents.")
        sheets = excel_sheets(path)
        if request.sheet not in sheets:
            raise HTTPException(status_code=422, detail="Sheet name is not present in the workbook.")
        text, source_metadata = excel_text(path, request.sheet)
    else:
        raise HTTPException(status_code=415, detail="Unsupported document format.")

    if not text:
        raise HTTPException(status_code=422, detail="No extractable text was found.")

    chunks = create_chunks(text)
    enriched_chunks = []
    for chunk in chunks:
        enriched_chunks.append(
            {
                **chunk,
                "document_id": request.document_id,
                "filename": document["filename"],
                "format": extension,
                "sheet": request.sheet,
                "source_metadata": source_metadata,
            }
        )

    lengths = [len(str(chunk["text"])) for chunk in enriched_chunks]
    return {
        "status": "chunked",
        "document_id": request.document_id,
        "chunk_size": CHUNK_SIZE,
        "overlap": CHUNK_OVERLAP,
        "chunk_count": len(enriched_chunks),
        "character_count": len(text),
        "min_chunk_characters": min(lengths, default=0),
        "max_chunk_characters": max(lengths, default=0),
        "chunks": enriched_chunks,
    }


def _vector_store(collection: str = "enterprise_files", require_embeddings: bool = False) -> VectorStore:
    if not settings.llm_api_key:
        if require_embeddings:
            raise HTTPException(status_code=503, detail="LLM_API_KEY is required for OpenAI embeddings.")
        return VectorStore(settings.vector_store_path, None, collection)
    try:
        provider = OpenAIEmbeddingProvider(settings.llm_api_key, settings.embedding_model)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return VectorStore(settings.vector_store_path, provider, collection)


@app.post("/documents/index")
def index_document(request: IndexRequest) -> dict[str, object]:
    chunked = chunk_document(ChunkRequest(document_id=request.document_id, sheet=request.sheet))
    document = documents[request.document_id]
    store = _vector_store(request.collection, require_embeddings=True)
    indexed = store.index(
        request.document_id,
        str(document["filename"]),
        chunked["chunks"],
    )
    return {
        "status": "indexed",
        "document_id": request.document_id,
        "collection": request.collection,
        "chunk_count": indexed,
    }


@app.get("/vectors/documents")
def indexed_documents(collection: str = "enterprise_files") -> dict[str, object]:
    store = _vector_store(collection)
    return {"collection": collection, "documents": store.documents()}


@app.delete("/vectors/documents/{document_id}")
def delete_indexed_document(document_id: str, collection: str = "enterprise_files") -> dict[str, object]:
    store = _vector_store(collection)
    deleted = store.delete_document(document_id)
    return {"status": "deleted", "document_id": document_id, "collection": collection, "chunk_count": deleted}


@app.post("/retrieval/search")
def search_retrieval(request: RetrievalRequest) -> dict[str, object]:
    store = _vector_store(request.collection, require_embeddings=True)
    filters: dict[str, object] = {}
    if request.format:
        filters["format"] = request.format
    if request.sheet:
        filters["sheet"] = request.sheet
    results = store.search(
        request.query,
        top_k=request.top_k,
        document_id=request.document_id,
        where=filters,
    )
    return {
        "status": "retrieved",
        "query": request.query,
        "collection": request.collection,
        "top_k": request.top_k,
        "results": results,
    }


@app.post("/rag/query")
def rag_query(request: RAGRequest) -> dict[str, object]:
    safety_issue = safety_message(request.question)
    if safety_issue:
        raise HTTPException(status_code=400, detail=safety_issue)
    if not settings.llm_api_key:
        raise HTTPException(status_code=503, detail="LLM_API_KEY is required for RAG generation.")

    store = _vector_store(request.collection, require_embeddings=True)
    results = store.search(
        request.question,
        top_k=request.top_k,
        document_id=request.document_id,
    )
    if not results:
        return {
            "status": "insufficient_evidence",
            "answer": "Insufficient evidence in the retrieved documents.",
            "model": settings.llm_model,
            "sources": [],
        }

    system_prompt, user_prompt = build_prompt(request.question, results)
    try:
        provider = OpenAIChatProvider(settings.llm_api_key, settings.llm_model)
        answer = with_retries(
            lambda: provider.answer(system_prompt, user_prompt),
            retries=2,
            timeout_seconds=30,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    sources = []
    for result in results:
        metadata = result["metadata"]
        sources.append(
            {
                "source": f"Source {result['rank']}",
                "document_id": metadata.get("document_id", ""),
                "filename": metadata.get("filename", ""),
                "chunk_index": metadata.get("chunk_index"),
                "start": metadata.get("start"),
                "end": metadata.get("end"),
                "sheet": metadata.get("sheet", ""),
                "similarity": result["similarity"],
            }
        )
    return {
        "status": "generated",
        "answer": answer,
        "model": settings.llm_model,
        "sources": sources,
        "grounding": validate_grounded_answer(answer, len(sources)),
    }


@app.post("/agent/query")
def agent_query(request: AgentRequest) -> dict[str, object]:
    safety_issue = safety_message(request.question)
    if safety_issue:
        raise HTTPException(status_code=400, detail=safety_issue)

    class ApiAgentTools(AgentTools):
        def retrieve(self, question: str, document_id: str | None) -> list[dict[str, object]]:
            retrieval_request = RetrievalRequest(
                query=question,
                top_k=3,
                document_id=document_id,
                collection=request.collection,
            )
            return search_retrieval(retrieval_request)["results"]

        def generate(self, question: str, results: list[dict[str, object]]) -> dict[str, object]:
            rag_request = RAGRequest(
                question=question,
                top_k=3,
                document_id=request.document_id,
                collection=request.collection,
            )
            return rag_query(rag_request)

    graph = build_agent_graph(ApiAgentTools())
    try:
        state = graph.invoke(
            {
                "question": request.question,
                "document_id": request.document_id,
                "trace": [],
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Agent execution failed: {exc}") from exc

    return {
        "status": "completed",
        "answer": state.get("answer", ""),
        "plan": state.get("plan", {}),
        "sources": state.get("sources", []),
        "validation": state.get("validation", {}),
        "trace": state.get("trace", []),
    }

@app.post("/query", response_model=QueryResponse)
def query_document(request: QueryRequest) -> QueryResponse:
    document = documents.get(request.document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    request_id = str(uuid.uuid4())
    filename = str(document["filename"])
    return QueryResponse(
        status="placeholder",
        request_id=request_id,
        document_id=request.document_id,
        answer=(
            "Placeholder response: document ingestion and retrieval are not implemented yet. "
            "The approved interaction flow is working."
        ),
        sources=[{"document_id": request.document_id, "filename": filename, "status": "not_ingested"}],
    )

