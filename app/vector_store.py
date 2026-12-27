import json
from pathlib import Path
from typing import Protocol

import chromadb
from openai import OpenAI


class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbeddingProvider:
    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise ValueError("LLM_API_KEY is required for OpenAI embeddings.")
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


class VectorStore:
    def __init__(
        self,
        persist_directory: str | Path,
        embedding_provider: EmbeddingProvider | None,
        collection_name: str = "enterprise_files",
    ) -> None:
        self.embedding_provider = embedding_provider
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index(self, document_id: str, filename: str, chunks: list[dict[str, object]]) -> int:
        if not chunks:
            return 0
        if self.embedding_provider is None:
            raise ValueError("An embedding provider is required for indexing.")
        texts = [str(chunk["text"]) for chunk in chunks]
        embeddings = self.embedding_provider.embed(texts)
        if len(embeddings) != len(chunks):
            raise RuntimeError("Embedding provider returned an unexpected number of vectors.")

        ids = [f"{document_id}:{chunk['index']}" for chunk in chunks]
        metadatas = [
            {
                "document_id": document_id,
                "filename": filename,
                "chunk_index": int(chunk["index"]),
                "start": int(chunk["start"]),
                "end": int(chunk["end"]),
                "format": str(chunk.get("format", "")),
                "sheet": str(chunk.get("sheet") or ""),
                "source_metadata": json.dumps(chunk.get("source_metadata", [])),
            }
            for chunk in chunks
        ]
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(ids)

    def documents(self) -> list[dict[str, object]]:
        result = self.collection.get(include=["metadatas"])
        grouped: dict[str, dict[str, object]] = {}
        for metadata in result["metadatas"] or []:
            document_id = str(metadata.get("document_id", ""))
            if document_id not in grouped:
                grouped[document_id] = {
                    "document_id": document_id,
                    "filename": metadata.get("filename", ""),
                    "chunk_count": 0,
                }
            grouped[document_id]["chunk_count"] = int(grouped[document_id]["chunk_count"]) + 1
        return list(grouped.values())

    def delete_document(self, document_id: str) -> int:
        existing = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        count = len(existing["ids"])
        if count:
            self.collection.delete(ids=existing["ids"])
        return count

    def search(
        self,
        query: str,
        top_k: int = 3,
        document_id: str | None = None,
        where: dict[str, object] | None = None,
    ) -> list[dict[str, object]]:
        if self.embedding_provider is None:
            raise ValueError("An embedding provider is required for search.")
        query_embedding = self.embedding_provider.embed([query])[0]

        filters = dict(where or {})
        if document_id:
            filters["document_id"] = document_id

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filters or None,
            include=["documents", "metadatas", "distances"],
        )

        ranked: list[dict[str, object]] = []
        ids = result["ids"][0]
        for position, chunk_id in enumerate(ids):
            metadata = (result["metadatas"][0][position] or {})
            distance = result["distances"][0][position]
            ranked.append(
                {
                    "id": chunk_id,
                    "rank": position + 1,
                    "text": result["documents"][0][position],
                    "distance": distance,
                    "similarity": 1 - float(distance),
                    "metadata": metadata,
                }
            )
        return ranked
