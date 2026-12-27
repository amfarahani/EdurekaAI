import os

import httpx
import streamlit as st


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Edureka AI", page_icon=":books:")
st.title("Enterprise Document Assistant")
st.caption("Task 2: document upload and question interaction")

try:
    response = httpx.get(f"{API_URL}/health", timeout=5)
    response.raise_for_status()
    health = response.json()
    st.success(f"API healthy ({health.get('llm_model', 'unknown model')})")
except (httpx.HTTPError, ValueError):
    st.warning("API is unavailable. Start the FastAPI server and refresh.")

uploaded_file = st.file_uploader(
    "Upload a document",
    type=["pdf", "txt", "csv", "xls", "xlsx"],
)

document_id = st.session_state.get("document_id")
if uploaded_file is not None:
    if st.button("Upload document"):
        with st.spinner("Uploading document..."):
            try:
                response = httpx.post(
                    f"{API_URL}/documents/upload",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                    timeout=30,
                )
                if response.status_code >= 400:
                    st.error(response.json().get("detail", "Upload failed."))
                else:
                    document_id = response.json()["document_id"]
                    st.session_state["document_id"] = document_id
                    st.session_state["sheets"] = response.json().get("sheets", [])
                    st.success(f"Uploaded {uploaded_file.name}")
            except (httpx.HTTPError, ValueError):
                st.error("Could not connect to the API.")

if document_id:
    st.caption(f"Document ID: {document_id}")
    sheets = st.session_state.get("sheets", [])
    selected_sheet = None
    if sheets:
        selected_sheet = st.selectbox("Select Excel sheet", sheets)

    if st.button("Extract text"):
        with st.spinner("Extracting document text..."):
            try:
                payload = {"document_id": document_id}
                if selected_sheet:
                    payload["sheet"] = selected_sheet
                response = httpx.post(
                    f"{API_URL}/documents/extract",
                    json=payload,
                    timeout=30,
                )
                if response.status_code >= 400:
                    st.error(response.json().get("detail", "Extraction failed."))
                else:
                    result = response.json()
                    st.subheader("Extracted text")
                    st.text_area("Normalized text", result["text"], height=240)
                    st.json(result["metadata"])
            except (httpx.HTTPError, ValueError):
                st.error("Could not connect to the API.")

    if st.button("Create retrieval chunks"):
        with st.spinner("Creating chunks..."):
            try:
                payload = {"document_id": document_id}
                if selected_sheet:
                    payload["sheet"] = selected_sheet
                response = httpx.post(
                    f"{API_URL}/documents/chunk",
                    json=payload,
                    timeout=30,
                )
                if response.status_code >= 400:
                    st.error(response.json().get("detail", "Chunking failed."))
                else:
                    result = response.json()
                    st.subheader("Chunk statistics")
                    st.write(
                        f"{result['chunk_count']} chunks; "
                        f"{result['character_count']} characters; "
                        f"{result['chunk_size']} characters/chunk; "
                        f"{result['overlap']} characters overlap."
                    )
                    for chunk in result["chunks"][:3]:
                        st.text_area(
                            f"Chunk {chunk['index']}",
                            chunk["text"],
                            height=160,
                            key=f"chunk-{chunk['index']}",
                        )
            except (httpx.HTTPError, ValueError):
                st.error("Could not connect to the API.")

    if st.button("Index document in vector store"):
        with st.spinner("Generating embeddings and indexing document..."):
            try:
                payload = {
                    "document_id": document_id,
                    "collection": "enterprise_files",
                }
                if selected_sheet:
                    payload["sheet"] = selected_sheet
                response = httpx.post(
                    f"{API_URL}/documents/index",
                    json=payload,
                    timeout=60,
                )
                if response.status_code >= 400:
                    st.error(response.json().get("detail", "Indexing failed."))
                else:
                    st.success(
                        f"Indexed {response.json()['chunk_count']} chunks "
                        "in enterprise_files."
                    )
            except (httpx.HTTPError, ValueError):
                st.error("Could not connect to the API.")

    retrieval_query = st.text_input("Search retrieved document chunks")
    if st.button("Search") and retrieval_query.strip():
        with st.spinner("Searching vector store..."):
            try:
                response = httpx.post(
                    f"{API_URL}/retrieval/search",
                    json={
                        "query": retrieval_query,
                        "top_k": 3,
                        "document_id": document_id,
                        "collection": "enterprise_files",
                    },
                    timeout=60,
                )
                if response.status_code >= 400:
                    st.error(response.json().get("detail", "Search failed."))
                else:
                    results = response.json()["results"]
                    st.subheader("Ranked retrieval results")
                    for result in results:
                        st.markdown(
                            f"**Rank {result['rank']}** — "
                            f"similarity: {float(result['similarity']):.4f}"
                        )
                        st.write(result["text"])
                        st.json(result["metadata"])
            except (httpx.HTTPError, ValueError):
                st.error("Could not connect to the API.")

    rag_question = st.text_input("Ask a grounded RAG question")
    if st.button("Generate grounded answer") and rag_question.strip():
        with st.spinner("Retrieving evidence and generating answer..."):
            try:
                response = httpx.post(
                    f"{API_URL}/rag/query",
                    json={
                        "question": rag_question,
                        "top_k": 3,
                        "document_id": document_id,
                        "collection": "enterprise_files",
                    },
                    timeout=90,
                )
                if response.status_code >= 400:
                    st.error(response.json().get("detail", "RAG query failed."))
                else:
                    result = response.json()
                    st.subheader("Grounded answer")
                    st.write(result["answer"])
                    st.caption(f"Model: {result['model']}")
                    st.json(result["sources"])
            except (httpx.HTTPError, ValueError):
                st.error("Could not connect to the API.")

    agent_question = st.text_input("Run agent workflow")
    if st.button("Run agent") and agent_question.strip():
        with st.spinner("Planning, retrieving, generating, and validating..."):
            try:
                response = httpx.post(
                    f"{API_URL}/agent/query",
                    json={
                        "question": agent_question,
                        "document_id": document_id,
                        "collection": "enterprise_files",
                    },
                    timeout=120,
                )
                if response.status_code >= 400:
                    st.error(response.json().get("detail", "Agent query failed."))
                else:
                    result = response.json()
                    st.subheader("Agent answer")
                    st.write(result["answer"])
                    st.subheader("Plan")
                    st.json(result["plan"])
                    st.subheader("Validation")
                    st.json(result["validation"])
                    st.subheader("Trace")
                    st.json(result["trace"])
            except (httpx.HTTPError, ValueError):
                st.error("Could not connect to the API.")

    question = st.text_input("Ask a question", max_chars=200)
    if st.button("Submit question"):
        if not question.strip():
            st.error("Enter a non-empty question.")
        else:
            with st.spinner("Generating placeholder response..."):
                try:
                    response = httpx.post(
                        f"{API_URL}/query",
                        json={"document_id": document_id, "question": question},
                        timeout=30,
                    )
                    if response.status_code >= 400:
                        st.error(response.json().get("detail", "Query failed."))
                    else:
                        result = response.json()
                        st.subheader("Response")
                        st.write(result["answer"])
                        st.caption("This is a placeholder response until RAG is implemented.")
                        st.json(result["sources"])
                except (httpx.HTTPError, ValueError):
                    st.error("Could not connect to the API.")

