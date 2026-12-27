import os

import httpx
import streamlit as st


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_title("Edureka AI")
st.title("Enterprise Document Assistant")
st.caption("Task 1 foundation")

try:
    response = httpx.get(f"{API_URL}/health", timeout=5)
    response.raise_for_status()
    health = response.json()
    st.success(f"API healthy ({health.get('llm_model', 'unknown model')})")
except (httpx.HTTPError, ValueError):
    st.warning("API is unavailable. Start the FastAPI server and refresh.")

