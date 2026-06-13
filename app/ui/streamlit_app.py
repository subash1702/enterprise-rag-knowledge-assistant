from __future__ import annotations

import uuid

import requests
import streamlit as st

from app.core.config import get_settings

settings = get_settings()

st.set_page_config(page_title="Enterprise RAG Knowledge Assistant", page_icon="🔎", layout="wide")
st.title("Enterprise RAG Knowledge Assistant")
st.caption("Hybrid BM25 + FAISS retrieval with LangGraph orchestration, source citations, and lineage logging.")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

with st.sidebar:
    st.header("Controls")
    api_url = st.text_input("API base URL", value=settings.api_base_url)
    department = st.text_input("Metadata filter: department", value="")
    document_type = st.text_input("Metadata filter: document_type", value="")
    uploaded_file = st.file_uploader("Upload document", type=["txt", "md", "pdf", "csv"])
    if uploaded_file and st.button("Upload"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
        data = {"department": department or "general", "document_type": document_type or "document"}
        response = requests.post(f"{api_url}/documents/upload", files=files, data=data, timeout=30)
        st.write(response.json())
    if st.button("Rebuild index"):
        response = requests.post(f"{api_url}/documents/reindex", timeout=120)
        st.write(response.json())

question = st.text_area("Ask a question", placeholder="Example: What does the AI roadmap say about model governance?")

if st.button("Ask", type="primary") and question.strip():
    filters = {}
    if department.strip():
        filters["department"] = department.strip()
    if document_type.strip():
        filters["document_type"] = document_type.strip()

    payload = {"question": question, "session_id": st.session_state.session_id, "metadata_filters": filters}
    with st.spinner("Retrieving and synthesizing answer..."):
        response = requests.post(f"{api_url}/chat", json=payload, timeout=120)
    if response.ok:
        data = response.json()
        st.subheader("Answer")
        st.write(data["answer"])
        st.caption(f"Cached: {data.get('cached', False)} | Session: {data['session_id']}")
        st.subheader("Retrieved sources")
        for index, source in enumerate(data.get("sources", []), start=1):
            with st.expander(f"Source {index} | score={source['score']} | {source['metadata'].get('file_name', 'unknown')}"):
                st.json(source["metadata"])
                st.write(source["content"])
    else:
        st.error(response.text)
