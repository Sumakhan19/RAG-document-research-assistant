import os
import streamlit as st
from pathlib import Path

from rag_agent import build_graph, ingest_files

st.set_page_config(page_title="AI Document Research Assistant", page_icon="📚", layout="wide")
st.title("📚 AI-Powered Document Research Assistant")
st.caption("Local RAG + Agentic routing with LangChain, LangGraph, Ollama and ChromaDB")

with st.sidebar:
    st.header("1. Add documents")
    uploads = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )
    if st.button("Index uploaded documents", type="primary", disabled=not uploads):
        with st.spinner("Reading, chunking and indexing documents..."):
            temp_paths = []
            upload_dir = Path("uploaded_docs")
            upload_dir.mkdir(exist_ok=True)
            for uploaded in uploads:
                path = upload_dir / uploaded.name
                path.write_bytes(uploaded.getbuffer())
                temp_paths.append(str(path))
            try:
                count = ingest_files(temp_paths)
                st.success(f"Indexed {count} text chunks.")
            except Exception as exc:
                st.error(f"Indexing failed: {exc}")

    st.divider()
    st.header("2. Model settings")
    st.write(f"Chat model: `{os.getenv('OLLAMA_CHAT_MODEL', 'tinyllama')}`")
    st.write(f"Embedding model: `{os.getenv('OLLAMA_EMBED_MODEL', 'nomic-embed-text')}`")
    st.caption("Make sure both models are downloaded in Ollama.")

st.subheader("Ask a question")
question = st.text_input(
    "Your question",
    placeholder="Example: Explain the key concepts in my uploaded documents."
)
if st.button("Ask assistant", type="primary", disabled=not question.strip()):
    try:
        graph = build_graph()
        with st.spinner("The assistant is deciding whether document retrieval is needed..."):
            result = graph.invoke({"question": question, "route": "", "context": "", "sources": [], "answer": ""})
        st.markdown("### Answer")
        st.write(result["answer"])
        st.info(f"Agent decision: {result['route']}")
        if result.get("sources"):
            st.markdown("### Retrieved sources")
            for source in result["sources"]:
                st.write(f"- {source}")
    except Exception as exc:
        st.error(f"Could not answer: {exc}")
        st.caption("Check that Ollama is running, the models are downloaded, and documents have been indexed.")

st.divider()
st.caption("Tip: Start by uploading a small PDF or TXT file, index it, and ask a question that can be answered from it.")
