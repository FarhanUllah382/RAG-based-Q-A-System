import streamlit as st
import os
import pickle
import faiss

from backend.document_loader import read_document
from backend.chunking import chunking
from backend.embeddings import build_faiss_index
from backend.rag import semantic_search, answer_with_llm
from utils.file_hash import get_file_hash

st.title("📄 RAG-Based Document Q&A")

uploaded_file = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])

if uploaded_file:
    file_bytes = uploaded_file.getvalue()
    file_hash = get_file_hash(file_bytes)

    upload_path = f"data/uploads/{file_hash}"
    index_dir = f"index/{file_hash}"

    os.makedirs("data/uploads", exist_ok=True)
    os.makedirs(index_dir, exist_ok=True)

    # Save file
    with open(upload_path, "wb") as f:
        f.write(file_bytes)

    index_path = f"{index_dir}/faiss.index"
    chunks_path = f"{index_dir}/chunks.pkl"

    if os.path.exists(index_path):
        # FAST PATH
        index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")

        st.success("Index loaded ⚡")

    else:
        # SLOW (ONCE)
        text = read_document(upload_path)
        chunks = chunking(text)

        index, model = build_faiss_index(chunks)

        faiss.write_index(index, index_path)
        with open(chunks_path, "wb") as f:
            pickle.dump(chunks, f)

        st.success("Index built & saved ✅")

    st.session_state["index"] = index
    st.session_state["chunks"] = chunks
    st.session_state["model"] = model

query = st.text_input("Ask a question")

if query and "index" in st.session_state:
    with st.spinner("Thinking..."):
        results = semantic_search(
            query,
            st.session_state["chunks"],
            st.session_state["index"],
            st.session_state["model"]
        )
        answer = answer_with_llm(results, query)

    st.subheader("Answer")
    st.write(answer)
