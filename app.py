import os
import time
import streamlit as st
from src.config import settings
from src.generator import GroundedGenerator
from src.retriever import HybridRetriever

st.set_page_config(page_title="Hybrid RAG Research Explorer", layout="wide")
st.title("Hybrid RAG Engine — Interactive Demo")
st.caption("Dense (FAISS) + Sparse (BM25) + RRF + Cross-Encoder Reranking with Grounded Citations")

os.makedirs(settings.data_dir, exist_ok=True)

with st.sidebar:
    st.header("Corpus & Retrieval Settings")
    uploaded_files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)
    if uploaded_files:
        for uf in uploaded_files:
            target_path = os.path.join(settings.data_dir, uf.name)
            with open(target_path, "wb") as f:
                f.write(uf.getbuffer())
        st.success(f"Saved {len(uploaded_files)} PDF(s) to {settings.data_dir}")

    mode = st.selectbox("Retrieval Mode", ["hybrid_rerank", "dense_only"], index=0)
    top_k = st.slider("Top-K Evidence Chunks", min_value=1, max_value=6, value=settings.top_k_rerank)
    rebuild_clicked = st.button("Load / Refresh Index")


@st.cache_resource(show_spinner="Loading FAISS & BM25 index...")
def get_retriever(_cache_bust: float) -> HybridRetriever:
    return HybridRetriever.from_cache_or_build(
        data_dir=settings.data_dir,
        index_dir=settings.index_dir,
    )


cache_bust = time.time() if rebuild_clicked else 0.0

try:
    retriever = get_retriever(cache_bust)
    st.sidebar.info(f"Indexed chunks ready: {len(retriever.chunks)}")
except Exception as exc:
    st.warning(f"Index not ready yet: {exc}")
    st.stop()

question = st.text_input("Ask a question about your indexed PDFs:")

if st.button("Run Query") and question.strip():
    try:
        generator = GroundedGenerator()
        t0 = time.perf_counter()
        chunks = retriever.retrieve(question, top_k=top_k, mode=mode)
        answer = generator.generate(question, chunks)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        st.subheader("Grounded Answer")
        st.markdown(answer)
        st.caption(f"Total End-to-End Latency: {elapsed_ms} ms | Mode: {mode}")

        st.subheader("Retrieved Source Snippets")
        for idx, c in enumerate(chunks, start=1):
            with st.expander(f"[{idx}] {c['source']} — Page {c['page']} (Score: {c['score']})"):
                st.write(c["text"])
    except Exception as exc:
        st.error(f"Query failed: {exc}")
