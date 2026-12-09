from unittest.mock import MagicMock, patch
from src.generator import GroundedGenerator
from src.ingestion import DocumentChunk, chunk_page_text
from src.retriever import HybridRetriever


def test_chunk_page_text_creates_metadata():
    text = "First sentence is here. Second sentence follows cleanly. Third sentence wraps up."
    chunks = chunk_page_text(text=text, source="sample.pdf", page=2, chunk_size=50, chunk_overlap=10)
    assert len(chunks) >= 2
    assert all(c.source == "sample.pdf" and c.page == 2 for c in chunks)
    assert chunks[0].chunk_id.startswith("sample.pdf_p2_c0")


def test_hybrid_retriever_prioritizes_exact_and_semantic_match():
    chunks = [
        DocumentChunk("c1", "guide.pdf", 1, "Amazon S3 object storage scales to trillions of objects."),
        DocumentChunk("c2", "guide.pdf", 3, "Reciprocal Rank Fusion combines dense vectors with BM25 lexical scores."),
        DocumentChunk("c3", "guide.pdf", 5, "Espresso extraction relies on pressure and grind distribution."),
    ]
    retriever = HybridRetriever(chunks)
    hits = retriever.retrieve("How does Reciprocal Rank Fusion combine BM25?", top_k=1, mode="hybrid_rerank")
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "c2"
    assert hits[0]["page"] == 3


def test_retriever_cache_persists_and_reloads(tmp_path):
    chunks = [
        DocumentChunk("c1", "doc.pdf", 1, "FAISS indexes dense embeddings for fast similarity search."),
        DocumentChunk("c2", "doc.pdf", 2, "BM25 ranks documents using lexical term frequencies."),
    ]
    data_dir = tmp_path / "docs"
    data_dir.mkdir()
    index_dir = tmp_path / "idx"
    index_dir.mkdir()

    with patch("src.retriever.load_and_chunk_pdfs", return_value=chunks):
        r1 = HybridRetriever.from_cache_or_build(data_dir=str(data_dir), index_dir=str(index_dir))
        assert len(r1.chunks) == 2

        # Second call should reload from cached files without rebuilding
        r2 = HybridRetriever.from_cache_or_build(data_dir=str(data_dir), index_dir=str(index_dir))
        assert len(r2.chunks) == 2
        assert r2.index.ntotal == 2


def test_generator_abstains_on_empty_context_or_query():
    mock_client = MagicMock()
    with patch("src.generator.Groq", return_value=mock_client):
        gen = GroundedGenerator(api_key="test-key")
        assert gen.generate("", [{"source": "a.pdf", "page": 1, "text": "Some text"}]) == (
            "Insufficient evidence in the provided documents."
        )
        assert gen.generate("What is the SLA?", []) == (
            "Insufficient evidence in the provided documents."
        )
        mock_client.chat.completions.create.assert_not_called()
