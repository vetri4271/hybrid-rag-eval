import json
import os
import pickle
import re
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from src.config import settings
from src.ingestion import DocumentChunk, compute_corpus_fingerprint, load_and_chunk_pdfs


class HybridRetriever:
    def __init__(
        self,
        chunks: list[DocumentChunk],
        embedding_model_name: str = settings.embedding_model,
        reranker_model_name: str = settings.reranker_model,
        index: faiss.Index | None = None,
        embeddings: np.ndarray | None = None,
    ):
        if not chunks:
            raise ValueError("Cannot build HybridRetriever with zero chunks.")

        self.chunks = chunks
        self.embedding_model_name = embedding_model_name
        self.reranker_model_name = reranker_model_name
        self.embedder = SentenceTransformer(embedding_model_name)
        self.reranker = CrossEncoder(reranker_model_name)

        corpus = [c.text for c in chunks]

        if index is not None and embeddings is not None:
            self.index = index
            self.embeddings = embeddings
        else:
            dense_vectors = self.embedder.encode(corpus, normalize_embeddings=True)
            self.embeddings = np.array(dense_vectors, dtype="float32")
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)

        tokenized_corpus = [re.findall(r"\w+", text.lower()) for text in corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)

    @classmethod
    def from_cache_or_build(
        cls,
        data_dir: str = settings.data_dir,
        index_dir: str = settings.index_dir,
        embedding_model_name: str = settings.embedding_model,
        reranker_model_name: str = settings.reranker_model,
    ) -> "HybridRetriever":
        os.makedirs(index_dir, exist_ok=True)
        fingerprint = compute_corpus_fingerprint(
            data_dir=data_dir,
            embedding_model=embedding_model_name,
        )
        cache_prefix = os.path.join(index_dir, f"rag_{fingerprint[:16]}")
        meta_path = f"{cache_prefix}_meta.json"
        faiss_path = f"{cache_prefix}.faiss"
        chunks_path = f"{cache_prefix}_chunks.pkl"

        if os.path.exists(meta_path) and os.path.exists(faiss_path) and os.path.exists(chunks_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            if meta.get("fingerprint") == fingerprint:
                with open(chunks_path, "rb") as cf:
                    cached_chunks = pickle.load(cf)
                loaded_index = faiss.read_index(faiss_path)
                reconstructed = np.vstack(
                    [loaded_index.reconstruct(i) for i in range(loaded_index.ntotal)]
                ).astype("float32")
                return cls(
                    chunks=cached_chunks,
                    embedding_model_name=embedding_model_name,
                    reranker_model_name=reranker_model_name,
                    index=loaded_index,
                    embeddings=reconstructed,
                )

        chunks = load_and_chunk_pdfs(data_dir=data_dir)
        retriever = cls(
            chunks=chunks,
            embedding_model_name=embedding_model_name,
            reranker_model_name=reranker_model_name,
        )

        faiss.write_index(retriever.index, faiss_path)
        with open(chunks_path, "wb") as cf:
            pickle.dump(chunks, cf)
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump({"fingerprint": fingerprint, "num_chunks": len(chunks)}, mf)

        return retriever

    def retrieve(
        self,
        query: str,
        top_k: int = settings.top_k_rerank,
        mode: str = "hybrid_rerank",
    ) -> list[dict]:
        n_docs = len(self.chunks)
        fetch_k = min(settings.top_k_retrieval, n_docs)

        q_vec = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        dense_scores, dense_indices = self.index.search(q_vec, fetch_k)
        dense_ids = [int(i) for i in dense_indices[0] if i != -1]

        if mode == "dense_only":
            selected = []
            for score, idx in zip(dense_scores[0], dense_indices[0]):
                if idx == -1:
                    continue
                chunk = self.chunks[int(idx)]
                selected.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "source": chunk.source,
                        "page": chunk.page,
                        "text": chunk.text,
                        "score": round(float(score), 4),
                        "retrieval_mode": "dense_only",
                    }
                )
                if len(selected) >= top_k:
                    break
            return selected

        q_tokens = re.findall(r"\w+", query.lower())
        bm25_scores = self.bm25.get_scores(q_tokens)
        sparse_ids = [int(i) for i in np.argsort(bm25_scores)[::-1][:fetch_k]]

        rrf_scores: dict[int, float] = {}
        k = settings.rrf_k
        for rank, idx in enumerate(dense_ids):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        for rank, idx in enumerate(sparse_ids):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)

        candidate_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:fetch_k]
        candidates = [self.chunks[i] for i in candidate_ids]

        pairs = [[query, c.text] for c in candidates]
        rerank_scores = self.reranker.predict(pairs)

        ranked = sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "page": chunk.page,
                "text": chunk.text,
                "score": round(float(score), 4),
                "rerank_score": round(float(score), 4),
                "retrieval_mode": "hybrid_rerank",
            }
            for chunk, score in ranked
        ]
