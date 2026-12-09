import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.config import settings
from src.generator import GroundedGenerator
from src.retriever import HybridRetriever

app_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = HybridRetriever.from_cache_or_build(
        data_dir=settings.data_dir,
        index_dir=settings.index_dir,
    )
    if not retriever.chunks:
        raise RuntimeError(f"No PDF files found in '{settings.data_dir}'. Add PDFs before starting.")
    app_state["retriever"] = retriever
    app_state["generator"] = GroundedGenerator()
    app_state["chunk_count"] = len(retriever.chunks)
    yield
    app_state.clear()


app = FastAPI(title="Hybrid RAG Evaluation API", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str
    top_k: int = settings.top_k_rerank
    mode: str = "hybrid_rerank"


@app.get("/health")
def health_check():
    return {"status": "ok", "indexed_chunks": app_state.get("chunk_count", 0)}


@app.post("/query")
def query_endpoint(payload: QueryRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if payload.mode not in {"dense_only", "hybrid_rerank"}:
        raise HTTPException(status_code=400, detail="Mode must be 'dense_only' or 'hybrid_rerank'.")

    t0 = time.perf_counter()
    retrieved = app_state["retriever"].retrieve(
        payload.question,
        top_k=payload.top_k,
        mode=payload.mode,
    )
    answer = app_state["generator"].generate(payload.question, retrieved)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "question": payload.question,
        "mode": payload.mode,
        "answer": answer,
        "latency_ms": latency_ms,
        "citations": retrieved,
    }
