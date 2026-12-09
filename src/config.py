import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    top_k_retrieval: int = int(os.getenv("TOP_K_RETRIEVAL", "12"))
    top_k_rerank: int = int(os.getenv("TOP_K_RERANK", "3"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    data_dir: str = os.getenv("DATA_DIR", "data/sample_docs")
    index_dir: str = os.getenv("INDEX_DIR", "data/index")


settings = Settings()
