import hashlib
import os
import re
from dataclasses import dataclass
import fitz  # PyMuPDF
from src.config import settings


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    page: int
    text: str


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_page_text(
    text: str,
    source: str,
    page: int,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[DocumentChunk]:
    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        window = cleaned[start:end]

        if end < len(cleaned):
            split_pos = window.rfind(". ")
            if split_pos > chunk_size // 2:
                window = window[: split_pos + 1]
                end = start + split_pos + 1

        piece = window.strip()
        if piece:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}_p{page}_c{idx}",
                    source=source,
                    page=page,
                    text=piece,
                )
            )
            idx += 1

        if end >= len(cleaned):
            break

        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks


def compute_corpus_fingerprint(
    data_dir: str = settings.data_dir,
    embedding_model: str = settings.embedding_model,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"{embedding_model}|{chunk_size}|{chunk_overlap}".encode("utf-8"))

    if os.path.exists(data_dir):
        for filename in sorted(os.listdir(data_dir)):
            if not filename.lower().endswith(".pdf"):
                continue
            filepath = os.path.join(data_dir, filename)
            stat = os.stat(filepath)
            hasher.update(f"{filename}:{stat.st_size}:{int(stat.st_mtime_ns)}".encode("utf-8"))

    return hasher.hexdigest()


def load_and_chunk_pdfs(
    data_dir: str = settings.data_dir,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    if not os.path.exists(data_dir):
        return chunks

    for filename in sorted(os.listdir(data_dir)):
        if not filename.lower().endswith(".pdf"):
            continue
        filepath = os.path.join(data_dir, filename)
        with fitz.open(filepath) as doc:
            for page_idx in range(len(doc)):
                page_text = doc[page_idx].get_text("text")
                chunks.extend(
                    chunk_page_text(
                        text=page_text,
                        source=filename,
                        page=page_idx + 1,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                )

    return chunks
