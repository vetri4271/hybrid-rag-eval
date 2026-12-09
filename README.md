# Hybrid RAG Eval

I built this project to see how much better a retrieval-augmented generation (RAG) pipeline gets when you combine vector search with keyword search and a cross-encoder reranker—instead of just relying on basic embeddings. It takes local PDFs, answers questions with inline page citations, and includes an evaluation script to compare dense-only search against the full hybrid setup.

## Why I Built It This Way

Basic "chat with your PDF" setups usually embed chunks, grab the top 3 cosine-similarity matches, and pass them to an LLM. That works fine for broad questions, but it often misses exact terms, acronyms, or specific numbers.

To fix that, this pipeline runs in four steps:

1. **Chunking (`src/ingestion.py`):** Reads PDFs from `data/sample_docs/` with PyMuPDF and splits pages into overlapping chunks, snapping to sentence boundaries so ideas aren't cut in half. It also hashes the folder contents so the index doesn't rebuild every time the app restarts.
2. **Hybrid Search + Reranking (`src/retriever.py`):** Runs `BAAI/bge-small-en-v1.5` embeddings in FAISS alongside a `BM25` keyword index, merges both lists using Reciprocal Rank Fusion (RRF), and passes the top candidates through `ms-marco-MiniLM-L-6-v2` to pick the best matches.
3. **Grounded Answers (`src/generator.py`):** Uses Llama 3.3 70B via Groq to answer strictly from the retrieved snippets with `[1]`, `[2]` citations. If the answer isn't in the text, it returns `"Insufficient evidence in the provided documents."` instead of guessing.
4. **Ablation Benchmarking (`src/evaluator.py`):** Runs the same test questions through `dense_only` mode and `hybrid_rerank` mode, scoring faithfulness, answer relevance, context recall, and latency.

## Folder Layout

```text
hybrid-rag-eval/
├── app.py                 # Streamlit demo UI
├── data/
│   ├── index/             # Cached FAISS index and chunk metadata
│   └── sample_docs/       # Put your PDFs here
├── src/
│   ├── config.py          # Models, chunk sizes, and env settings
│   ├── ingestion.py       # PDF parsing, chunking, and corpus hashing
│   ├── retriever.py       # FAISS + BM25 + RRF + Cross-Encoder
│   ├── generator.py       # Citation-enforced LLM responses
│   ├── evaluator.py       # Dense vs. Hybrid benchmark runner
│   └── api.py             # FastAPI server
├── tests/
│   └── test_pipeline.py   # Pytest checks for retrieval, caching, and abstention
├── .env.example
└── requirements.txt
```

## Getting Started

1. **Set up the environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Add your API key and PDFs:**
   * Copy `.env.example` to `.env` and set `GROQ_API_KEY` to your Groq key.
   * Drop 1–3 PDFs into `data/sample_docs/` (or upload them later from the Streamlit sidebar).

3. **Run the tests:**
   ```bash
   pytest
   ```

4. **Run the benchmark:**
   ```bash
   python -m src.evaluator
   ```

5. **Start the UI or API:**
   ```bash
   streamlit run app.py
   ```
   Or if you want the REST endpoint (`POST /query` and `GET /health`):
   ```bash
   uvicorn src.api:app --reload
   ```

## Benchmark Notes

Once you run `python -m src.evaluator` on your own PDFs, drop your measured numbers here:

| Mode | Faithfulness | Answer Relevance | Context Recall | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Dense-Only (FAISS) | — | — | — | — |
| Hybrid + Reranker | — | — | — | — |

## Next Steps

* Containerize the FastAPI service with Docker and deploy it on AWS.
* Add harder multi-hop and unanswerable test questions to check how reliably the model refuses when context is missing.
