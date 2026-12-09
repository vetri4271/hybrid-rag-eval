import json
import time
from groq import Groq
from src.config import settings
from src.generator import GroundedGenerator
from src.retriever import HybridRetriever


class RAGEvaluator:
    def __init__(self, api_key: str = settings.groq_api_key, model: str = settings.llm_model):
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing. Set it in .env or environment variables.")
        self.client = Groq(api_key=api_key)
        self.model = model

    def evaluate_item(self, query: str, context: list[dict], answer: str) -> dict:
        context_text = "\n".join(c["text"] for c in context)
        prompt = f"""Evaluate the RAG response on three metrics from 0.0 to 1.0:
1. faithfulness: Are all claims in the Answer strictly supported by the Context? (1.0 = zero hallucination)
2. answer_relevance: Does the Answer directly address the Question?
3. context_recall: Does the retrieved Context cover the key facts needed to answer the Question?

Return ONLY valid JSON with keys: "faithfulness", "answer_relevance", "context_recall", "reason".

Question: {query}
Context: {context_text}
Answer: {answer}"""

        res = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        parsed = json.loads(res.choices[0].message.content)
        return {
            "faithfulness": float(parsed.get("faithfulness", 0.0)),
            "answer_relevance": float(parsed.get("answer_relevance", 0.0)),
            "context_recall": float(parsed.get("context_recall", 0.0)),
            "reason": str(parsed.get("reason", "")),
        }


def _evaluate_mode(
    retriever: HybridRetriever,
    generator: GroundedGenerator,
    evaluator: RAGEvaluator,
    questions: list[str],
    mode: str,
) -> dict:
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        docs = retriever.retrieve(q, mode=mode)
        answer = generator.generate(q, docs)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        scores = evaluator.evaluate_item(q, docs, answer)
        rows.append(
            {
                "question": q,
                "mode": mode,
                "latency_ms": latency_ms,
                "faithfulness": scores["faithfulness"],
                "answer_relevance": scores["answer_relevance"],
                "context_recall": scores["context_recall"],
                "reason": scores["reason"],
            }
        )

    n = max(len(rows), 1)
    return {
        "mode": mode,
        "avg_faithfulness": round(sum(r["faithfulness"] for r in rows) / n, 3),
        "avg_relevance": round(sum(r["answer_relevance"] for r in rows) / n, 3),
        "avg_context_recall": round(sum(r["context_recall"] for r in rows) / n, 3),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 1),
        "details": rows,
    }


def format_ablation_markdown(dense_summary: dict, hybrid_summary: dict) -> str:
    return (
        "| Pipeline Variant | Avg Faithfulness | Avg Relevance | Avg Context Recall | Avg Latency (ms) |\n"
        "| :--- | :---: | :---: | :---: | :---: |\n"
        f"| Dense-Only (FAISS) | {dense_summary['avg_faithfulness']:.2f} | "
        f"{dense_summary['avg_relevance']:.2f} | {dense_summary['avg_context_recall']:.2f} | "
        f"{dense_summary['avg_latency_ms']:.1f} |\n"
        f"| Hybrid (FAISS + BM25 + RRF + Reranker) | {hybrid_summary['avg_faithfulness']:.2f} | "
        f"{hybrid_summary['avg_relevance']:.2f} | {hybrid_summary['avg_context_recall']:.2f} | "
        f"{hybrid_summary['avg_latency_ms']:.1f} |"
    )


def run_ablation_benchmark(
    questions: list[str],
    data_dir: str = settings.data_dir,
    index_dir: str = settings.index_dir,
) -> dict:
    retriever = HybridRetriever.from_cache_or_build(data_dir=data_dir, index_dir=index_dir)
    if not retriever.chunks:
        raise RuntimeError(f"No PDFs found in '{data_dir}'. Add at least one PDF file.")

    generator = GroundedGenerator()
    evaluator = RAGEvaluator()

    dense_summary = _evaluate_mode(retriever, generator, evaluator, questions, mode="dense_only")
    hybrid_summary = _evaluate_mode(retriever, generator, evaluator, questions, mode="hybrid_rerank")

    table_md = format_ablation_markdown(dense_summary, hybrid_summary)
    print("\n=== ABLATION BENCHMARK RESULTS ===\n")
    print(table_md)
    print("\nDetailed JSON:")
    print(json.dumps({"dense_only": dense_summary, "hybrid_rerank": hybrid_summary}, indent=2))

    return {
        "dense_only": dense_summary,
        "hybrid_rerank": hybrid_summary,
        "markdown_table": table_md,
    }


if __name__ == "__main__":
    sample_questions = [
        "What is the primary architecture or methodology described in the document?",
        "What key findings, metrics, or trade-offs are reported?",
        "What security, operational, or implementation constraints are mentioned?",
    ]
    run_ablation_benchmark(sample_questions)
