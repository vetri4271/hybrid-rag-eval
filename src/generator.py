from groq import Groq
from src.config import settings


class GroundedGenerator:
    def __init__(self, api_key: str = settings.groq_api_key, model: str = settings.llm_model):
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing. Set it in .env or environment variables.")
        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(self, query: str, retrieved_chunks: list[dict]) -> str:
        if not query or not query.strip():
            return "Insufficient evidence in the provided documents."
        if not retrieved_chunks:
            return "Insufficient evidence in the provided documents."

        context_blocks = [
            f"[{i}] (Source: {c['source']}, Page {c['page']}): {c['text']}"
            for i, c in enumerate(retrieved_chunks, start=1)
        ]
        context_str = "\n\n".join(context_blocks)

        system_prompt = (
            "You are a precise research assistant. Answer strictly using the provided context. "
            "Cite supporting claims inline using [1], [2], etc. "
            "If the context does not contain enough information to answer the question, respond ONLY with: "
            "'Insufficient evidence in the provided documents.'"
        )
        user_prompt = f"Context:\n{context_str}\n\nQuestion: {query.strip()}\n\nAnswer:"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=512,
        )
        content = response.choices[0].message.content
        return content.strip() if content else "Insufficient evidence in the provided documents."
