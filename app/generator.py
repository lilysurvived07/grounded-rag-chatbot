import os
import time
from typing import Iterable, Mapping, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"

SYSTEM_PROMPT = (
    "You are a grounded RAG assistant. Answer strictly using the provided context chunks. "
    "Cite chunk IDs in brackets like [notes.md_p1_c0]. "
    "If the context does not contain the answer, reply: "
    "\"I don't have enough information in the provided documents.\""
)


def _get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in .env or environment.")

    base_url = os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    return OpenAI(api_key=api_key, base_url=base_url)


def _format_context(chunks: Iterable[Mapping[str, object]]) -> str:
    formatted: list[str] = []
    for chunk in chunks:
        chunk_id = chunk.get("id") or chunk.get("chunk_id") or "unknown"
        text = chunk.get("text") or chunk.get("content") or ""
        formatted.append(f"[{chunk_id}]\n{text}")
    return "\n\n".join(formatted)


def generate_answer(
    question: str,
    chunks: Iterable[Mapping[str, object]],
    model: Optional[str] = None,
    temperature: float = 0.2,
) -> Tuple[str, int]:
    start = time.perf_counter()
    context = _format_context(chunks)
    if not context.strip():
        latency_ms = int((time.perf_counter() - start) * 1000)
        return "I don't have enough information in the provided documents.", latency_ms

    client = _get_client()
    chosen_model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL

    response = client.chat.completions.create(
        model=chosen_model,
        temperature=max(float(temperature), 1e-8),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ],
    )
    content = (response.choices[0].message.content or "").strip()
    latency_ms = int((time.perf_counter() - start) * 1000)
    return content, latency_ms