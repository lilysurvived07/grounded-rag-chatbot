# Grounded RAG Workspace

Local RAG app with citations, abstention on unanswerable queries, latency metrics, and a dark Claude-style Streamlit UI.

## Stack
- Retrieval: Hybrid / dense search with FAISS + optional reranking
- LLM: Groq API (OpenAI-compatible endpoint, default openai/gpt-oss-20b)
- UI: Streamlit (app/ui.py)

## Quick start
1. Copy .env.example to .env and add your Groq API key.
2. Set PYTHONPATH to the project root and run: .\.venv\Scripts\streamlit.exe run app/ui.py
