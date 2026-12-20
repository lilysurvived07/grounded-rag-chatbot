import html
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import streamlit as st

from app.generator import generate_answer
from app.retriever import HybridRetriever

st.set_page_config(
    page_title="Grounded RAG Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Inter:wght@400;500;600&display=swap');

        :root {
            --bg-canvas: #161614;
            --bg-surface: #1E1D1B;
            --bg-card: #242220;
            --border-hairline: #45413C;
            --text-primary: #F5F3EE;
            --text-secondary: #D6D2CA;
            --accent: #E07A58;
            --accent-hover: #EB8E6F;
            --accent-soft: rgba(224, 122, 88, 0.2);
        }

        .stApp {
            background-color: var(--bg-canvas);
            color: var(--text-primary);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp,
        .stApp p,
        .stApp label,
        .stApp span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stMarkdownContainer"] p {
            color: var(--text-primary);
        }

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] *,
        .metric-pill .k,
        .claude-subtitle,
        [data-testid="stExpander"] summary span {
            color: var(--text-secondary) !important;
            opacity: 1 !important;
        }

        [data-testid="stSidebar"] {
            background-color: var(--bg-surface);
            border-right: 1px solid var(--border-hairline);
        }

        .block-container {
            padding-top: 2.25rem;
            padding-bottom: 3rem;
            max-width: 1140px;
        }

        .claude-title {
            font-family: 'Newsreader', Georgia, serif;
            font-size: 2.15rem;
            font-weight: 500;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            margin: 0 0 0.25rem 0;
            line-height: 1.15;
        }

        .claude-subtitle {
            font-size: 0.95rem;
            margin: 0 0 1.5rem 0;
        }

        .answer-card {
            background: var(--bg-card);
            border: 1px solid var(--border-hairline);
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
            color: var(--text-primary);
            font-size: 0.98rem;
            line-height: 1.72;
            white-space: pre-wrap;
        }

        .answer-label {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--accent-hover);
            background: var(--accent-soft);
            border: 1px solid rgba(224, 122, 88, 0.35);
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.9rem;
        }

        .metric-pill {
            background: var(--bg-card);
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }

        .metric-pill .v {
            font-size: 1.15rem;
            font-weight: 600;
            color: var(--text-primary);
        }

        div[data-testid="stTextInput"] input {
            background-color: var(--bg-card) !important;
            color: var(--text-primary) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 10px !important;
        }

        div[data-testid="stTextInput"] input::placeholder {
            color: #B8B2A8 !important;
            opacity: 1 !important;
        }

        div[data-testid="stFormSubmitButton"] > button,
        button[kind="primary"] {
            background-color: var(--accent) !important;
            border: 1px solid var(--accent) !important;
            color: #161614 !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }

        div[data-testid="stFormSubmitButton"] > button:hover,
        button[kind="primary"]:hover {
            background-color: var(--accent-hover) !important;
            border-color: var(--accent-hover) !important;
        }

        [data-testid="stExpander"] {
            background: var(--bg-card);
            border: 1px solid var(--border-hairline) !important;
            border-radius: 12px !important;
            margin-bottom: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading retriever and index...")
def load_retriever(use_rerank: bool) -> HybridRetriever:
    return HybridRetriever(use_rerank=use_rerank)


def _chunk_id(chunk: Any, idx: int) -> str:
    if isinstance(chunk, Mapping):
        return str(chunk.get("id") or chunk.get("chunk_id") or f"chunk_{idx}")
    return str(getattr(chunk, "id", None) or getattr(chunk, "chunk_id", f"chunk_{idx}"))


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, Mapping):
        return str(chunk.get("text") or chunk.get("content") or "")
    return str(getattr(chunk, "text", None) or getattr(chunk, "content", ""))


def _chunk_score(chunk: Any) -> str:
    if isinstance(chunk, Mapping):
        score = chunk.get("score")
    else:
        score = getattr(chunk, "score", None)
    return f"{float(score):.3f}" if isinstance(score, (int, float)) else "—"


def _count_corpus_files(data_dir: Path) -> int:
    if not data_dir.exists():
        return 0
    return sum(1 for p in data_dir.rglob("*") if p.is_file() and not p.name.startswith("."))


with st.sidebar:
    st.markdown("### Retrieval Controls")
    mode = st.selectbox("Search mode", options=["dense", "hybrid"], index=0)
    k = st.slider("Top-K chunks", min_value=1, max_value=10, value=4)
    use_rerank = st.toggle("Cross-encoder reranking", value=False)

    st.divider()
    st.markdown("### Runtime")
    model_name = os.getenv("OPENAI_MODEL", "openai/gpt-oss-20b")
    provider = "Groq" if "groq.com" in os.getenv("OPENAI_BASE_URL", "") else "OpenAI"
    doc_count = _count_corpus_files(Path("data"))

    st.caption(f"Provider: **{provider}**")
    st.caption(f"Model: `{model_name}`")
    st.caption(f"Sources in `data/`: **{doc_count}**")

    st.divider()
    st.markdown("### Starter prompts")
    sample_queries = [
        "How does consistent hashing reduce key movement?",
        "How are deletes handled across replicas?",
        "What is the default port or replication factor?",
    ]
    for sample in sample_queries:
        if st.button(sample, width="stretch"):
            st.session_state["pending_query"] = sample

st.markdown('<h1 class="claude-title">Grounded RAG Workspace</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="claude-subtitle">Cited answers and explicit abstentions over your local corpus.</p>',
    unsafe_allow_html=True,
)

default_query = st.session_state.pop("pending_query", "")

with st.form("query_form", clear_on_submit=False):
    col_input, col_btn = st.columns([6, 1.2])
    with col_input:
        query = st.text_input(
            "Ask a question",
            value=default_query,
            placeholder="Ask anything grounded in your documents...",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Ask", type="primary", width="stretch")

if submitted and query.strip():
    retriever = load_retriever(use_rerank=use_rerank)

    t0 = time.perf_counter()
    with st.spinner("Searching corpus and drafting response..."):
        contexts: Sequence[Any] = retriever.retrieve(query.strip(), k=k, mode=mode)
        retrieval_ms = int((time.perf_counter() - t0) * 1000)

        try:
            answer, gen_ms = generate_answer(query.strip(), contexts)
        except Exception as exc:
            st.error(f"Generation failed: {exc}")
            st.stop()

    m_cols = st.columns(4)
    metrics = [
        ("Generation", f"{gen_ms} ms"),
        ("Total time", f"{retrieval_ms + gen_ms} ms"),
        ("Mode", mode),
        ("Reranker", "On" if use_rerank else "Off"),
    ]
    for col, (label, value) in zip(m_cols, metrics):
        col.markdown(
            f'<div class="metric-pill"><div class="k">{label}</div><div class="v">{value}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    answer_col, sources_col = st.columns([1.35, 1], gap="large")

    with answer_col:
        safe_answer = html.escape(answer)
        st.markdown(
            f"""
            <div class="answer-card">
                <div class="answer-label">✦ Grounded Response</div>
                <div>{safe_answer}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sources_col:
        st.markdown(f"#### Sources ({len(contexts)})")
        if not contexts:
            st.info("No chunks returned for this query.")
        else:
            for idx, chunk in enumerate(contexts):
                cid = _chunk_id(chunk, idx)
                score = _chunk_score(chunk)
                text = _chunk_text(chunk)
                with st.expander(f"[{cid}] · score {score}", expanded=(idx == 0)):
                    st.write(text)
elif submitted:
    st.warning("Type a question first.")