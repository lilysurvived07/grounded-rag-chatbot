import json
from pathlib import Path
import pytest
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, context_recall, faithfulness, answer_relevancy
from app.retriever import HybridRetriever
from app.generator import generate_answer

@pytest.mark.rag_eval
def test_rag_quality_gates():
    retriever = HybridRetriever(use_rerank=False)
    rows = []
    for line in Path("evals/golden_set.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        ctxs = retriever.retrieve(item["question"], k=4, mode="dense")
        ans, _ = generate_answer(item["question"], ctxs)
        rows.append({
            "question": item["question"],
            "answer": ans,
            "contexts": [c["text"] for c in ctxs],
            "ground_truth": item["ground_truth"],
        })
    scores = evaluate(
        Dataset.from_list(rows),
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
    ).to_pandas().mean(numeric_only=True)
    assert scores["faithfulness"] >= 0.80
    assert scores["context_recall"] >= 0.75
    assert scores["context_precision"] >= 0.70
    assert scores["answer_relevancy"] >= 0.75
