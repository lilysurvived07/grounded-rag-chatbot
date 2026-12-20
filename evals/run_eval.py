import json
from pathlib import Path
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import context_precision, context_recall, faithfulness, answer_relevancy
from app.retriever import HybridRetriever
from app.generator import generate_answer

def run(mode="dense", k=4, use_rerank=False, tag="v0-baseline"):
    rows = []
    retriever = HybridRetriever(use_rerank=use_rerank)
    for line in Path("evals/golden_set.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        ctxs = retriever.retrieve(item["question"], k=k, mode=mode)
        ans, _ = generate_answer(item["question"], ctxs)
        rows.append({
            "question": item["question"],
            "answer": ans,
            "contexts": [c["text"] for c in ctxs],
            "ground_truth": item["ground_truth"],
        })

    ds = Dataset.from_list(rows)
    res = evaluate(ds, metrics=[context_precision, context_recall, faithfulness, answer_relevancy])
    df = res.to_pandas()
    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{tag}.csv", index=False)
    print(f"\n=== {tag} Summary ===")
    print(df.mean(numeric_only=True))

if __name__ == "__main__":
    run()
