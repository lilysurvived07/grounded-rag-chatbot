import pickle
from pathlib import Path
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

INDEX_DIR = Path("index")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

class HybridRetriever:
    def __init__(self, use_rerank=False):
        self.index = faiss.read_index(str(INDEX_DIR / "faiss.index"))
        with open(INDEX_DIR / "chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.bm25 = BM25Okapi([c["text"].lower().split() for c in self.chunks])
        self.reranker = CrossEncoder(RERANK_MODEL) if use_rerank else None

    def retrieve(self, query, k=4, mode="dense"):
        q_emb = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        _, faiss_ids = self.index.search(q_emb, k * 2)
        cand_ids = list(dict.fromkeys(faiss_ids[0].tolist()))

        if mode == "hybrid":
            bm25_scores = self.bm25.get_scores(query.lower().split())
            top_bm25 = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[: k * 2]
            cand_ids = list(dict.fromkeys(cand_ids + top_bm25))

        results = [self.chunks[i] for i in cand_ids if 0 <= i < len(self.chunks)]
        if self.reranker and results:
            scores = self.reranker.predict([(query, r["text"]) for r in results])
            results = [r for _, r in sorted(zip(scores, results), key=lambda x: x[0], reverse=True)]
        return results[:k]
