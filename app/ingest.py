import os, json, pickle
from pathlib import Path
import faiss
import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

DATA_DIR = Path("data")
INDEX_DIR = Path("index")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_docs():
    docs = []
    for p in DATA_DIR.rglob("*"):
        if p.suffix.lower() == ".pdf":
            reader = PdfReader(str(p))
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"source": p.name, "page": i + 1, "text": text})
        elif p.suffix.lower() in {".txt", ".md"}:
            docs.append({"source": p.name, "page": 1, "text": p.read_text(encoding="utf-8", errors="ignore")})
    return docs

def build_index(chunk_size=500, chunk_overlap=80):
    INDEX_DIR.mkdir(exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for d in load_docs():
        for idx, c in enumerate(splitter.split_text(d["text"])):
            chunks.append({"id": f"{d['source']}_p{d['page']}_c{idx}", "source": d["source"], "page": d["page"], "text": c})
    if not chunks:
        raise ValueError("No documents found in data/. Add a .pdf, .txt, or .md file first.")

    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([c["text"] for c in chunks], normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    faiss.write_index(index, str(INDEX_DIR / "faiss.index"))
    with open(INDEX_DIR / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    print(f"Indexed {len(chunks)} chunks into {INDEX_DIR}/")

if __name__ == "__main__":
    build_index()
