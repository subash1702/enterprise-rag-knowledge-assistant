from __future__ import annotations

import json
import pickle
from pathlib import Path

from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi

from app.core.config import get_settings
from app.core.llm import get_embeddings
from app.ingestion.loaders import chunk_documents, load_documents
from app.retrieval.tokenization import tokenize


def build_index(raw_docs_dir: Path | None = None, index_dir: Path | None = None) -> dict[str, int]:
    settings = get_settings()
    raw_dir = raw_docs_dir or settings.raw_docs_path
    target_dir = index_dir or settings.index_path
    target_dir.mkdir(parents=True, exist_ok=True)

    documents = load_documents(raw_dir)
    chunks = chunk_documents(documents)
    if not chunks:
        raise ValueError(f"No supported documents found in {raw_dir}")

    vector_store = FAISS.from_documents(chunks, get_embeddings())
    vector_store.save_local(str(target_dir / "faiss"))

    tokenized_corpus = [tokenize(doc.page_content) for doc in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    with (target_dir / "bm25.pkl").open("wb") as handle:
        pickle.dump({"bm25": bm25, "documents": chunks}, handle)

    manifest = {"documents": len(documents), "chunks": len(chunks)}
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = build_index()
    print(f"Indexed {result['documents']} documents into {result['chunks']} chunks")
