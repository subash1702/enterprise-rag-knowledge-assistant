from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.llm import get_embeddings
from app.retrieval.tokenization import tokenize


@dataclass
class RetrievedContext:
    content: str
    metadata: dict[str, Any]
    score: float
    dense_score: float
    sparse_score: float


def metadata_matches(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if expected in (None, ""):
            continue
        actual = metadata.get(key)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif str(actual).lower() != str(expected).lower():
            return False
    return True


def min_max_normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    minimum = min(scores)
    maximum = max(scores)
    if math.isclose(minimum, maximum):
        return [1.0 for _ in scores]
    return [(score - minimum) / (maximum - minimum) for score in scores]


class HybridRetriever:
    """Combines dense FAISS retrieval with BM25 sparse retrieval and lexical re-ranking."""

    def __init__(self, index_dir: Path | None = None):
        settings = get_settings()
        self.index_dir = index_dir or settings.index_path
        self.faiss_dir = self.index_dir / "faiss"
        self.bm25_path = self.index_dir / "bm25.pkl"
        self.vector_store: FAISS | None = None
        self.bm25 = None
        self.documents: list[Document] = []
        self._load()

    def _load(self) -> None:
        if self.faiss_dir.exists():
            self.vector_store = FAISS.load_local(
                str(self.faiss_dir),
                get_embeddings(),
                allow_dangerous_deserialization=True,
            )
        if self.bm25_path.exists():
            with self.bm25_path.open("rb") as handle:
                payload = pickle.load(handle)
            self.bm25 = payload["bm25"]
            self.documents = payload["documents"]

    @property
    def ready(self) -> bool:
        return self.vector_store is not None and self.bm25 is not None and bool(self.documents)

    def retrieve(
        self,
        query: str,
        metadata_filters: dict[str, Any] | None = None,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
    ) -> list[RetrievedContext]:
        settings = get_settings()
        top_k = top_k or settings.top_k
        rerank_top_k = rerank_top_k or settings.rerank_top_k
        if not self.ready:
            return []

        dense_hits = self.vector_store.similarity_search_with_score(query, k=max(top_k * 3, 10))
        dense_candidates: dict[str, tuple[Document, float]] = {}
        for doc, distance in dense_hits:
            if metadata_matches(doc.metadata, metadata_filters):
                chunk_id = str(doc.metadata.get("chunk_id", doc.page_content[:50]))
                dense_candidates[chunk_id] = (doc, 1.0 / (1.0 + float(distance)))

        query_tokens = tokenize(query)
        sparse_scores = self.bm25.get_scores(query_tokens)
        sparse_pairs = sorted(enumerate(sparse_scores), key=lambda item: item[1], reverse=True)[: max(top_k * 3, 10)]
        sparse_candidates: dict[str, tuple[Document, float]] = {}
        for index, score in sparse_pairs:
            doc = self.documents[index]
            if metadata_matches(doc.metadata, metadata_filters):
                chunk_id = str(doc.metadata.get("chunk_id", doc.page_content[:50]))
                sparse_candidates[chunk_id] = (doc, float(score))

        candidate_ids = list({*dense_candidates.keys(), *sparse_candidates.keys()})
        dense_raw = [dense_candidates.get(chunk_id, (None, 0.0))[1] for chunk_id in candidate_ids]
        sparse_raw = [sparse_candidates.get(chunk_id, (None, 0.0))[1] for chunk_id in candidate_ids]
        dense_norm = dict(zip(candidate_ids, min_max_normalize(dense_raw)))
        sparse_norm = dict(zip(candidate_ids, min_max_normalize(sparse_raw)))

        query_set = set(query_tokens)
        scored: list[RetrievedContext] = []
        for chunk_id in candidate_ids:
            doc = dense_candidates.get(chunk_id, sparse_candidates.get(chunk_id))[0]
            doc_tokens = set(tokenize(doc.page_content))
            lexical_overlap = len(query_set & doc_tokens) / max(len(query_set), 1)
            dense_score = dense_norm.get(chunk_id, 0.0)
            sparse_score = sparse_norm.get(chunk_id, 0.0)
            hybrid_score = (0.55 * dense_score) + (0.35 * sparse_score) + (0.10 * lexical_overlap)
            scored.append(
                RetrievedContext(
                    content=doc.page_content,
                    metadata=doc.metadata,
                    score=round(hybrid_score, 4),
                    dense_score=round(dense_score, 4),
                    sparse_score=round(sparse_score, 4),
                )
            )

        scored.sort(key=lambda context: context.score, reverse=True)
        return [context for context in scored[:rerank_top_k] if context.score >= settings.similarity_threshold]
