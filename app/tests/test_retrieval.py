from langchain_core.documents import Document
from app.retrieval.hybrid import metadata_matches, min_max_normalize
from app.ingestion.loaders import chunk_documents


def test_metadata_matches_exact_value():
    assert metadata_matches({"department": "strategy"}, {"department": "strategy"}) is True
    assert metadata_matches({"department": "security"}, {"department": "strategy"}) is False


def test_min_max_normalize_handles_equal_scores():
    assert min_max_normalize([2.0, 2.0, 2.0]) == [1.0, 1.0, 1.0]


def test_chunk_documents_adds_chunk_id():
    docs = [Document(page_content="hello world " * 200, metadata={"source": "test"})]
    chunks = chunk_documents(docs, chunk_size=100, chunk_overlap=10)
    assert chunks
    assert "chunk_id" in chunks[0].metadata
