from __future__ import annotations

from typing import Any

import httpx
from langchain_core.tools import tool

from app.db.sql import SQLiteLookup
from app.retrieval.hybrid import HybridRetriever


@tool
def document_retrieval_tool(query: str) -> str:
    """Search internal documents using hybrid retrieval."""
    retriever = HybridRetriever()
    contexts = retriever.retrieve(query)
    if not contexts:
        return "No internal document contexts passed the similarity threshold."
    blocks = []
    for index, context in enumerate(contexts, start=1):
        source = context.metadata.get("file_name") or context.metadata.get("source", "unknown")
        blocks.append(f"[{index}] source={source} score={context.score}\n{context.content}")
    return "\n\n".join(blocks)


@tool
def sql_lookup_tool(table: str, keyword: str) -> str:
    """Look up structured enterprise records in SQLite. Allowed tables: departments, projects, metrics."""
    rows = SQLiteLookup().lookup(table=table, keyword=keyword)
    if not rows:
        return "No matching SQL records found."
    return "\n".join(str(row) for row in rows)


@tool
def web_search_tool(query: str) -> str:
    """Lightweight web-search placeholder. Replace this with a production search API key if needed."""
    try:
        response = httpx.get("https://api.duckduckgo.com/", params={"q": query, "format": "json"}, timeout=5)
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        abstract = data.get("AbstractText") or data.get("Heading")
        return abstract or "No web summary found."
    except Exception as exc:
        return f"Web search unavailable: {exc}"
