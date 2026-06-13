from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.core.config import get_settings
from app.core.llm import get_chat_model
from app.db.sql import SQLiteLookup
from app.retrieval.hybrid import HybridRetriever, RetrievedContext


class AgentState(TypedDict, total=False):
    question: str
    metadata_filters: dict[str, Any]
    plan: dict[str, Any]
    contexts: list[RetrievedContext]
    sql_rows: list[dict[str, Any]]
    web_result: str
    answer: str


def plan_query(state: AgentState) -> AgentState:
    question = state["question"]
    lowered = question.lower()
    needs_sql = any(term in lowered for term in ["metric", "kpi", "department", "owner", "project"])
    needs_web = any(term in lowered for term in ["latest", "current", "today", "recent web"])
    state["plan"] = {"retrieve_documents": True, "sql_lookup": needs_sql, "web_search": needs_web}
    return state


def call_tools(state: AgentState) -> AgentState:
    question = state["question"]
    filters = state.get("metadata_filters") or {}
    retriever = HybridRetriever()
    state["contexts"] = retriever.retrieve(question, metadata_filters=filters)

    if state.get("plan", {}).get("sql_lookup"):
        try:
            state["sql_rows"] = SQLiteLookup().lookup("projects", keyword=question[:60], limit=5)
        except Exception:
            state["sql_rows"] = []
    else:
        state["sql_rows"] = []

    if state.get("plan", {}).get("web_search"):
        state["web_result"] = "Web search is configured as a replaceable production tool. Add a search API key for live use."
    else:
        state["web_result"] = ""
    return state


def _format_contexts(contexts: list[RetrievedContext]) -> str:
    if not contexts:
        return "No retrieved context passed the similarity threshold."
    blocks = []
    for index, context in enumerate(contexts, start=1):
        source = context.metadata.get("file_name") or context.metadata.get("source", "unknown")
        blocks.append(f"[{index}] {source} score={context.score}\n{context.content}")
    return "\n\n".join(blocks)


def synthesize_answer(state: AgentState) -> AgentState:
    settings = get_settings()
    contexts = state.get("contexts", [])
    if not contexts:
        state["answer"] = (
            "I could not find enough relevant internal context above the similarity threshold. "
            "Try rephrasing the question, uploading more documents, or lowering the threshold."
        )
        return state

    context_text = _format_contexts(contexts)
    sql_text = "\n".join(str(row) for row in state.get("sql_rows", [])) or "No SQL rows used."
    web_text = state.get("web_result") or "No web result used."

    if not settings.openai_api_key:
        citations = ", ".join(
            f"[{i}] {ctx.metadata.get('file_name', 'source')}" for i, ctx in enumerate(contexts, start=1)
        )
        state["answer"] = (
            "OpenAI API key is not configured, so this deterministic fallback is returned. "
            f"Relevant sources found: {citations}. "
            "Set OPENAI_API_KEY to enable full natural-language answer synthesis."
        )
        return state

    prompt = f"""
You are an enterprise RAG assistant. Answer using only the provided evidence.
If the evidence is insufficient, say what is missing.
Always include source citations like [1], [2].

Question:
{state['question']}

Document evidence:
{context_text}

SQL evidence:
{sql_text}

Web evidence:
{web_text}
""".strip()
    response = get_chat_model().invoke(prompt)
    state["answer"] = str(response.content)
    return state


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_query)
    graph.add_node("tools", call_tools)
    graph.add_node("synthesize", synthesize_answer)
    graph.set_entry_point("plan")
    graph.add_edge("plan", "tools")
    graph.add_edge("tools", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


async def run_agent(question: str, metadata_filters: dict[str, Any] | None = None) -> AgentState:
    app = build_graph()
    result = await app.ainvoke({"question": question, "metadata_filters": metadata_filters or {}})
    return result
