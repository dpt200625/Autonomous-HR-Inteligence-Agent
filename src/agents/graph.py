from __future__ import annotations

import logging
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.router import route_query
from src.config import settings
from src.sql_engine.text_to_sql import TextToSQLEngine
from src.tools.rag_tool import search_hr_policies

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    question: str
    route: str
    rag_results: list[dict[str, Any]]
    sql_query: str
    sql_results: list[dict[str, Any]]
    final_answer: str
    sources: list[str]
    error: str
    rag_error: str
    sql_error: str
    iteration: int


def route_node(state: AgentState) -> AgentState:
    return {"route": route_query(state["question"]), "iteration": 0}


def rag_node(state: AgentState) -> AgentState:
    try:
        return {"rag_results": search_hr_policies(state["question"], settings.rag_top_k)}
    except Exception as exc:
        logger.exception("Policy retrieval failed")
        message = f"Policy retrieval failed: {exc}"
        return {"rag_results": [], "rag_error": message, "error": message}


def sql_node(state: AgentState) -> AgentState:
    result = TextToSQLEngine().execute(state["question"])
    update: AgentState = {
        "sql_query": result.query,
        "sql_results": result.rows,
        "iteration": result.attempts,
    }
    if result.error:
        update["sql_error"] = result.error
        update["error"] = result.error
    return update


def _policy_answer(results: list[dict[str, Any]]) -> tuple[str, list[str]]:
    if not results:
        return "I could not find a matching HR policy document.", []
    excerpts: list[str] = []
    sources: list[str] = []
    for item in results[:3]:
        metadata = item.get("metadatas") or {}
        title = metadata.get("title") or metadata.get("source") or "HR policy"
        document = str(item.get("documents") or "").strip()
        if document:
            excerpts.append(document[:500].strip())
        if title not in sources:
            sources.append(str(title))
    answer = " ".join(excerpts)
    return (answer or "Matching policies were found, but they contained no readable text."), sources


def generator_node(state: AgentState) -> AgentState:
    policy_answer, sources = _policy_answer(state.get("rag_results", []))
    sql_rows = state.get("sql_results", [])
    route = state.get("route", "RAG_ROUTE")

    if route == "SQL_ROUTE":
        answer = _format_sql_answer(sql_rows, state.get("sql_error"))
    elif route == "HYBRID_ROUTE":
        answer = f"Policy guidance: {policy_answer}\n\nCurrent HR data: {_format_sql_answer(sql_rows, state.get('sql_error'))}"
    else:
        answer = policy_answer

    if state.get("rag_error"):
        answer = f"{answer}\n\nNote: {state['rag_error']}"
    return {"final_answer": answer, "sources": sources}


def _format_sql_answer(rows: list[dict[str, Any]], error: str | None) -> str:
    if error:
        return f"I could not complete the database query: {error}"
    if not rows:
        return "The database query returned no matching records."
    if len(rows) == 1:
        return ", ".join(f"{key.replace('_', ' ').title()}: {value}" for key, value in rows[0].items())
    preview = rows[:10]
    columns = list(preview[0])
    lines = [
        "| " + " | ".join(column.replace("_", " ").title() for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |" for row in preview)
    suffix = f"\nShowing 10 of {len(rows)} rows." if len(rows) > 10 else ""
    return "\n".join(lines) + suffix


def _route_edge(state: AgentState) -> str:
    return state["route"]


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("route", route_node)
    graph.add_node("rag", rag_node)
    graph.add_node("sql", sql_node)
    graph.add_node("generate", generator_node)
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        _route_edge,
        {"RAG_ROUTE": "rag", "SQL_ROUTE": "sql", "HYBRID_ROUTE": "rag"},
    )
    graph.add_conditional_edges(
        "rag",
        lambda state: "sql" if state.get("route") == "HYBRID_ROUTE" else "generate",
        {"sql": "sql", "generate": "generate"},
    )
    graph.add_edge("sql", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


class HRAgent:
    def __init__(self):
        self.graph = build_graph()

    def ask(self, question: str) -> AgentState:
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        return self.graph.invoke({"question": question})
