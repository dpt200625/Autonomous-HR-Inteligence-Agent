# Component API

## Agent

`src.agents.graph.HRAgent.ask(question)` returns the completed LangGraph state with the selected route, retrieved documents, SQL query/results, final answer, sources, and any recoverable error.

## Router

`src.agents.router.route_query(question)` returns `RAG_ROUTE`, `SQL_ROUTE`, or `HYBRID_ROUTE`. It supports an optional classifier callback and uses deterministic heuristics as a fallback.

## RAG tool

`src.tools.rag_tool.search_hr_policies(query, top_k=5)` returns ranked policy chunks and metadata.

## SQL tool

`src.tools.sql_tool.query_hr_database(natural_language_query)` returns the generated read-only query, columns, rows, confidence, attempts, and error state.
