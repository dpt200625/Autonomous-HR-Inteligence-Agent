from __future__ import annotations

from typing import Any

from src.rag.retriever import ChromaRetriever


def search_hr_policies(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    if not query.strip():
        return []
    return ChromaRetriever().retrieve(query, top_k=top_k, mode="hybrid", rerank=True)
