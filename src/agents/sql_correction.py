from __future__ import annotations


def correction_prompt(question: str, failed_query: str, error: str) -> str:
    return (
        "Generate a corrected, read-only SQLite SELECT query only. "
        f"Question: {question}\nFailed query: {failed_query}\nSQLite error: {error}"
    )
