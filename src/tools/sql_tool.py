from __future__ import annotations

from typing import Any

from src.sql_engine.text_to_sql import TextToSQLEngine


def query_hr_database(natural_language_query: str) -> dict[str, Any]:
    return TextToSQLEngine().execute(natural_language_query).as_dict()
