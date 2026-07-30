from __future__ import annotations

from typing import Any

from sqlalchemy import inspect

from src.database import get_engine


def extract_schema(engine=None) -> dict[str, Any]:
    inspector = inspect(engine or get_engine())
    schema: dict[str, Any] = {}
    for table_name in inspector.get_table_names():
        schema[table_name] = {
            "columns": [
                {
                    "name": column["name"],
                    "type": str(column["type"]),
                    "nullable": bool(column.get("nullable", True)),
                    "primary_key": bool(column.get("primary_key", False)),
                }
                for column in inspector.get_columns(table_name)
            ],
            "foreign_keys": inspector.get_foreign_keys(table_name),
        }
    return schema


def schema_documentation(engine=None) -> str:
    lines = ["SQLite schema:"]
    for table_name, details in extract_schema(engine).items():
        columns = ", ".join(f"{column['name']} {column['type']}" for column in details["columns"])
        lines.append(f"- {table_name}({columns})")
    return "\n".join(lines)
