from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import settings
from src.database import get_engine
from src.sql_engine.schema_mapper import schema_documentation

logger = logging.getLogger(__name__)

FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|pragma|vacuum)\b",
    re.IGNORECASE,
)


@dataclass
class SQLResult:
    question: str
    query: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    error: str | None = None
    attempts: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "query": self.query,
            "columns": self.columns,
            "rows": self.rows,
            "confidence": self.confidence,
            "error": self.error,
            "attempts": self.attempts,
        }

    def formatted(self) -> str:
        if self.error:
            return f"SQL query failed: {self.error}"
        if not self.rows:
            return "The query completed successfully but returned no rows."
        return json.dumps(self.rows, indent=2, default=str)


class TextToSQLEngine:
    def __init__(self, engine: Engine | None = None, llm: Callable[[str], str] | None = None):
        self.engine = engine or get_engine()
        self.llm = llm

    def _heuristic_query(self, question: str) -> tuple[str, float]:
        normalized = question.lower().strip()
        department = self._extract_department(normalized)
        where = f" WHERE lower(department) = lower('{department}')" if department else ""

        if "candidate" in normalized:
            if any(word in normalized for word in ("count", "how many", "number")):
                return "SELECT COUNT(*) AS candidate_count FROM candidates", 0.95
            if "status" in normalized or "pipeline" in normalized:
                return "SELECT status, COUNT(*) AS candidate_count FROM candidates GROUP BY status ORDER BY candidate_count DESC", 0.9
            return "SELECT id, name, desired_role, experience_years, status, applied_date FROM candidates ORDER BY applied_date DESC", 0.78

        if "position" in normalized or "opening" in normalized or "salary range" in normalized:
            if any(word in normalized for word in ("count", "how many", "number")):
                return f"SELECT COUNT(*) AS position_count FROM positions{where}", 0.9
            return f"SELECT title, department, salary_min, salary_max, requirements FROM positions{where} ORDER BY salary_max DESC", 0.82

        if "average" in normalized and "salary" in normalized:
            group = " GROUP BY department ORDER BY average_salary DESC" if "department" in normalized and not department else ""
            fields = "department, " if group else ""
            return f"SELECT {fields}ROUND(AVG(salary), 2) AS average_salary FROM employees{where}{group}", 0.94
        if any(word in normalized for word in ("count", "how many", "number")) and "employee" in normalized:
            if "department" in normalized and not department:
                return "SELECT department, COUNT(*) AS employee_count FROM employees GROUP BY department ORDER BY employee_count DESC", 0.92
            return f"SELECT COUNT(*) AS employee_count FROM employees{where}", 0.94
        if "highest" in normalized and "salary" in normalized:
            return f"SELECT name, role, department, salary FROM employees{where} ORDER BY salary DESC LIMIT 1", 0.9
        if "lowest" in normalized and "salary" in normalized:
            return f"SELECT name, role, department, salary FROM employees{where} ORDER BY salary ASC LIMIT 1", 0.9
        if "employee" in normalized or "staff" in normalized or department:
            return f"SELECT id, name, role, department, salary, skills, location, hire_date FROM employees{where} ORDER BY name", 0.76

        return "SELECT department, COUNT(*) AS employee_count, ROUND(AVG(salary), 2) AS average_salary FROM employees GROUP BY department ORDER BY employee_count DESC", 0.5

    def _extract_department(self, question: str) -> str | None:
        with self.engine.connect() as connection:
            departments = connection.execute(text("SELECT DISTINCT department FROM employees")).scalars().all()
        return next((department for department in departments if department.lower() in question), None)

    def _llm_query(self, question: str, error: str | None = None) -> str:
        if not self.llm:
            return ""
        correction = f"\nThe previous query failed with: {error}" if error else ""
        prompt = (
            "Generate one read-only SQLite SELECT query. Return SQL only, without markdown.\n"
            f"{schema_documentation(self.engine)}\nQuestion: {question}{correction}"
        )
        return self._clean_sql(self.llm(prompt))

    @staticmethod
    def _clean_sql(value: str) -> str:
        value = value.strip().replace("```sql", "").replace("```", "").strip()
        match = re.search(r"\b(?:SELECT|WITH)\b[\s\S]*", value, re.IGNORECASE)
        return match.group(0).strip().rstrip(";") if match else value.rstrip(";")

    @staticmethod
    def validate_query(query: str) -> None:
        cleaned = query.strip()
        if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
            raise ValueError("Only SELECT and WITH queries are allowed.")
        if FORBIDDEN_SQL.search(cleaned) or ";" in cleaned:
            raise ValueError("Potentially unsafe SQL was rejected.")

    def execute(self, question: str) -> SQLResult:
        query, confidence = self._heuristic_query(question)
        if self.llm:
            query = self._llm_query(question) or query
            confidence = 0.85

        last_error: str | None = None
        last_attempt = 1
        attempts = max(1, settings.sql_max_retries + 1)
        for attempt in range(1, attempts + 1):
            last_attempt = attempt
            try:
                self.validate_query(query)
                limited_query = f"SELECT * FROM ({query}) AS generated_query LIMIT {settings.sql_max_rows}"
                with self.engine.connect() as connection:
                    result = connection.execute(text(limited_query))
                    rows = [dict(row._mapping) for row in result]
                    columns = list(result.keys())
                logger.info("Executed read-only SQL: %s", query)
                return SQLResult(question, query, columns, rows, confidence, attempts=attempt)
            except Exception as exc:
                last_error = str(exc)
                logger.warning("SQL attempt %s failed: %s", attempt, last_error)
                if not self.llm or attempt == attempts:
                    break
                query = self._llm_query(question, last_error) or query

        return SQLResult(question, query, confidence=confidence, error=last_error, attempts=last_attempt)
