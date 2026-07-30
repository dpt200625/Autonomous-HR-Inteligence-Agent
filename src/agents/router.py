from __future__ import annotations

import logging
import re
from collections.abc import Callable

from src.agents.prompts import ROUTER_PROMPT

logger = logging.getLogger(__name__)

VALID_ROUTES = {"RAG_ROUTE", "SQL_ROUTE", "HYBRID_ROUTE"}
POLICY_TERMS = {
    "policy", "policies", "leave", "pto", "benefit", "benefits", "conduct", "remote work",
    "guideline", "rule", "eligible", "eligibility", "confidentiality", "wellness",
    "onboarding", "offboarding", "performance review", "learning", "development",
}
DATA_TERMS = {
    "employee", "employees", "candidate", "candidates", "position", "positions",
    "opening", "openings", "salary", "department", "departments", "database",
    "count", "how many", "average", "highest", "lowest", "list", "who", "staff",
}


def _contains_any(question: str, terms: set[str]) -> bool:
    return any(re.search(rf"\b{re.escape(term)}\b", question) for term in terms)


def route_query(question: str, classifier: Callable[[str], str] | None = None) -> str:
    normalized = question.lower().strip()
    if not normalized:
        return "RAG_ROUTE"

    if classifier:
        try:
            route = classifier(f"{ROUTER_PROMPT}\nQuestion: {question}").strip().upper()
            if route in VALID_ROUTES:
                logger.info("Router selected %s using classifier", route)
                return route
        except Exception as exc:
            logger.warning("Classifier routing failed; using heuristics: %s", exc)

    policy_match = _contains_any(normalized, POLICY_TERMS)
    data_match = _contains_any(normalized, DATA_TERMS)
    route = "HYBRID_ROUTE" if policy_match and data_match else "SQL_ROUTE" if data_match else "RAG_ROUTE"
    logger.info("Router selected %s", route)
    return route
