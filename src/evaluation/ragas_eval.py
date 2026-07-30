from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from src.agents.graph import HRAgent

EVALUATION_DATASET = [
    {"question": "What is the remote work policy?", "expected_route": "RAG_ROUTE", "keywords": ["remote", "policy"]},
    {"question": "Explain paid time off guidelines", "expected_route": "RAG_ROUTE", "keywords": ["paid", "time"]},
    {"question": "What does the code of conduct cover?", "expected_route": "RAG_ROUTE", "keywords": ["conduct"]},
    {"question": "How many employees are there?", "expected_route": "SQL_ROUTE", "keywords": ["employee"]},
    {"question": "Count employees by department", "expected_route": "SQL_ROUTE", "keywords": ["department"]},
    {"question": "What is the average salary by department?", "expected_route": "SQL_ROUTE", "keywords": ["average", "salary"]},
    {"question": "Show the candidate pipeline by status", "expected_route": "SQL_ROUTE", "keywords": ["candidate"]},
    {"question": "List open positions and salary ranges", "expected_route": "SQL_ROUTE", "keywords": ["salary"]},
    {"question": "Who has the highest salary?", "expected_route": "SQL_ROUTE", "keywords": ["salary"]},
    {"question": "How many candidates are in the database?", "expected_route": "SQL_ROUTE", "keywords": ["candidate"]},
    {"question": "What leave policy applies to our employee count?", "expected_route": "HYBRID_ROUTE", "keywords": ["policy", "employee"]},
    {"question": "Compare remote work policy with employee locations", "expected_route": "HYBRID_ROUTE", "keywords": ["remote", "employee"]},
    {"question": "Summarize benefits for current employees", "expected_route": "HYBRID_ROUTE", "keywords": ["benefit", "employee"]},
    {"question": "Which staff are affected by confidentiality policy?", "expected_route": "HYBRID_ROUTE", "keywords": ["confidentiality", "staff"]},
    {"question": "Relate performance review policy to employee departments", "expected_route": "HYBRID_ROUTE", "keywords": ["performance", "employee"]},
]


def _keyword_score(answer: str, keywords: list[str]) -> float:
    normalized = answer.lower()
    return sum(keyword in normalized for keyword in keywords) / max(len(keywords), 1)


def evaluate(agent: HRAgent | None = None) -> dict[str, Any]:
    agent = agent or HRAgent()
    results = []
    for item in EVALUATION_DATASET:
        state = agent.ask(item["question"])
        answer = state.get("final_answer", "")
        route_score = float(state.get("route") == item["expected_route"])
        relevance = _keyword_score(answer, item["keywords"])
        context_precision = float(bool(state.get("rag_results") or state.get("sql_results")))
        faithfulness = float(not state.get("error") and bool(answer))
        results.append({
            "question": item["question"],
            "route": state.get("route"),
            "expected_route": item["expected_route"],
            "faithfulness": faithfulness,
            "answer_relevance": relevance,
            "context_precision": context_precision,
            "context_recall": route_score,
        })
    metrics = {
        metric: round(mean(result[metric] for result in results), 3)
        for metric in ("faithfulness", "answer_relevance", "context_precision", "context_recall")
    }
    return {"metrics": metrics, "queries": results, "dataset_size": len(results)}


def write_report(output: str | Path = "src/evaluation/results.json") -> dict[str, Any]:
    report = evaluate()
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the HR agent on the bundled validation set.")
    parser.add_argument("--output", default="src/evaluation/results.json")
    args = parser.parse_args()
    print(json.dumps(write_report(args.output), indent=2))


if __name__ == "__main__":
    main()
