from __future__ import annotations

import argparse
import json
import logging

from src.agents.graph import HRAgent
from src.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous HR Intelligence Agent CLI")
    parser.add_argument("question", nargs="*", help="HR question to answer")
    parser.add_argument("--json", action="store_true", help="Print the complete agent state as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, settings.app_log_level.upper(), logging.INFO))
    question = " ".join(args.question).strip() or input("HR question: ").strip()
    result = HRAgent().ask(question)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(result["final_answer"])
        print(f"\nRoute: {result['route']}")
