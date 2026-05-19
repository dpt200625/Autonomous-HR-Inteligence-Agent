from __future__ import annotations

import argparse

from src.rag.ingestion import ingest_hr_policies, report_collection_status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest HR policy documents into ChromaDB or report collection status."
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check ChromaDB health and policy collection status without ingesting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.status:
        report_collection_status()
        return

    inserted = ingest_hr_policies()
    print(
        f"Finished ingestion: {inserted} policy chunks indexed into ChromaDB."
    )


if __name__ == "__main__":
    main()
