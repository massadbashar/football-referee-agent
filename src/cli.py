from __future__ import annotations

import argparse
import json

from src.config import get_settings
from src.ingestion.indexer import KnowledgeBaseIndexer


def main() -> None:
    parser = argparse.ArgumentParser(description="Football Referee Laws Assistant knowledge-base tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest = subparsers.add_parser("ingest", help="Index local IFAB PDF files")
    ingest.add_argument("--rebuild", action="store_true", help="Rebuild the collection from scratch")
    subparsers.add_parser("sync", help="Incrementally index new or changed local PDFs")
    subparsers.add_parser("status", help="Show knowledge-base status")
    args = parser.parse_args()

    indexer = KnowledgeBaseIndexer(get_settings())
    if args.command == "ingest":
        result = indexer.sync(rebuild=args.rebuild)
    elif args.command == "sync":
        result = indexer.sync(rebuild=False)
    else:
        result = indexer.status()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
