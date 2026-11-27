import argparse
import json
from pathlib import Path

from rag.answer import generate
from rag.search import DEFAULT_INDEX, Models, Search, build


def main():
    parser = argparse.ArgumentParser(description="Ask questions about Python file and archive APIs")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("index")
    ingest.add_argument("--strategy", choices=["section", "fixed"], default="section")
    for command in ("search", "ask"):
        sub = commands.add_parser(command)
        sub.add_argument("question")
        sub.add_argument("--mode", choices=["bm25", "vector", "hybrid", "reranked"], default="reranked")
        sub.add_argument("--index", type=Path, default=DEFAULT_INDEX)
        sub.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    models = Models()
    if args.command == "index":
        build(Path("indexes") / (args.strategy + ".sqlite"), args.strategy, models)
        return
    if args.k < 1:
        parser.error("k must be positive")
    engine = Search(args.index, models)
    try:
        hits = engine.search(args.question, args.mode, args.k)
        result = hits if args.command == "search" else generate(args.question, hits)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    finally:
        engine.db.close()


if __name__ == "__main__":
    main()
