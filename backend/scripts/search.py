"""Search the corpus from the command line.

Usage (from backend/):  uv run python scripts/search.py "fee waiver for news media" [-k 5] [--no-rerank]
"""

import argparse

from app.config import settings
from app.retrieval import HybridRetriever


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    retriever = HybridRetriever(
        settings.index_dir,
        settings.embed_model,
        None if args.no_rerank else settings.rerank_model,
    )
    for query in args.query:
        print(f"\n=== {query}")
        for i, r in enumerate(retriever.search(query, k=args.k), start=1):
            c = r.chunk
            pages = f" p.{c.page_start}" if c.page_start else ""
            print(
                f"{i}. [{r.score:6.2f}] {c.doc_id}{pages}  "
                f"(bm25 #{r.bm25_rank or '-'}, dense #{r.dense_rank or '-'})"
            )
            print(f"   {c.section[:70]}" if c.section else "", end="")
            print(f"\n   {c.text[:160]}...")


if __name__ == "__main__":
    main()
