"""Experiment: does the reranker do better when it sees the document title and section?

Usage (from backend/):  uv run python scripts/exp_rerank.py [--n 400]
The retrieval evaluation found reranking LOWERS recall@4 (53.6% -> 50.6%), most on agency
regulations, where the agency's name is only in the title. The reranker was given
chunk.text, while search uses chunk.embedding_text() (title | section + text).

Same candidate pools for every variant, so the comparison is paired:
  hybrid          RRF order, no reranking
  rerank_text     rerank all 50 candidates on the passage text (current behaviour)
  rerank_header   rerank all 50 candidates on title | section + text
  rerank_header20 rerank only the top 20 of the hybrid order, on title | section + text
"""

import argparse
import random
import time
from collections import defaultdict

import numpy as np

from app.config import BACKEND_DIR, settings
from app.evaluation.metrics import bootstrap_ci, fmt_ci, hit_at, paired_diff_ci, rank_of
from app.evaluation.silver import SilverItem
from app.retrieval import HybridRetriever

K = 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()

    with (BACKEND_DIR / "eval" / "data" / "silver_items.jsonl").open(encoding="utf-8") as f:
        items = [SilverItem.model_validate_json(line) for line in f if line.strip()]
    items = random.Random(42).sample(items, min(args.n, len(items)))

    r = HybridRetriever(settings.index_dir, settings.embed_model, settings.rerank_model)
    hits: dict[str, list[float]] = defaultdict(list)
    groups: list[str] = []
    started = time.perf_counter()
    for i, it in enumerate(items, 1):
        pool = r.search(it.question, k=50, candidates=50, rerank=False)
        ids = [p.chunk.chunk_id for p in pool]
        text_s = r.reranker.predict([(it.question, p.chunk.text) for p in pool])
        head_s = r.reranker.predict([(it.question, p.chunk.embedding_text()) for p in pool])
        top20 = sorted(range(min(20, len(pool))), key=lambda j: -head_s[j])
        rankings = {
            "hybrid": ids,
            "rerank_text": [ids[j] for j in np.argsort(-text_s)],
            "rerank_header": [ids[j] for j in np.argsort(-head_s)],
            "rerank_header20": [ids[j] for j in top20] + ids[20:],
        }
        for name, ranked in rankings.items():
            hits[name].append(hit_at(rank_of({it.chunk_id}, ranked), K))
        groups.append("agency regulations" if it.doc_id.startswith("cfr-") else "other")
        if i % 50 == 0:
            print(
                f"{i}/{len(items)} {(time.perf_counter() - started) / i:.1f}s/question", flush=True
            )

    print(f"\n# Reranker input experiment ({len(items)} silver questions, strict recall@{K})\n")
    print("| Variant | All | Agency regulations | Other |")
    print("|---|---|---|---|")
    for name, h in hits.items():
        by = {g: [x for x, gg in zip(h, groups, strict=True) if gg == g] for g in set(groups)}
        print(
            f"| {name} | {fmt_ci(*bootstrap_ci(h))} | "
            f"{100 * np.mean(by['agency regulations']):.1f}% (n={len(by['agency regulations'])}) | "
            f"{100 * np.mean(by['other']):.1f}% |"
        )
    print()
    for a, b in [
        ("rerank_header", "rerank_text"),
        ("rerank_header", "hybrid"),
        ("rerank_header20", "hybrid"),
        ("rerank_text", "hybrid"),
    ]:
        d, lo, hi = paired_diff_ci(hits[a], hits[b])
        print(f"- {a} vs {b}: {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]")


if __name__ == "__main__":
    main()
