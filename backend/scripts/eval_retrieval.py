"""Retrieval evaluation on the silver set: v1 baseline vs v2 and its ablations.

Usage (from backend/):  uv run python scripts/eval_retrieval.py [--limit 200]
Writes eval/reports/retrieval-<timestamp>.json (per-question ranks) and .md (summary).

Each silver question was written from one chunk (the strict label). Many agencies copy
the same regulation text, so chunks whose embeddings are almost identical to the label
(cosine >= DUP_COSINE) also count as correct in the lenient metric.

Systems:
  v1_tfidf_doc    the original v1 retriever, unmodified: TF-IDF over whole documents.
                  It cannot point to a passage, so it is scored on documents only.
  tfidf_chunk     the same TF-IDF settings over v2's chunks (isolates the method).
  bm25 / dense    one signal only.
  hybrid          BM25 + dense with RRF fusion, no reranking.
  hybrid_rerank   the full v2 retriever (what the agent uses).
"""

import argparse
import datetime as dt
import json
import statistics
import sys
import time
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from app.config import BACKEND_DIR, settings
from app.evaluation.metrics import (
    bootstrap_ci,
    fmt_ci,
    hit_at,
    paired_diff_ci,
    rank_of,
    reciprocal_rank,
)
from app.evaluation.silver import SilverItem
from app.retrieval import HybridRetriever

sys.path.insert(0, str(BACKEND_DIR))
from eval.baseline_v1.retriever import Retriever as V1Retriever  # noqa: E402

DUP_COSINE = 0.95
DEPTH = 10
AGENT_K = 4  # passages the agent reads per search (agent.PASSAGES_PER_QUERY)
V2_SYSTEMS = {
    "bm25": dict(use_bm25=True, use_dense=False, rerank=False),
    "dense": dict(use_bm25=False, use_dense=True, rerank=False),
    "hybrid": dict(use_bm25=True, use_dense=True, rerank=False),
    "hybrid_rerank": dict(use_bm25=True, use_dense=True, rerank=True),
}


def source_group(doc_id: str) -> str:
    if doc_id.startswith("cfr-"):
        return "agency regulations"
    if doc_id.startswith("statute"):
        return "statute"
    return "DOJ FOIA Guide"


def overlap_bucket(x: float) -> str:
    return "low (<0.4)" if x < 0.4 else "high (>=0.7)" if x >= 0.7 else "mid"


def near_duplicates(retriever: HybridRetriever, idx: int) -> set[str]:
    vec = retriever.dense.reconstruct(idx).reshape(1, -1)
    sims, ids = retriever.dense.search(vec, 20)
    return {
        retriever.chunks[i].chunk_id
        for s, i in zip(sims[0], ids[0], strict=True)
        if s >= DUP_COSINE
    }


def unique_docs(chunk_ids: list[str]) -> list[str]:
    seen: list[str] = []
    for cid in chunk_ids:
        doc = cid.split("#")[0]
        if doc not in seen:
            seen.append(doc)
    return seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    items_path = BACKEND_DIR / "eval" / "data" / "silver_items.jsonl"
    with items_path.open(encoding="utf-8") as f:
        items = [SilverItem.model_validate_json(line) for line in f if line.strip()]
    items = items[: args.limit] if args.limit else items
    print(f"{len(items)} silver questions")

    retriever = HybridRetriever(settings.index_dir, settings.embed_model, settings.rerank_model)
    position = {c.chunk_id: i for i, c in enumerate(retriever.chunks)}
    lenient = {
        it.item_id: near_duplicates(retriever, position[it.chunk_id]) | {it.chunk_id}
        for it in items
    }

    v1 = V1Retriever(str(settings.corpus_dir / "guidance"))
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform([c.embedding_text() for c in retriever.chunks])

    rows = []
    started = time.perf_counter()
    for n, it in enumerate(items, 1):
        row = {
            "item_id": it.item_id,
            "doc_id": it.doc_id,
            "chunk_id": it.chunk_id,
            "group": source_group(it.doc_id),
            "overlap": it.lexical_overlap,
            "n_duplicates": len(lenient[it.item_id]) - 1,
            "ranked": {},
            "latency_ms": {},
        }

        t = time.perf_counter()
        v1_docs = [r["doc_id"].rsplit(".", 1)[0] for r in v1.search(it.question, k=DEPTH)]
        row["latency_ms"]["v1_tfidf_doc"] = 1000 * (time.perf_counter() - t)
        row["ranked"]["v1_tfidf_doc"] = v1_docs

        t = time.perf_counter()
        sims = linear_kernel(tfidf.transform([it.question]), tfidf_matrix).ravel()
        top = np.argsort(-sims)[:DEPTH]
        row["latency_ms"]["tfidf_chunk"] = 1000 * (time.perf_counter() - t)
        row["ranked"]["tfidf_chunk"] = [retriever.chunks[i].chunk_id for i in top]

        for name, flags in V2_SYSTEMS.items():
            t = time.perf_counter()
            hits = retriever.search(it.question, k=DEPTH, **flags)
            row["latency_ms"][name] = 1000 * (time.perf_counter() - t)
            row["ranked"][name] = [h.chunk.chunk_id for h in hits]
        rows.append(row)
        if n % 50 == 0 or n == len(items):
            rate = (time.perf_counter() - started) / n
            print(
                f"{n}/{len(items)} {rate:.2f}s/question eta={(len(items) - n) * rate / 60:.0f}min",
                flush=True,
            )

    systems = ["v1_tfidf_doc", "tfidf_chunk", *V2_SYSTEMS]
    scores: dict[str, dict[str, list[float]]] = {s: defaultdict(list) for s in systems}
    for row in rows:
        strict, loose = {row["chunk_id"]}, lenient[row["item_id"]]
        for s in systems:
            ranked = row["ranked"][s]
            docs = ranked if s == "v1_tfidf_doc" else unique_docs(ranked)
            d_rank = rank_of({row["doc_id"]}, docs)
            scores[s]["doc_hit@1"].append(hit_at(d_rank, 1))
            scores[s]["doc_hit@5"].append(hit_at(d_rank, 5))
            if s == "v1_tfidf_doc":
                continue
            r_strict, r_loose = rank_of(strict, ranked), rank_of(loose, ranked)
            scores[s]["recall@1"].append(hit_at(r_loose, 1))
            scores[s][f"recall@{AGENT_K}"].append(hit_at(r_loose, AGENT_K))
            scores[s]["recall@10"].append(hit_at(r_loose, 10))
            scores[s][f"strict_recall@{AGENT_K}"].append(hit_at(r_strict, AGENT_K))
            scores[s]["mrr@10"].append(reciprocal_rank(r_loose, 10))
            row.setdefault("rank_lenient", {})[s] = r_loose

    report = render(rows, systems, scores)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = BACKEND_DIR / "eval" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"retrieval-{stamp}.json").write_text(
        json.dumps(
            {
                "settings": {
                    "dup_cosine": DUP_COSINE,
                    "agent_k": AGENT_K,
                    "embed": settings.embed_model,
                    "rerank": settings.rerank_model,
                },
                "rows": rows,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    (out / f"retrieval-{stamp}.md").write_text(report, encoding="utf-8")
    print(report)


def _cell(sc: dict[str, list[float]], metric: str) -> str:
    return fmt_ci(*bootstrap_ci(sc[metric])) if sc.get(metric) else "n/a"


def render(rows, systems, scores) -> str:
    k = AGENT_K
    n = len(rows)
    lines = [
        f"# Retrieval evaluation ({n} silver questions)",
        "",
        f"Lenient = label chunk or a near-identical copy (cosine >= {DUP_COSINE}); "
        f"{sum(r['n_duplicates'] > 0 for r in rows)} of {n} labels have such copies. "
        "95% bootstrap intervals in brackets.",
        "",
        f"| System | Recall@1 | Recall@{k} (agent reads {k}) | Recall@10 | Strict recall@{k} | MRR@10 | Document hit@5 | Median latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in systems:
        sc = scores[s]
        lat = statistics.median(r["latency_ms"][s] for r in rows)
        mrr = fmt_ci(*bootstrap_ci(sc["mrr@10"]), pct=False) if sc.get("mrr@10") else "n/a"
        lines.append(
            f"| {s} | {_cell(sc, 'recall@1')} | {_cell(sc, f'recall@{k}')} | "
            f"{_cell(sc, 'recall@10')} | {_cell(sc, f'strict_recall@{k}')} | {mrr} | "
            f"{_cell(sc, 'doc_hit@5')} | {lat:.0f} ms |"
        )

    lines += ["", "## Paired differences (same questions)", ""]
    pairs = [
        ("hybrid_rerank", "v1_tfidf_doc", "doc_hit@5"),
        ("hybrid_rerank", "tfidf_chunk", f"recall@{k}"),
        ("hybrid_rerank", "bm25", f"recall@{k}"),
        ("hybrid_rerank", "dense", f"recall@{k}"),
        ("hybrid_rerank", "hybrid", f"recall@{k}"),
    ]
    for a, b, m in pairs:
        d, lo, hi = paired_diff_ci(scores[a][m], scores[b][m])
        verdict = "better" if lo > 0 else "worse" if hi < 0 else "no significant difference"
        lines.append(
            f"- {a} vs {b}, {m}: {100 * d:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}] ({verdict})"
        )

    for title, key in (
        ("By source", "group"),
        ("By word overlap between question and passage", "bucket"),
    ):
        lines += [
            "",
            f"## Recall@{k} {title.lower()}",
            "",
            "| Group | n | " + " | ".join(s for s in systems if s != "v1_tfidf_doc") + " |",
            "|---|---|" + "---|" * (len(systems) - 1),
        ]
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[r["group"] if key == "group" else overlap_bucket(r["overlap"])].append(i)
        for g, idx in sorted(groups.items()):
            vals = [
                f"{100 * np.mean([scores[s][f'recall@{k}'][i] for i in idx]):.1f}%"
                for s in systems
                if s != "v1_tfidf_doc"
            ]
            lines.append(f"| {g} | {len(idx)} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
