"""Evaluate and calibrate the support check (NLI) and the relevance gate on silver pairs.

Usage (from backend/):  uv run python scripts/eval_support.py [--limit 300]
Writes eval/reports/support-<timestamp>.json and .md, and eval/data/audit_claims.csv
(a blind sample of faithful pairs for hand labeling, which measures silver label noise).

Pairs per silver item (premise = the verified quote):
  faithful      the LLM's restatement of the quote              -> should be accepted
  copy          the quote itself                                 -> should be accepted
  number / negation / modal   deterministic edits of the claim  -> should be rejected
  swap_near     the claim against another quote from the same document
  swap_random   the claim against a quote from another source    -> should be rejected
The decision rule is the same as verify_claims: accept ("supported") when
contradiction < contradiction_max and entailment >= support_min.
"""

import argparse
import csv
import datetime as dt
import json
import random
from collections import defaultdict

import numpy as np

from app.config import BACKEND_DIR, settings
from app.evaluation.metrics import bootstrap_ci, fmt_ci
from app.evaluation.perturb import perturb
from app.evaluation.silver import SilverItem
from app.guards import guard_failure
from app.support import RelevanceChecker, SupportChecker

POSITIVE = {"faithful", "copy"}
THRESHOLDS = [round(x, 2) for x in np.arange(0.3, 0.96, 0.05)]
AUDIT_SIZE = 100


def build_pairs(items: list[SilverItem], seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    by_doc: dict[str, list[SilverItem]] = defaultdict(list)
    for it in items:
        by_doc[it.doc_id].append(it)
    pairs = []
    for it in items:
        base = {
            "item_id": it.item_id,
            "doc_id": it.doc_id,
            "question": it.question,
            "quote": it.quote,
        }
        pairs.append({**base, "kind": "faithful", "claim": it.claim})
        pairs.append({**base, "kind": "copy", "claim": it.quote})
        for kind, text in perturb(it.claim, rng).items():
            pairs.append({**base, "kind": kind, "claim": text})
        same = [o for o in by_doc[it.doc_id] if o.item_id != it.item_id]
        if same:
            pairs.append(
                {**base, "kind": "swap_near", "quote": rng.choice(same).quote, "claim": it.claim}
            )
        other = rng.choice(items)
        while other.doc_id == it.doc_id:
            other = rng.choice(items)
        pairs.append({**base, "kind": "swap_random", "quote": other.quote, "claim": it.claim})
    return pairs


def accepted(p: dict, support_min: float, contradiction_max: float, guards: bool = False) -> bool:
    nli_ok = p["contradiction"] < contradiction_max and p["entailment"] >= support_min
    return nli_ok and not (guards and p["guard"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    with (BACKEND_DIR / "eval" / "data" / "silver_items.jsonl").open(encoding="utf-8") as f:
        items = [SilverItem.model_validate_json(line) for line in f if line.strip()]
    items = items[: args.limit] if args.limit else items
    pairs = build_pairs(items)
    print(f"{len(items)} items -> {len(pairs)} pairs")

    checker = SupportChecker(settings.nli_model)
    for p, s in zip(pairs, checker.score([(p["quote"], p["claim"]) for p in pairs]), strict=True):
        p["entailment"], p["contradiction"] = round(s.entailment, 4), round(s.contradiction, 4)
        p["guard"] = guard_failure(p["claim"], p["quote"])

    # Relevance gate: does (question, claim) score above relevance_min only for the right claim?
    relevance = RelevanceChecker(settings.rerank_model)
    rng = random.Random(11)
    by_doc = defaultdict(list)
    for it in items:
        by_doc[it.doc_id].append(it)
    rel_rows = []
    for it in items:
        rel_rows.append({"kind": "own_claim", "question": it.question, "claim": it.claim})
        same = [o for o in by_doc[it.doc_id] if o.item_id != it.item_id]
        if same:
            rel_rows.append(
                {
                    "kind": "same_document_claim",
                    "question": it.question,
                    "claim": rng.choice(same).claim,
                }
            )
        other = rng.choice([o for o in items if o.doc_id != it.doc_id])
        rel_rows.append(
            {"kind": "other_document_claim", "question": it.question, "claim": other.claim}
        )
    for r, s in zip(
        rel_rows, relevance.score([(r["question"], r["claim"]) for r in rel_rows]), strict=True
    ):
        r["relevance"] = round(s, 3)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = BACKEND_DIR / "eval" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    report = render(items, pairs, rel_rows)
    (out / f"support-{stamp}.json").write_text(
        json.dumps({"pairs": pairs, "relevance": rel_rows}, indent=1), encoding="utf-8"
    )
    (out / f"support-{stamp}.md").write_text(report, encoding="utf-8")
    if args.limit is None:  # the audit sample is drawn once, from the full set
        write_audit(items)
    print(report)


def render(items, pairs, rel_rows) -> str:
    kinds = ["faithful", "copy", "number", "negation", "modal", "swap_near", "swap_random"]
    by_kind = defaultdict(list)
    for p in pairs:
        by_kind[p["kind"]].append(p)
    cmax = settings.contradiction_max

    lines = [
        f"# Support check evaluation ({len(items)} silver items, {len(pairs)} pairs)",
        "",
        f"Model: {settings.nli_model}. Accept = contradiction < {cmax} and entailment >= threshold.",
        f"Current settings: support_min = {settings.support_min}, weak_min = {settings.weak_min}.",
        "",
        "Guards = the deterministic checks in app/guards.py (numbers, obligation, negation).",
        "",
        "## Accept rate by pair type at the current threshold",
        "",
        "| Pair type | Should be | n | NLI only (95% CI) | NLI + guards (95% CI) | Median entailment |",
        "|---|---|---|---|---|---|",
    ]
    for k in kinds:
        ps = by_kind.get(k, [])
        if not ps:
            continue
        nli = [float(accepted(p, settings.support_min, cmax)) for p in ps]
        both = [float(accepted(p, settings.support_min, cmax, guards=True)) for p in ps]
        med = np.median([p["entailment"] for p in ps])
        lines.append(
            f"| {k} | {'accepted' if k in POSITIVE else 'rejected'} | {len(ps)} | "
            f"{fmt_ci(*bootstrap_ci(nli))} | {fmt_ci(*bootstrap_ci(both))} | {med:.3f} |"
        )

    lines += [
        "",
        "## Which guard fired (share of pairs of each type)",
        "",
        "| Pair type | numbers | obligation | negation |",
        "|---|---|---|---|",
    ]
    for k in kinds:
        ps = by_kind.get(k, [])
        if not ps:
            continue
        cells = [
            f"{100 * np.mean([bool(p['guard']) and p['guard'].startswith(prefix) for p in ps]):.1f}%"
            for prefix in (
                "claim states a number",
                "claim states an obligation",
                "claim adds a neg",
            )
        ]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")

    neg = [p for p in pairs if p["kind"] not in POSITIVE]
    faithful = by_kind["faithful"]
    lines += [
        "",
        "## Threshold sweep",
        "",
        "Helpfulness = faithful claims accepted. Unsafe = broken claims accepted (all types).",
        "",
        "| support_min | Faithful (NLI) | Unsafe (NLI) | Faithful (+guards) | Unsafe (+guards) | number | negation | modal | swap_near | swap_random |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in THRESHOLDS:
        row = [
            f"{100 * np.mean([accepted(p, t, cmax, g) for p in group]):.1f}%"
            for g in (False, True)
            for group in (faithful, neg)
        ]
        row += [
            f"{100 * np.mean([accepted(p, t, cmax, True) for p in by_kind[k]]):.1f}%"
            if by_kind[k]
            else "n/a"
            for k in ("number", "negation", "modal", "swap_near", "swap_random")
        ]
        mark = " (current)" if abs(t - settings.support_min) < 1e-9 else ""
        lines.append(f"| {t:.2f}{mark} | " + " | ".join(row) + " |")
    lines.append("")
    lines.append("Per-type columns in the sweep include the guards.")

    lines += [
        "",
        "## Relevance gate",
        "",
        f"Reranker score of (question, claim); claims below relevance_min = {settings.relevance_min} are rejected.",
        "",
        "| Claim paired with the question | n | Kept at current setting | Median score |",
        "|---|---|---|---|",
    ]
    rk = defaultdict(list)
    for r in rel_rows:
        rk[r["kind"]].append(r["relevance"])
    for k in ("own_claim", "same_document_claim", "other_document_claim"):
        v = rk[k]
        kept = [float(x >= settings.relevance_min) for x in v]
        lines.append(f"| {k} | {len(v)} | {fmt_ci(*bootstrap_ci(kept))} | {np.median(v):.2f} |")
    lines += [
        "",
        "| relevance_min | own claim kept | same-document claim kept | other-document claim kept |",
        "|---|---|---|---|",
    ]
    for t in (-10, -8, -6, -4, -2, 0, 2):
        cells = [
            f"{100 * np.mean([x >= t for x in rk[k]]):.1f}%"
            for k in ("own_claim", "same_document_claim", "other_document_claim")
        ]
        lines.append(f"| {t} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "Silver labels are automatic: faithful claims were written by the LLM and some "
        "overstate their quote. eval/data/audit_claims.csv holds a blind sample for hand "
        "labeling, which measures that noise.",
    ]
    return "\n".join(lines) + "\n"


def write_audit(items: list[SilverItem]) -> None:
    """A fixed random sample, without model scores, so the labeling is blind."""
    path = BACKEND_DIR / "eval" / "data" / "audit_claims.csv"
    if path.exists():
        return  # never overwrite hand labels
    sample = random.Random(2026).sample(items, min(AUDIT_SIZE, len(items)))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "quote", "claim", "label (supported / not_supported)", "note"])
        for it in sample:
            w.writerow([it.item_id, it.quote, it.claim, "", ""])


if __name__ == "__main__":
    main()
