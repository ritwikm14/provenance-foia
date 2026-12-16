"""Score the hand-labeled audit sample against the automatic labels and the support check.

Usage (from backend/):  uv run python scripts/score_audit.py
Reads eval/data/audit_claims.csv (labels: supported / not_supported) and the latest
eval/reports/support-*.json (NLI scores and guard results for the same faithful pairs).

Reports:
  silver label noise   share of "faithful" claims a human says the quote does NOT support
  check vs human       how often the support check (NLI + guards) agrees with the human,
                       and its precision / recall for "supported"
"""

import csv
import json

from app.config import BACKEND_DIR, settings
from app.evaluation.metrics import bootstrap_ci, fmt_ci


def main() -> None:
    path = BACKEND_DIR / "eval" / "data" / "audit_claims.csv"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    label_col = next(c for c in rows[0] if c.startswith("label"))
    labeled = [r for r in rows if r[label_col].strip().lower() in ("supported", "not_supported")]
    if not labeled:
        print(f"No labels yet in {path}: fill the '{label_col}' column first.")
        return

    reports = sorted((BACKEND_DIR / "eval" / "reports").glob("support-*.json"))
    pairs = json.loads(reports[-1].read_text(encoding="utf-8"))["pairs"]
    scored = {p["item_id"]: p for p in pairs if p["kind"] == "faithful"}

    human = [r[label_col].strip().lower() == "supported" for r in labeled]
    system = []
    for r in labeled:
        p = scored[r["item_id"]]
        nli_ok = (
            p["contradiction"] < settings.contradiction_max
            and p["entailment"] >= settings.support_min
        )
        system.append(nli_ok and not p.get("guard"))

    n = len(labeled)
    noise = [0.0 if h else 1.0 for h in human]
    agree = [float(h == s) for h, s in zip(human, system, strict=True)]
    tp = sum(h and s for h, s in zip(human, system, strict=True))
    precision = tp / max(1, sum(system))
    recall = tp / max(1, sum(human))
    print(f"# Audit of silver 'faithful' claims ({n} hand-labeled, report {reports[-1].name})\n")
    print(f"- Silver label noise (human says not supported): {fmt_ci(*bootstrap_ci(noise))}")
    print(f"- Support check agrees with the human: {fmt_ci(*bootstrap_ci(agree))}")
    print(
        f"- Precision of 'supported' (accepted claims that are truly supported): {100 * precision:.1f}%"
    )
    print(
        f"- Recall of 'supported' (truly supported claims that are accepted): {100 * recall:.1f}%"
    )
    unsafe = [r for r, h, s in zip(labeled, human, system, strict=True) if s and not h]
    print(f"\nAccepted although the human says unsupported ({len(unsafe)}):")
    for r in unsafe:
        print(f"- {r['item_id']}: {r['claim']}  [{r.get('note', '')}]")


if __name__ == "__main__":
    main()
