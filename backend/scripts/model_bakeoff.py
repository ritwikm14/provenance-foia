"""Compare local models on the real claim-extraction task before choosing one.

Usage (from backend/):  uv run python scripts/model_bakeoff.py qwen3.5:9b qwen3:8b [--think]
Writes eval/reports/bakeoff-<timestamp>.json.
"""

import argparse
import datetime as dt
import json
from collections import Counter

from pydantic import BaseModel

from app.config import BACKEND_DIR, settings
from app.evidence import passage_index, propose_claims, verify_quote
from app.llm import LLMError, OllamaClient
from app.models import InformationNeed
from app.retrieval import HybridRetriever

QUESTIONS = [
    "Can a news media requester get a reduction or waiver of FOIA fees?",
    "How many working days does an agency have to respond to a FOIA request?",
    "When can an agency withhold information from personnel or medical files?",
    "What fees does the Department of Energy charge for searching for records?",
    "How long does a requester have to file an administrative appeal?",
    "When is a requester entitled to expedited processing?",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    ap.add_argument("-k", type=int, default=5, help="passages per question")
    args = ap.parse_args()

    retriever = HybridRetriever(settings.index_dir, settings.embed_model, settings.rerank_model)
    contexts = [(q, retriever.search(q, k=args.k)) for q in QUESTIONS]

    report = {"run_at": dt.datetime.now().isoformat(timespec="seconds"), "models": {}}
    for model in args.models:
        llm = OllamaClient(model=model, think=args.think)
        llm.structured("Reply with JSON.", 'Return {"ok": true}.', Ping)  # load model into VRAM
        statuses: Counter = Counter()
        rows = []
        for question, passages in contexts:
            needs = [InformationNeed(id="N1", question=question)]
            try:
                proposals, call = propose_claims(llm, needs, passages)
            except LLMError as exc:
                statuses["llm_error"] += 1
                rows.append({"question": question, "error": str(exc)})
                continue
            claims = []
            for c in proposals.claims:
                idx = passage_index(c.passage_id, len(passages))
                if idx is None:
                    statuses["bad_passage_id"] += 1
                    claims.append({**c.model_dump(), "status": "bad_passage_id"})
                    continue
                match = verify_quote(c.quote, passages[idx].chunk.text)
                statuses[match.status] += 1
                claims.append({**c.model_dump(), "status": match.status, "score": match.score})
            rows.append(
                {
                    "question": question,
                    "latency_ms": call.latency_ms,
                    "tokens_per_s": round(call.completion_tokens / (call.latency_ms / 1000), 1),
                    "attempts": call.attempts,
                    "claims": claims,
                }
            )
            print(
                f"{model:<14} {call.latency_ms / 1000:6.1f}s  {len(claims)} claims  {question[:60]}"
            )

        total = sum(v for k, v in statuses.items() if k != "llm_error")
        ok = statuses["exact"] + statuses["near"]
        timed = [r for r in rows if "latency_ms" in r]
        summary = {
            "think": args.think,
            "claims": total,
            "quote_verified_rate": round(ok / total, 3) if total else 0.0,
            "exact_rate": round(statuses["exact"] / total, 3) if total else 0.0,
            "statuses": dict(statuses),
            "avg_latency_s": round(sum(r["latency_ms"] for r in timed) / len(timed) / 1000, 1)
            if timed
            else None,
            "avg_tokens_per_s": round(sum(r["tokens_per_s"] for r in timed) / len(timed), 1)
            if timed
            else None,
        }
        report["models"][model] = {"summary": summary, "rows": rows}
        print(f"\n{model}: {json.dumps(summary)}\n")

    out_dir = BACKEND_DIR / "eval" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"bakeoff-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report: {out}")


class Ping(BaseModel):
    ok: bool


if __name__ == "__main__":
    main()
