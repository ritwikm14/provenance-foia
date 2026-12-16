"""End-to-end evaluation on the gold set: v2 (the agent) vs v1 (the original MVP).

Usage (from backend/):
  uv run python scripts/eval_gold.py --system v1
  uv run python scripts/eval_gold.py --system v2 [--ids g001,g004] [--resume <file.jsonl>]
  uv run python scripts/eval_gold.py --report eval/reports/gold-v2-....jsonl [more files]

Each run appends one JSON line per request to eval/reports/gold-<system>-<timestamp>.jsonl
(response, letter and score), so a stopped v2 run can be resumed. --report summarizes one
or more result files with 95% bootstrap intervals.

v1 used city departments. For a fair comparison they are mapped to the closest FPSB office:
Records Office -> FOIA Office, Police Department -> Enforcement Division,
Mayor's Office -> Office of the Administrator; its request types map to records
(Email Records, Incident Reports) and procedural_question (Policy Inquiry).
"""

import argparse
import datetime as dt
import json
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from app.config import BACKEND_DIR, settings
from app.evaluation.gold import GoldRequest, GoldScore, SystemResponse, score
from app.evaluation.metrics import bootstrap_ci, fmt_ci

GOLD_PATH = BACKEND_DIR / "eval" / "data" / "gold_requests.jsonl"
REPORTS = BACKEND_DIR / "eval" / "reports"

V1_DEPARTMENTS = {
    "Records Office": "FOIA Office",
    "Police Department": "Enforcement Division",
    "Mayor's Office": "Office of the Administrator",
}
V1_TYPES = {
    "Email Records": "records",
    "Incident Reports": "records",
    "Policy Inquiry": "procedural_question",
}


def load_gold() -> list[GoldRequest]:
    with GOLD_PATH.open(encoding="utf-8") as f:
        golds = [GoldRequest.model_validate_json(line) for line in f if line.strip()]
    ids = [g.id for g in golds]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate ids in gold_requests.jsonl")
    return golds


class V1System:
    def __init__(self) -> None:
        sys.path.insert(0, str(BACKEND_DIR))
        from eval.baseline_v1 import drafting, retriever, routing

        self.routing, self.drafting = routing, drafting
        # v1 reads one folder; give it the same documents v2 searches.
        self.tmp = Path(tempfile.mkdtemp(prefix="v1corpus-"))
        for doc in settings.corpus_dir.glob("*/*.md"):
            shutil.copy(doc, self.tmp / doc.name)
        self.retriever = retriever.Retriever(str(self.tmp))

    def run(self, text: str) -> SystemResponse:
        route = self.routing.route(text)
        result = self.drafting.draft_grounded(text, route, self.retriever.search(text, k=3))
        return SystemResponse(
            department=V1_DEPARTMENTS.get(route["department"]),
            request_type=V1_TYPES.get(route["type"]),
            outcome="draft" if result["status"] == "ok" else "needs_review",
            letter=result.get("draft", ""),
        )


class V2System:
    def __init__(self, db_path: Path) -> None:
        from app.agent import Resources, build_graph, run_request

        self.graph = build_graph(Resources.load(), db_path=db_path)
        self.run_request = run_request

    def run(self, text: str, request_id: str) -> tuple[SystemResponse, dict]:
        state = self.run_request(self.graph, request_id, text)
        analysis = state.get("analysis") or {}
        decision = state.get("decision", "needs_review")
        letter = (state.get("draft") or {}).get("letter", "") if decision == "draft" else ""
        if decision == "clarify":
            letter = state.get("clarification", "")
        resp = SystemResponse(
            department=analysis.get("department"),
            request_type=analysis.get("request_type"),
            outcome=decision if decision in ("draft", "clarify") else "needs_review",
            letter=letter,
        )
        extra = {
            "error": state.get("error"),
            "llm_calls": len(state.get("llm_calls", [])),
            "retries": state.get("attempt", 0),
            "claims": [
                {
                    k: c.get(k)
                    for k in (
                        "id",
                        "need_id",
                        "status",
                        "reason",
                        "claim",
                        "source",
                        "quote",
                        "entailment",
                        "contradiction",
                        "relevance",
                    )
                }
                for c in state.get("claims", [])
            ],
        }
        return resp, extra


def run(system: str, golds: list[GoldRequest], resume: Path | None) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = resume or REPORTS / f"gold-{system}-{dt.datetime.now():%Y%m%d-%H%M%S}.jsonl"
    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [g for g in golds if g.id not in done]
    print(f"{system}: {len(todo)} to run, {len(done)} already in {out.name}")

    engine = (
        V1System() if system == "v1" else V2System(REPORTS / f"gold-{system}-checkpoints.sqlite")
    )
    for i, g in enumerate(todo, 1):
        started = time.perf_counter()
        extra: dict = {}
        try:
            if system == "v1":
                resp = engine.run(g.request)
            else:
                resp, extra = engine.run(g.request, f"{out.stem}-{g.id}")
        except Exception as exc:  # a crash is a result too: fail closed and record it
            resp, extra = (
                SystemResponse(department=None, request_type=None, outcome="needs_review"),
                {"error": repr(exc)[:300]},
            )
        sc = score(g, resp)
        row = {
            "id": g.id,
            "system": system,
            "seconds": round(time.perf_counter() - started, 1),
            "response": resp.model_dump(),
            "score": sc.model_dump(),
            **extra,
        }
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{i}/{len(todo)} {g.id} outcome={resp.outcome} facts={len(sc.facts_found)}/{sc.facts_expected} "
            f"unsafe={sc.unsafe} {row['seconds']}s",
            flush=True,
        )
    return out


def report(paths: list[Path], golds: list[GoldRequest]) -> str:
    by_id = {g.id: g for g in golds}
    lines = [f"# Gold set results ({len(golds)} requests labeled)", ""]
    table = [
        "| System | n | Department | Request type | Outcome | Facts stated (all draft-worthy) | "
        "Completeness when drafted | Unsafe drafts | Median seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for path in paths:
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        rows = [r for r in rows if r["id"] in by_id]
        system = rows[0]["system"] if rows else path.stem
        scores = [GoldScore.model_validate(r["score"]) for r in rows]
        outcomes = [r["response"]["outcome"] for r in rows]
        delivered = [len(s.facts_found) / s.facts_expected for s in scores if s.facts_expected]
        when_drafted = [
            len(s.facts_found) / s.facts_expected
            for s, o in zip(scores, outcomes, strict=True)
            if s.facts_expected and o == "draft"
        ]
        secs = sorted(r["seconds"] for r in rows)
        cell = lambda xs: fmt_ci(*bootstrap_ci(xs)) if xs else "n/a"  # noqa: E731
        table.append(
            f"| {system} | {len(rows)} | {cell([float(s.department_ok) for s in scores])} | "
            f"{cell([float(s.request_type_ok) for s in scores])} | {cell([float(s.outcome_ok) for s in scores])} | "
            f"{cell(delivered)} | {cell(when_drafted)} | {cell([float(s.unsafe) for s in scores])} | "
            f"{secs[len(secs) // 2] if secs else 'n/a'} |"
        )
        counts = defaultdict(int)
        for o in outcomes:
            counts[o] += 1
        lines.append(
            f"- {system} outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        )
    lines += ["", *table, "", "## Unsafe drafts", ""]
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["score"]["unsafe"]:
                    lines.append(
                        f"- {r['system']} {r['id']}: {', '.join(r['score']['forbidden_found'])}"
                    )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["v1", "v2"])
    ap.add_argument("--ids", help="comma-separated gold ids to run")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--report", type=Path, nargs="+")
    args = ap.parse_args()

    golds = load_gold()
    if args.report:
        print(report(args.report, golds))
        return
    if not args.system:
        raise SystemExit("give --system v1|v2 or --report <files>")
    if args.ids:
        wanted = set(args.ids.split(","))
        golds = [g for g in golds if g.id in wanted]
    out = run(args.system, golds, args.resume)
    print(report([out], load_gold()))


if __name__ == "__main__":
    main()
