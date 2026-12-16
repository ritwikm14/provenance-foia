"""Generate silver evaluation items from the corpus with the local LLM.

Usage (from backend/):  uv run python scripts/make_silver.py --n 2000
Appends to eval/data/silver_items.jsonl and skips chunks already done, so it can be
stopped and resumed. Rejected drafts (unusable passage, quote not found) are logged to
eval/data/silver_rejected.jsonl so the rejection rate is reported too.
"""

import argparse
import json
import time

from app.config import BACKEND_DIR, settings
from app.evaluation.silver import (
    SILVER_SYSTEM,
    SilverDraft,
    SilverItem,
    build_silver_prompt,
    lexical_overlap,
    sample_chunks,
)
from app.evidence import verify_quote
from app.llm import LLMError, OllamaClient
from app.models import Chunk

DATA_DIR = BACKEND_DIR / "eval" / "data"
MAX_QUOTE_WORDS = 80


def load_done(path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["chunk_id"] for line in f if line.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000, help="chunks to sample")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new chunks")
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    items_path = DATA_DIR / "silver_items.jsonl"
    rejected_path = DATA_DIR / "silver_rejected.jsonl"

    with (settings.index_dir / "chunks.jsonl").open(encoding="utf-8") as f:
        chunks = [Chunk.model_validate_json(line) for line in f]
    sample = sample_chunks(chunks, args.n, seed=args.seed)
    done = load_done(items_path) | load_done(rejected_path)
    todo = [c for c in sample if c.chunk_id not in done]
    print(f"sampled {len(sample)}, already done {len(sample) - len(todo)}, remaining {len(todo)}")
    if args.limit is not None:
        todo = todo[: args.limit]

    llm = OllamaClient()
    started = time.perf_counter()
    kept = 0
    for i, chunk in enumerate(todo, 1):
        record: dict = {"chunk_id": chunk.chunk_id}
        try:
            draft, _ = llm.structured(SILVER_SYSTEM, build_silver_prompt(chunk), SilverDraft)
        except LLMError as exc:
            record["reason"] = f"llm_error: {exc}"[:300]
            draft = None
        if draft is not None and not draft.usable:
            record["reason"] = "unusable_passage"
        elif draft is not None:
            match = verify_quote(draft.quote, chunk.text)
            if not match.found:
                record.update(reason=f"quote_{match.status}", draft=draft.model_dump())
            elif len(match.source_text.split()) > MAX_QUOTE_WORDS:
                record.update(reason="quote_too_long", draft=draft.model_dump())
            else:
                item = SilverItem(
                    item_id=f"silver:{chunk.chunk_id}",
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    question=draft.question.strip(),
                    quote=match.source_text,
                    claim=draft.claim.strip(),
                    quote_match=match.status,
                    lexical_overlap=lexical_overlap(draft.question, chunk.text),
                    model=llm.model,
                )
                with items_path.open("a", encoding="utf-8") as f:
                    f.write(item.model_dump_json() + "\n")
                kept += 1
                record = {}
        if record:
            with rejected_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if i % 25 == 0 or i == len(todo):
            rate = (time.perf_counter() - started) / i
            print(
                f"{i}/{len(todo)} kept={kept} {rate:.1f}s/chunk eta={(len(todo) - i) * rate / 60:.0f}min",
                flush=True,
            )


if __name__ == "__main__":
    main()
