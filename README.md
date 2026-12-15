# Provenance

**A grounded FOIA review agent.**

Provenance is a FOIA review agent that ties every sentence to a verified source quote, proposes exemption-cited
redactions, asks for clarification when the evidence is thin, and measures all of it against its own
v1 baseline.

> **Status:** Phase 1 of 6 (corpus + hybrid retrieval) is complete. See the roadmap below.

## Design in one line

**The LLM proposes, code decides.** An agentic LangGraph workflow (route → retrieve → verify →
decide → draft or clarify → redact → human review → audit) where every consequential decision is made
by deterministic code or a human, never by the model alone.

## Corpus

| Collection | Content | Source |
|---|---|---|
| `guidance` | FOIA statute (5 U.S.C. § 552), all 25 chapters of the DOJ Guide to the FOIA, FOIA regulations of 12 federal agencies | Real, public domain; see [`backend/data/SOURCES.md`](backend/data/SOURCES.md) |
| `letters` | Prior agency response letters | Synthetic (planned) |
| `records` | Agency records with planted PII for redaction evaluation | Synthetic (planned) |

Currently 38 documents, ~600K words, 3,459 chunks.

## Retrieval

BM25 (bm25s) and dense embeddings (`bge-small-en-v1.5` + FAISS), fused with reciprocal rank fusion,
then reranked by a cross-encoder. Each component can be switched off for ablation studies.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
cd backend
uv sync
uv run python scripts/download_corpus.py   # fetch + convert the public-domain guidance
uv run python scripts/ingest.py            # chunk + build BM25/FAISS indexes (~8 min on CPU)
uv run python scripts/search.py "Can a news reporter get a fee waiver?"
uv run pytest
```

## Roadmap

1. ✅ Foundation: corpus, chunking, hybrid retrieval + reranker
2. Grounding core: claims, quote verification, entailment scoring, decision gate, retry loop
3. Evaluation harness: gold + silver test sets, v1 baseline, ablations
4. Redaction + human review + hash-chained audit log
5. Frontend: Next.js review workspace with evidence graph
6. Ship: README results, demo

## License

MIT. Corpus guidance documents are U.S. federal government works in the public domain.
