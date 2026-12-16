# Provenance

**A grounded FOIA review agent.**

Provenance is a FOIA review agent that ties every sentence to a verified source quote, proposes exemption-cited
redactions, asks for clarification when the evidence is thin, and measures all of it against its own
v1 baseline.

> **Status:** Phases 1–2 of 6 complete: corpus, hybrid retrieval, and the grounding core
> (verified claims, decision gate, retry loop, verified drafting, API). Phase 3 (evaluation)
> in progress; first results in [`backend/eval/RESULTS.md`](backend/eval/RESULTS.md).

## Results so far

Measured on 1,870 automatically labeled questions (95% confidence intervals in the
[full results](backend/eval/RESULTS.md)):

- **Retrieval:** the right document is in the top 5 for **91.6%** of questions, against
  **79.6%** for the original v1 (TF-IDF over whole documents), and v2 points to the passage.
- **Support check:** deterministic guards next to the NLI model cut accepted broken claims
  from **5.5% to 3.2%**, and claims with a changed number from **17.8% to 1.2%**.
- **Bugs the evaluation found and fixed:** a reranker that never saw document titles
  (+10.5 points of passage recall once fixed), quotes clipped mid-word, and the model
  upgrading "should" to "must".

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
then reranked by a cross-encoder on the passage's title, section and text. Each component can be
switched off for ablation studies.

## How a request is handled

1. **Understand**: the LLM proposes department, request type and 1–4 information needs; keyword
   rules cross-check the department. Vague records requests go straight to clarification.
2. **Retrieve** passages for each need.
3. **Verify evidence**: the LLM proposes claims with quotes. Code checks each quote exists in its
   source (the source's own text is shown, never the model's), an independent NLI model checks
   the quote supports the claim, and a relevance gate rejects off-topic claims.
4. **Decide (code only)**: every need covered by a supported claim → draft; otherwise rewrite
   the search for uncovered needs (max 2 retries), then ask for clarification. Deterministic
   guards reject claims that state a number, obligation or negation their quote does not.
5. **Draft**: written only from supported claims; every sentence is re-checked against the
   quotes it cites and dropped if it says more. LLM failures fail closed to "needs review".

The local model (`qwen3.5:9b` via Ollama) and the NLI model were chosen by measurement:
see `scripts/model_bakeoff.py` and the Phase 2 commit messages.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
cd backend
uv sync
uv run python scripts/download_corpus.py   # fetch + convert the public-domain guidance
uv run python scripts/ingest.py            # chunk + build BM25/FAISS indexes (~8 min on CPU)
uv run python scripts/search.py "Can a news reporter get a fee waiver?"
uv run pytest

# the agent needs Ollama running with the model pulled
ollama pull qwen3.5:9b
uv run uvicorn app.main:app --port 8000
# POST http://localhost:8000/requests  {"text": "Can I get my FOIA fees waived as a reporter?"}
```

## Roadmap

1. ✅ Foundation: corpus, chunking, hybrid retrieval + reranker
2. ✅ Grounding core: claims, quote verification, entailment scoring, decision gate, retry loop
3. 🔄 Evaluation harness: silver test set, v1 baseline, ablations and guards done; hand audit
   and gold end-to-end set next
4. Redaction + human review + hash-chained audit log
5. Frontend: Next.js review workspace with evidence graph
6. Ship: README results, demo

## License

MIT. Corpus guidance documents are U.S. federal government works in the public domain.
