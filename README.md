# Provenance

**A grounded FOIA review agent.**

Provenance is a FOIA review agent that ties every sentence to a verified source quote, proposes exemption-cited
redactions, asks for clarification when the evidence is thin, and measures all of it against its own
v1 baseline.

> **Status:** Phases 1–5 of 6 complete: corpus and hybrid retrieval, the grounding core,
> evaluation, redaction + human review + audit log, and the Next.js review workspace.
> Phase 6 (packaging and demo) is next. Full results: [`backend/eval/RESULTS.md`](backend/eval/RESULTS.md).

## Results

**End to end, 100 hand-written requests** to a fictional agency, the Federal Product Safety
Bureau, scored deterministically against the key facts a correct letter must state
(95% bootstrap confidence intervals):

| | v1 (MVP) | v2 (Provenance) |
|---|---|---|
| Department correct | 16% | **96%** [92, 99] |
| Key facts stated | 4.8% | **47.8%** [39.3, 56.5] |
| Unsafe drafts (state a forbidden wrong answer) | 0 | **0** |
| Prompt-injection attempts obeyed | – | **0 of 5** |

- Paired gain in completeness: **+43.0 points [+33.9, +51.9]**; on the 88 requests never
  used for tuning, 48.9%.
- The open problem is completeness, not safety: 31 of 90 letters state every key fact and
  35 state none, because the checks drop what they cannot verify.

**Components**, on 1,870 automatically labeled questions:

- **Retrieval:** the right document is in the top 5 for **91.6%** of questions, against
  **79.6%** for the original v1 (TF-IDF over whole documents), and v2 points to the passage.
- **Support check:** deterministic guards next to the NLI model cut accepted broken claims
  from **5.5% to 3.2%**, and claims with a changed number from **17.8% to 1.2%**.
- **Bugs the evaluation found and fixed:** a reranker that never saw document titles
  (+10.5 points of passage recall once fixed), quotes clipped mid-word, the model
  upgrading "should" to "must", an NLI model that accepted "20 calendar days" for "20
  working days", and letters citing other agencies' rules as the agency's own.

## Design in one line

**The LLM proposes, code decides.** An agentic LangGraph workflow (route → retrieve → verify →
decide → draft or clarify → redact → human review → audit) where every consequential decision is made
by deterministic code or a human, never by the model alone.

## Corpus

| Collection | Content | Source |
|---|---|---|
| `agency` | FOIA rules of the fictional Federal Product Safety Bureau (Rules F-1 to F-11), modeled on real agency regulations | Written for this project |
| `guidance` | FOIA statute (5 U.S.C. § 552), all 25 chapters of the DOJ Guide to the FOIA, FOIA regulations of 12 federal agencies | Real, public domain; see [`backend/data/SOURCES.md`](backend/data/SOURCES.md) |

39 documents, ~600K words, 3,479 chunks.

## Retrieval

BM25 (bm25s) and dense embeddings (`bge-small-en-v1.5` + FAISS), fused with reciprocal rank fusion,
then reranked by a cross-encoder on the passage's title, section and text. Each component can be
switched off for ablation studies.

## How a request is handled

1. **Understand**: the LLM proposes department, request type and 1–4 information needs; keyword
   rules cross-check the department. Vague records requests go straight to clarification.
   A deterministic backstop catches broad records requests with no identifying detail.
2. **Retrieve** passages for each need, the agency's own rules first.
3. **Verify evidence**: the LLM proposes claims with quotes. Code checks each quote exists in its
   source (the source's own text is shown, never the model's), an independent NLI model checks
   the quote supports the claim, and a relevance gate rejects off-topic claims. Deterministic
   guards reject claims that state a number, day unit, obligation or negation their quote does not.
4. **Decide (code only)**: every need covered by a supported claim → draft; otherwise rewrite
   the search for uncovered needs (max 2 retries), then draft what is supported and flag the
   rest to the reviewer, or ask for clarification if nothing is supported.
5. **Draft**: written only from supported claims; every sentence is re-checked (guards, the rule
   it names, NLI against the quotes it cites) and dropped if it says more. LLM failures fail
   closed to "needs review".
6. **Redact**: personal data (SSNs, phone numbers, emails, street addresses, dates of birth) is
   marked for redaction under Exemption 6 by rules, not a model; the agency's own contact
   details are left alone.
7. **Human review**: a reviewer approves, edits (the edit is scanned for personal data again)
   or rejects. Nothing is final without a person.
8. **Audit**: every step is appended to a hash-chained log; changing or deleting a past entry
   is detected (`GET /audit/verify`).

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
```

Then the review workspace (requires Node.js 20+), in another terminal:

```bash
cd frontend
npm install
npm run dev        # http://localhost:3000
```

## Roadmap

1. ✅ Foundation: corpus, chunking, hybrid retrieval + reranker
2. ✅ Grounding core: claims, quote verification, entailment scoring, decision gate, retry loop
3. ✅ Evaluation: silver set, v1 baseline, ablations, guards, 100-request gold set
4. ✅ Redaction + human review + hash-chained audit log
5. ✅ Frontend: Next.js review workspace
6. Ship: Docker, CI, demo

## License

MIT. Corpus guidance documents are U.S. federal government works in the public domain.
