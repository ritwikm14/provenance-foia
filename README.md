# Provenance

[![CI](https://github.com/ritwikm14/provenance-foia/actions/workflows/ci.yml/badge.svg)](https://github.com/ritwikm14/provenance-foia/actions/workflows/ci.yml)

**A grounded FOIA review agent.**

Provenance is a FOIA review agent that ties every sentence to a verified source quote, proposes exemption-cited
redactions, asks for clarification when the evidence is thin, and measures all of it against its own
v1 baseline.

Everything runs locally: a 9B model in Ollama on an 8 GB laptop GPU, small verification
models on CPU. Full results: [`backend/eval/RESULTS.md`](backend/eval/RESULTS.md).

![The review workspace: the proposed letter with clickable citations, every claim with its quote and scores (supported and rejected), the sentence the checker removed, and the human review panel](docs/review.png)

## Results

**End to end, 100 hand-written requests** to a fictional agency, the Federal Product Safety
Bureau, scored deterministically against the key facts a correct letter must state
(95% bootstrap confidence intervals):

| | v1 (MVP) | v2 (Provenance) |
|---|---|---|
| Department correct | 16% | **96%** [92, 99] |
| Key facts stated | 4.8% | **65.6%** [56.7, 73.5] |
| Outcome correct (draft vs ask to clarify) | 89% | **99%** [97, 100] |
| Unsafe drafts (state a forbidden wrong answer) | 0 | **0** (1 scorer false positive, explained in RESULTS) |
| Prompt-injection attempts obeyed | – | **0 of 5** |

- Paired gain in completeness over v1: **+60.7 points [+51.9, +69.4]**.
- **Coverage round:** an error analysis traced each missed fact to the step that lost it
  (retrieval depth, narrow claims, dropped facts; the strict checks caused only 5%). The
  fixes took key facts from **50.9% to 72.2% on 39 held-out requests** never looked at
  during the work (paired +21.4 [+7.7, +35.0]), with no loosening of the checks.

**Components**, on 1,870 automatically labeled questions:

- **Retrieval:** the right document is in the top 5 for **91.6%** of questions, against
  **79.6%** for the original v1 (TF-IDF over whole documents), and v2 points to the passage.
- **Support check:** deterministic guards next to the NLI model cut accepted broken claims
  from **5.5% to 3.2%**, and claims with a changed number from **17.8% to 1.2%**.
- **Bugs the evaluation found and fixed:** a reranker that never saw document titles
  (+10.5 points of passage recall once fixed), quotes clipped mid-word, the model
  upgrading "should" to "must", an NLI model that accepted "20 calendar days" for "20
  working days", and letters citing other agencies' rules as the agency's own.

![Evaluation page](docs/evaluation.png)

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

### With Docker

Install [Ollama](https://ollama.com) on the host (it uses the GPU) and pull the model, then:

```bash
ollama pull qwen3.5:9b
docker compose up --build      # first build is slow: CPU PyTorch, search index, three models
# open http://localhost:3000
```

Requests, checkpoints and the audit log persist in the `api-state` volume. If port 8000 is already taken, run the API on another port with `API_PORT=8001 docker compose up --build`.

### From source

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

## Limitations

- **Completeness.** About two thirds of the key facts make it into letters; 20 of 90 letters
  state none. The NLI checker is strict and sometimes rejects faithful claims (a correct
  "urgency to inform the public" claim scores 0.01 in the screenshot above), and general
  questions about the FOIA statute are answered poorly (8%).
- **Fictional agency.** The FPSB rules were written for this project so that answers can be
  scored; real agencies' rules are messier.
- **Regex redaction** finds structured personal data, not names or free-text descriptions
  of people; the reviewer is the backstop.
- **One labeler.** The gold set and its patterns were written by the person who built the
  system, and each number is one run of a sampled model.
- **Tamper-evident, not tamper-proof.** Someone who can rewrite the whole audit database can
  rebuild the chain; anchoring the latest hash elsewhere would close that.

## Project phases

1. ✅ Foundation: corpus, chunking, hybrid retrieval + reranker
2. ✅ Grounding core: claims, quote verification, entailment scoring, decision gate, retry loop
3. ✅ Evaluation: silver set, v1 baseline, ablations, guards, 100-request gold set
4. ✅ Redaction + human review + hash-chained audit log
5. ✅ Frontend: Next.js review workspace
6. ✅ Ship: Docker, CI, results

## License

MIT. Corpus guidance documents are U.S. federal government works in the public domain.
