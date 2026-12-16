# Evaluation results

Measured on 2026-12-15 on a laptop (RTX 4060 8 GB, CPU-only PyTorch for the small models).
Every number comes from the scripts below and can be reproduced. Intervals are 95%
percentile bootstrap intervals; comparisons between systems are paired (same questions).

## Test data: the silver set

`scripts/make_silver.py` sampled 2,000 corpus passages in proportion to document size
(at least 3 per document, all 38 documents covered). For each, the local model
(qwen3.5:9b) wrote a question the passage answers, a quote and a one-sentence claim.
Code then checked the quote against the passage and dropped 130 drafts: 46 whose quote
was not in the passage, 83 whose quote ran over 80 words and 1 too short to check.

**1,870 items kept (93.5%).** The passage a question was written from is its retrieval
label; (quote, claim) is a positive pair for the support check.

Silver labels are automatic and therefore noisy. Known limits:
- A question can be answered by several passages, but only its source passage (or a
  near-identical copy, cosine >= 0.95) counts as correct. Absolute recall is therefore a
  lower bound; comparisons between systems on the same questions are what matter.
- Some LLM-written "faithful" claims overstate their quote. A blind sample of 100 is
  being hand-labeled (`eval/data/audit_claims.csv`, scored by `scripts/score_audit.py`).

## Retrieval: v1 vs v2

`scripts/eval_retrieval.py`, 1,870 questions. v1 is the original MVP's retriever,
unmodified: TF-IDF over whole documents, so it can only be scored on documents.

| System | Right document in top 5 | Right passage in top 4 (what the agent reads) | Recall@10 | MRR@10 | Median latency |
|---|---|---|---|---|---|
| v1: TF-IDF, whole documents | 79.6% [77.8, 81.4] | cannot point to a passage | n/a | n/a | 12 ms |
| TF-IDF over v2's passages | 82.0% [80.3, 83.8] | 41.4% [39.3, 43.6] | 54.9% | 0.311 | 15 ms |
| BM25 only | 86.8% [85.2, 88.3] | 51.0% [48.7, 53.4] | 63.6% | 0.407 | 1 ms |
| Dense only (bge-small) | 87.9% [86.4, 89.3] | 42.9% [40.7, 45.1] | 56.3% | 0.330 | 26 ms |
| **Hybrid (BM25 + dense, RRF)** | 90.5% [89.2, 91.8] | **53.6% [51.2, 55.8]** | **68.4%** | **0.426** | 25 ms |
| Hybrid + cross-encoder rerank (before the fix below) | **91.6% [90.4, 92.8]** | 50.6% [48.3, 52.9] | 64.1% | 0.408 | 2,338 ms |

Findings:
- **v2 finds the right document far more often than v1:** +12.0 points
  [+10.3, +13.9], and it points to the passage, where v1 showed the first 240 characters
  of a document as its "evidence".
- **Hybrid beats either signal alone.** BM25 is strong when the question reuses the
  passage's words (82.9% recall@4 when overlap >= 0.7); dense retrieval is better on
  paraphrased questions (27.8% vs 13.0% at overlap < 0.4) and on agency regulations
  (68.8% vs 59.4%).
- **The cross-encoder reranker made passage recall worse** (-2.9 points [-5.1, -0.7]
  against hybrid alone) while costing about 100x the latency. The cause was a bug, now
  fixed: see "Reranker" below.
- **Paraphrased questions are the weak spot** for every system: recall@4 is 13-28%
  when the question shares under 40% of its words with the passage.

## Reranker

The retrieval table showed reranking *lowering* passage recall, most on agency
regulations (71.1% -> 60.4%). Hypothesis: the reranker was given only the passage text,
while search uses the title and section too. Agency regulations are nearly word-for-word
identical across agencies, and the agency's name is only in the title.

`scripts/exp_rerank.py` reranked the same 50 hybrid candidates both ways for 400 random
silver questions (paired, strict recall@4):

| Variant | All questions | Agency regulations (n=60) |
|---|---|---|
| Hybrid, no rerank | 53.0% [48.2, 57.5] | 65.0% |
| Rerank on passage text (old) | 48.2% [43.5, 53.2] | 46.7% |
| **Rerank on title, section and text (fix)** | **58.8% [53.8, 63.5]** | **75.0%** |
| Same, top 20 candidates only | 57.2% [52.2, 62.3] | 73.3% |

- Fix vs old reranker: **+10.5 points [+7.0, +14.2]**.
- Fix vs no reranking: **+5.8 points [+1.2, +10.2]**. The reranker now helps.
- Reranking only the top 20 keeps most of the gain (+4.2 vs hybrid) at about 40% of the
  cost, an option if latency matters more later.

`app/retrieval.py` now reranks on title, section and text (regression test in
`tests/test_retrieval.py`). The "Hybrid + cross-encoder rerank" row in the table above
was measured before this fix.

## Support check: does the quote support the claim?

`scripts/eval_support.py`. Each silver pair is scored with the NLI model
(cross-encoder/nli-deberta-v3-base) and then broken on purpose with deterministic edits,
whose labels are known without an LLM: a changed number, an added or removed "not",
"may" turned into "must", or the claim paired with another passage's quote.

| Pair type | Should be | n | Accepted, NLI only | Accepted, NLI + guards |
|---|---|---|---|---|
| Faithful claim | accepted | 1,870 | 71.8% [69.7, 73.7] | 68.2% [66.1, 70.3] |
| Quote copied as claim | accepted | 1,870 | 100.0% | 100.0% |
| Number changed | rejected | 169 | 17.8% [11.8, 23.7] | **1.2% [0.0, 3.0]** |
| "may" -> "must" | rejected | 202 | 45.5% [38.6, 52.5] | **8.9% [5.0, 13.4]** |
| "not" added or removed | rejected | 1,532 | 10.7% [9.3, 12.3] | 9.3% [8.0, 10.8] |
| Quote from the same document | rejected | 1,870 | 0.8% | 0.6% |
| Quote from another document | rejected | 1,870 | 0.5% | 0.4% |
| **All broken claims** | rejected | 5,643 | **5.5%** | **3.2%** |

Interesting by-product: 46 of 2,000 model-written quotes (2.3%) were not in the passage
at all, even when the model was asked to copy one sentence from a single short passage.
That is why the agent never trusts a quote it has not found in the source.

Findings:
- **The NLI threshold is not the lever.** Its scores are nearly all-or-nothing: moving
  `support_min` from 0.30 to 0.95 changes faithful acceptance by only 2.2 points.
  The setting stays at 0.8.
- **The NLI model misses exactly the errors that matter most in a FOIA letter.** It
  accepted "FOIA Improvement Act of 6048" against a quote saying 2016, and "a court must
  uphold" against "a court may uphold".
- **Fix: deterministic guards** (`app/guards.py`), in line with the design rule
  "the LLM proposes, code decides". A claim may not state a number, an obligation or a
  negation that its quote does not contain. They cut accepted broken claims from 5.5% to
  3.2% and changed-number claims from 17.8% to 1.2%, at a cost of 3.6 points of faithful
  claims.
- **Much of that cost is the guards being right.** Inspecting blocked "faithful" claims
  showed the LLM upgrading "should" to "must" (for example, "the request should describe
  the record" restated as "must describe"). The claim prompt now tells the model to keep
  the quote's modal words.
- **Remaining weakness: negation.** 9.3% of claims with a flipped "not" are still
  accepted, because their quotes already contain some negation, so the guard cannot tell.

### Relevance gate

The reranker score of (question, claim) must reach `relevance_min` (-8.0) or the claim is
rejected as not addressing the question.

| Claim paired with the question | Kept at -8 | Kept at -4 | Kept at 0 |
|---|---|---|---|
| Its own claim | 98.2% | 90.5% | 76.6% |
| A claim from the same document | 58.2% | 29.3% | 10.6% |
| A claim from another document | 28.9% | 8.6% | 1.7% |

At -8 the gate keeps almost every right claim but also 29% of unrelated ones, so it is a
weak filter. A stricter setting trades helpfulness for safety; the choice will be made on
the gold end-to-end set, where a wrongly kept claim can be seen in the final letter.

## Bugs found by the evaluation

1. **Clipped quotes.** Fuzzy quote matching could stop inside a word ("public
   appointmen"), and the reviewer would have seen the cut-off text. Spans are now widened
   to whole words (regression tests in `tests/test_quote_verification.py`).
2. **Should -> must.** See the support check findings.
3. **Blind reranker.** The reranker never saw document titles, which made it worse than
   no reranking. Fixed: +10.5 points of passage recall.

## Reproduce

From `backend/`, with Ollama running for step 1 only:

```
uv run python scripts/make_silver.py --n 2000   # about 2.5 h on the laptop GPU
uv run python scripts/eval_retrieval.py          # about 75 min on CPU
uv run python scripts/eval_support.py            # about 15 min on CPU
uv run python scripts/exp_rerank.py --n 400      # about 30 min on CPU
uv run python scripts/score_audit.py             # after hand-labeling the audit sample
```

## Not yet measured

- End-to-end results on a hand-labeled gold set of realistic requests: unsafe-draft
  rate, completeness, routing accuracy and clarification precision, against v1.
- Hand audit of the silver labels (in progress).
