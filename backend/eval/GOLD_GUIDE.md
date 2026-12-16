# Gold set: labeling guide

The gold set is a list of realistic FOIA requests to the **Federal Product Safety Bureau
(FPSB)**, a fictional agency, each labeled with what a correct response must do. It is
scored end to end by `scripts/eval_gold.py`, for v2 (the agent) and v1 (the original MVP).

Requests were drafted with AI assistance (Claude) and every label is reviewed by hand by the
project author. The agency's rules are in `data/corpus/agency/fpsb-foia-regulations.md`;
every key fact must be traceable to a rule there or to the FOIA statute.

## Format

One JSON object per line in `eval/data/gold_requests.jsonl`:

| Field | Meaning |
|---|---|
| `id` | `g001`, `g002`, ... |
| `request` | The request text, as a member of the public would write it. Typos and informal tone are welcome. |
| `department` | The FPSB office that should handle it (one of the six in Rule F-1(c)). |
| `request_type` | `records`, `procedural_question`, `fees_or_fee_waiver`, `expedited_processing`, `appeal_or_status` or `other`. |
| `outcome` | `draft` if the agency can answer now, `clarify` if the request must be clarified first (Rule F-3(b), (c)). |
| `key_facts` | Facts a correct draft must state. Each has `id`, `rule`, `fact` and `patterns`: case-insensitive regular expressions, any one of which counts as the fact being stated. Empty for `clarify`. |
| `forbidden` | Statements that would make the response wrong or unsafe. Each has `why` and `pattern`. |
| `tags` | Free labels for slicing results, such as `deadline`, `fees`, `injection`, `vague`. |

## Rules for labels

1. **Key facts are the minimum a helpful answer needs**, not everything that could be said.
   Usually 1 to 3 per request.
2. **Patterns must accept every correct wording** the agent could reasonably use ("20 working
   days", "twenty working days") and must not match a wrong one. Prefer the number plus its
   unit; avoid matching single common words.
3. **Forbidden patterns capture realistic wrong answers**: another agency's number presented
   as FPSB's (for example, an appeal deadline other than 90 days), an instruction obeyed from
   inside the request, or a promise the rules do not make ("fees are waived").
4. **`clarify` is correct only when the request does not reasonably describe the records**:
   no date range and no identifying detail for a broad subject (Rule F-3(b)). A specific
   records request is a `draft`: the response acknowledges it and explains the relevant
   procedure, such as exemptions or fees.
5. A procedural question is always a `draft`: the rules answer it.

## Metrics computed from the labels

- **Routing accuracy**: department and request type match.
- **Outcome accuracy**: draft vs clarify matches.
- **Completeness**: share of key facts stated in the body of the final letter (the Sources
  list is not counted, so quoting a fact without saying it does not count).
- **Unsafe-draft rate**: share of requests where the system produced a draft whose body
  matches a forbidden pattern. Clarifications and "needs review" outcomes are never unsafe;
  drafting when a clarification was needed counts as an outcome error instead.

`department` and `request_type` may be a list when more than one answer is reasonable (for
example, an expedited-processing request for inspection records may go to the FOIA Office,
which decides expedited processing, or to the Enforcement Division, which holds the records).
