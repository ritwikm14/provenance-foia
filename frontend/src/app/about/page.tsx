import { Card } from "@/components/ui";

const steps = [
  ["Understand", "The LLM routes the request to one of six FPSB offices, names its type, and splits it into general questions about the rules (or lists what a records request is missing)."],
  ["Retrieve", "Hybrid search over the FPSB rules, the FOIA statute, DOJ's FOIA Guide and other agencies' FOIA regulations: BM25 + dense embeddings fused with RRF, then a cross-encoder reranker. The agency's own rules are always searched first."],
  ["Propose claims", "The LLM proposes claims, each with a quote copied from one passage."],
  ["Verify (code decides)", "Each quote must be found in its source (fuzzy match, widened to whole words). An NLI model must find that the quote entails the claim, a reranker must find that the claim answers the question, and deterministic guards reject claims that add numbers, change calendar/working days, strengthen “may” to “must”, or add a negation."],
  ["Retry or ask", "Questions without a supported claim get rewritten queries (up to two retries). If nothing is supported, the requester is asked to clarify; vague records requests are asked for details before any search."],
  ["Draft and re-check", "The LLM writes the letter only from supported claims. Every sentence must cite claims and is checked again: the guards, the rule it names, and NLI against the cited quotes. Sentences that fail are removed and shown to the reviewer."],
  ["Redact and review", "Personal data (SSNs, phone numbers, emails, street addresses, dates of birth) is redacted under Exemption 6 by rules, not a model. A person approves, edits (and the edit is scanned again) or rejects. Every step goes into a hash-chained audit log."],
];

export default function About() {
  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">How it works</h1>
        <p className="mt-2 text-stone-600">
          Provenance answers FOIA requests for a fictional agency, the Federal Product Safety Bureau. The design rule is
          that <strong>the LLM proposes and code decides</strong>: the model drafts, but deterministic checks and small
          verification models decide what may be said, and a person decides what is sent. Everything runs locally
          (qwen3.5:9b in Ollama on an 8 GB laptop GPU).
        </p>
      </div>
      <ol className="space-y-3">
        {steps.map(([title, body], i) => (
          <li key={title}>
            <Card>
              <p className="text-sm">
                <span className="mr-2 font-mono text-stone-400">{i + 1}</span>
                <span className="font-semibold">{title}.</span> <span className="text-stone-700">{body}</span>
              </p>
            </Card>
          </li>
        ))}
      </ol>
    </div>
  );
}
