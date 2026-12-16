"use client";

import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { Badge, Card, StatusBadge } from "@/components/ui";
import { Letter } from "@/components/letter";
import { ReviewPanel } from "@/components/review-panel";
import { AuditTrail } from "@/components/audit-trail";
import { api, type Claim, type RequestRecord } from "@/lib/api";

function pct(x: number | null | undefined) {
  return x == null ? "–" : x.toFixed(2);
}

function ClaimRow({ c, active }: { c: Claim; active: boolean }) {
  const tone = c.status === "supported" ? "green" : c.status === "weak" ? "amber" : "red";
  return (
    <li id={`claim-${c.id}`} className={`rounded-md border p-3 ${active ? "border-sky-400 bg-sky-50" : "border-stone-200"}`}>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="font-mono font-semibold">{c.id}</span>
        <Badge tone={tone}>{c.status}</Badge>
        <span className="text-stone-600">{c.reason}</span>
        <span className="ml-auto font-mono text-stone-500">
          entail {pct(c.entailment)} · contra {pct(c.contradiction)} · relev {pct(c.relevance)}
        </span>
      </div>
      <p className="mt-2 text-sm">{c.claim}</p>
      {c.quote && (
        <blockquote className="mt-2 border-l-2 border-stone-300 pl-3 text-xs text-stone-600">
          “{c.quote}”
          <div className="mt-1 not-italic text-stone-500">
            {c.source} {c.agency && <Badge tone="blue">FPSB rule</Badge>}
          </div>
        </blockquote>
      )}
    </li>
  );
}

export function RequestView() {
  const { id } = useParams<{ id: string }>();
  const [rec, setRec] = useState<RequestRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeClaim, setActiveClaim] = useState<string | null>(null);
  const [auditKey, setAuditKey] = useState(0);

  const load = useCallback(() => {
    api.getRequest(id).then(setRec).catch((e) => setError(e.message));
  }, [id]);
  useEffect(load, [load]);

  if (error) return <p className="text-rose-700">{error}</p>;
  if (!rec) return <p className="text-stone-500">Loading…</p>;

  const claims = rec.claims ?? [];
  const needs = rec.analysis?.needs ?? [];
  const totalMs = (rec.trace ?? []).reduce((s, t) => s + (t.ms ?? 0), 0);
  const dropped = (rec.draft?.sentences ?? []).filter((s) => !s.kept);

  function selectClaim(cid: string) {
    setActiveClaim(cid);
    document.getElementById(`claim-${cid}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2 text-xs text-stone-500">
          <span className="font-mono">{rec.request_id}</span>
          <StatusBadge status={rec.review.status} />
          <StatusBadge status={rec.decision} />
          {rec.analysis && <Badge>{rec.analysis.department}</Badge>}
          {rec.analysis && <Badge>{rec.analysis.request_type.replaceAll("_", " ")}</Badge>}
          {rec.routing_check === "disagree" && <Badge tone="amber">keyword router disagrees</Badge>}
          <span>
            {rec.attempt ?? 0} retr{rec.attempt === 1 ? "y" : "ies"} · {rec.llm_calls?.length ?? 0} LLM calls ·{" "}
            {(totalMs / 1000).toFixed(1)} s
          </span>
        </div>
        <p className="text-lg leading-relaxed">{rec.text}</p>
        {rec.decision_reason && <p className="text-sm text-stone-600">Decision: {rec.decision_reason}</p>}
        {rec.error && <p className="text-sm text-rose-700">Error: {rec.error}</p>}
      </div>

      <div className="grid gap-6 lg:grid-cols-[1.2fr_1fr]">
        <div className="space-y-6">
          <Card
            title={rec.review.status === "approved" ? "Approved letter" : "Proposed letter"}
            right={
              rec.review.redactions.length > 0 && (
                <Badge tone="amber">
                  {rec.review.redactions.length} redaction{rec.review.redactions.length > 1 ? "s" : ""} proposed
                </Badge>
              )
            }
          >
            {rec.review.letter ? (
              <Letter text={rec.review.final_letter ?? rec.review.letter} onCite={selectClaim} />
            ) : (
              <p className="text-sm text-stone-500">No letter: the request needs a person to handle it.</p>
            )}
          </Card>

          <ReviewPanel
            id={rec.request_id}
            review={rec.review}
            onChange={() => {
              load();
              setAuditKey((k) => k + 1);
            }}
          />

          {dropped.length > 0 && (
            <Card title={`Sentences removed by the checker (${dropped.length})`}>
              <ul className="space-y-2 text-sm">
                {dropped.map((s, i) => (
                  <li key={i} className="text-stone-600">
                    <span className="line-through decoration-rose-400">{s.text}</span>
                    <span className="ml-2 text-xs text-rose-700">
                      {s.reason}
                      {s.entailment != null && ` (entail ${s.entailment.toFixed(2)})`}
                    </span>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>

        <div className="space-y-6">
          <Card title="Evidence: what the letter may say">
            <div className="space-y-5">
              {needs.map((n) => {
                const mine = claims.filter((c) => c.need_id === n.id);
                const covered = mine.some((c) => c.status === "supported");
                return (
                  <div key={n.id}>
                    <div className="mb-2 flex items-start gap-2">
                      <span className="font-mono text-xs font-semibold">{n.id}</span>
                      <p className="flex-1 text-sm font-medium">{n.question}</p>
                      <Badge tone={covered ? "green" : "red"}>{covered ? "covered" : "not covered"}</Badge>
                    </div>
                    <ul className="space-y-2">
                      {mine.map((c) => (
                        <ClaimRow key={c.id} c={c} active={c.id === activeClaim} />
                      ))}
                      {mine.length === 0 && <li className="text-xs text-stone-500">No claims proposed.</li>}
                    </ul>
                  </div>
                );
              })}
              {rec.analysis?.missing_details && rec.analysis.missing_details.length > 0 && (
                <div className="text-sm">
                  <p className="font-medium">Missing details</p>
                  <ul className="list-disc pl-5 text-stone-600">
                    {rec.analysis.missing_details.map((d) => (
                      <li key={d}>{d}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </Card>

          <AuditTrail id={rec.request_id} refreshKey={auditKey} />

          {rec.trace && (
            <Card title="Agent steps">
              <ol className="space-y-1 font-mono text-xs">
                {rec.trace.map((t, i) => (
                  <li key={i} className="flex justify-between">
                    <span>{t.node}</span>
                    <span className="text-stone-500">{(t.ms / 1000).toFixed(1)} s</span>
                  </li>
                ))}
              </ol>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
