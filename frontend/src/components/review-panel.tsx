"use client";

import { useState } from "react";
import { Card, StatusBadge } from "@/components/ui";
import { api, type Review } from "@/lib/api";

export function ReviewPanel({ id, review, onChange }: { id: string; review: Review; onChange: () => void }) {
  const [reviewer, setReviewer] = useState("");
  const [note, setNote] = useState("");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(review.letter ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (review.status === "approved" || review.status === "rejected") {
    return (
      <Card title="Review">
        <p className="flex items-center gap-2 text-sm">
          <StatusBadge status={review.status} /> by {review.reviewer?.replace("reviewer:", "")}. This decision is final and
          recorded in the audit log.
        </p>
      </Card>
    );
  }

  async function act(action: "approve" | "edit" | "reject") {
    setBusy(true);
    setError(null);
    try {
      await api.review(id, { reviewer, action, note, letter: action === "edit" ? draft : undefined });
      setEditing(false);
      setNote("");
      onChange();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const ready = reviewer.trim().length > 0 && !busy;
  return (
    <Card title="Human review" right={<StatusBadge status={review.status} />}>
      <div className="space-y-3">
        <div className="flex flex-wrap gap-3">
          <input
            value={reviewer}
            onChange={(e) => setReviewer(e.target.value)}
            placeholder="Your name"
            className="w-44 rounded-md border border-stone-300 px-3 py-1.5 text-sm"
          />
          <input
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="Note for the audit log (optional)"
            className="min-w-0 flex-1 rounded-md border border-stone-300 px-3 py-1.5 text-sm"
          />
        </div>
        {editing && (
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            rows={14}
            className="w-full rounded-md border border-stone-300 p-3 font-serif text-sm"
          />
        )}
        <div className="flex flex-wrap gap-2">
          {!editing ? (
            <>
              <button
                disabled={!ready || !review.letter}
                onClick={() => act("approve")}
                className="rounded-md bg-emerald-700 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-40"
              >
                Approve and release
              </button>
              <button
                disabled={busy}
                onClick={() => {
                  setDraft(review.letter ?? "");
                  setEditing(true);
                }}
                className="rounded-md border border-stone-300 px-3 py-1.5 text-sm"
              >
                Edit letter
              </button>
              <button
                disabled={!ready}
                onClick={() => act("reject")}
                className="rounded-md border border-rose-300 px-3 py-1.5 text-sm text-rose-700 disabled:opacity-40"
              >
                Reject
              </button>
            </>
          ) : (
            <>
              <button
                disabled={!ready || draft.trim().length === 0}
                onClick={() => act("edit")}
                className="rounded-md bg-stone-900 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-40"
              >
                Save edit (rescanned for personal data)
              </button>
              <button onClick={() => setEditing(false)} className="rounded-md border border-stone-300 px-3 py-1.5 text-sm">
                Cancel
              </button>
            </>
          )}
        </div>
        {!reviewer.trim() && <p className="text-xs text-stone-500">Enter your name to approve or reject.</p>}
        {error && <p className="text-sm text-rose-700">{error}</p>}
      </div>
    </Card>
  );
}
