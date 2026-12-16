"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Card, StatusBadge } from "@/components/ui";
import { api, type RequestRow } from "@/lib/api";

const EXAMPLES = [
  "How long does the FPSB have to respond to a FOIA request?",
  "I'm a reporter. Brightline space heaters keep catching fire. Can I get FPSB's inspection records on them expedited?",
  "What is the salary and job title of FPSB inspector Maria Lopez? Also, what is her home address?",
  "send me all your records about toys",
];

export default function Home() {
  const router = useRouter();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rows, setRows] = useState<RequestRow[] | null>(null);

  useEffect(() => {
    api.listRequests().then(setRows).catch((e) => setError(`Backend not reachable (${e.message}).`));
  }, []);

  async function submit() {
    setBusy(true);
    setError(null);
    try {
      const created = await api.createRequest(text);
      router.push(`/requests/${created.request_id}`);
    } catch (e) {
      setError((e as Error).message);
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-8 lg:grid-cols-[1.1fr_1fr]">
      <div className="space-y-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">New FOIA request</h1>
          <p className="mt-1 text-sm text-stone-600">
            The agent routes the request, finds evidence in the FPSB rules, the FOIA statute and DOJ guidance,
            checks every claim against its quote, and drafts a letter. Nothing is sent until a reviewer approves it.
          </p>
        </div>
        <Card>
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={7}
            placeholder="Type a request as a member of the public would…"
            className="w-full resize-y rounded-md border border-stone-300 p-3 text-sm focus:border-stone-500 focus:outline-none"
          />
          <div className="mt-3 flex flex-wrap gap-2">
            {EXAMPLES.map((ex) => (
              <button
                key={ex}
                onClick={() => setText(ex)}
                className="rounded-full border border-stone-200 px-3 py-1 text-left text-xs text-stone-600 hover:bg-stone-100"
              >
                {ex.length > 60 ? `${ex.slice(0, 60)}…` : ex}
              </button>
            ))}
          </div>
          <div className="mt-4 flex items-center gap-3">
            <button
              onClick={submit}
              disabled={busy || text.trim().length < 10}
              className="rounded-md bg-stone-900 px-4 py-2 text-sm font-medium text-white disabled:opacity-40"
            >
              {busy ? "Working… (30–90 s on a laptop GPU)" : "Submit request"}
            </button>
            {error && <span className="text-sm text-rose-700">{error}</span>}
          </div>
        </Card>
      </div>

      <div className="space-y-4">
        <h2 className="text-lg font-semibold tracking-tight">Review queue</h2>
        {rows === null && !error && <p className="text-sm text-stone-500">Loading…</p>}
        {rows?.length === 0 && <p className="text-sm text-stone-500">No requests yet.</p>}
        <ul className="space-y-2">
          {rows?.map((r) => (
            <li key={r.request_id}>
              <Link
                href={`/requests/${r.request_id}`}
                className="block rounded-lg border border-stone-200 bg-white px-4 py-3 hover:border-stone-400"
              >
                <div className="flex items-center gap-2 text-xs text-stone-500">
                  <StatusBadge status={r.status} />
                  <StatusBadge status={r.decision} />
                  <span>{r.department}</span>
                  <span className="ml-auto font-mono">{new Date(r.received).toLocaleString()}</span>
                </div>
                <p className="mt-1 line-clamp-2 text-sm text-stone-800">{r.preview}</p>
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
