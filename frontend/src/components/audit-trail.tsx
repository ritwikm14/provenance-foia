"use client";

import { useEffect, useState } from "react";
import { Badge, Card } from "@/components/ui";
import { api, type AuditCheck, type AuditEntry } from "@/lib/api";

export function AuditTrail({ id, refreshKey }: { id: string; refreshKey: number }) {
  const [entries, setEntries] = useState<AuditEntry[]>([]);
  const [check, setCheck] = useState<AuditCheck | null>(null);

  useEffect(() => {
    api.audit(id).then((r) => setEntries(r.entries)).catch(() => setEntries([]));
    api.verifyAudit().then(setCheck).catch(() => setCheck(null));
  }, [id, refreshKey]);

  return (
    <Card
      title="Audit log"
      right={
        check &&
        (check.ok ? (
          <Badge tone="green">chain verified · {check.entries} entries</Badge>
        ) : (
          <Badge tone="red">tampering detected at entry {check.first_bad_seq}</Badge>
        ))
      }
    >
      <ol className="space-y-2 text-xs">
        {entries.map((e) => (
          <li key={e.seq} className="flex flex-wrap items-baseline gap-x-2">
            <span className="font-mono text-stone-400">#{e.seq}</span>
            <span className="font-medium">{e.action}</span>
            <span className="text-stone-600">by {e.actor}</span>
            {typeof e.payload.note === "string" && e.payload.note && (
              <span className="italic text-stone-500">“{e.payload.note}”</span>
            )}
            <span className="ml-auto font-mono text-stone-400" title={e.hash}>
              {new Date(e.ts).toLocaleTimeString()} · {e.hash.slice(0, 10)}…
            </span>
          </li>
        ))}
      </ol>
      <p className="mt-3 text-xs text-stone-500">
        Each entry stores a SHA-256 hash of the previous one, so changing or deleting any past entry breaks the chain.
      </p>
    </Card>
  );
}
