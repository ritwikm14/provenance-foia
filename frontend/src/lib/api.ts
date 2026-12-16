// Types and calls for the Provenance FastAPI backend (backend/app/main.py).

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Need = { id: string; question: string };

export type Analysis = {
  department: string;
  request_type: string;
  needs: Need[];
  records_sought?: string | null;
  missing_details: string[];
  rationale: string;
};

export type Claim = {
  id: string;
  need_id: string;
  claim: string;
  status: "supported" | "weak" | "rejected";
  reason: string;
  chunk_id?: string | null;
  source?: string | null;
  quote?: string | null;
  quote_match?: string | null;
  entailment?: number | null;
  contradiction?: number | null;
  relevance?: number | null;
  agency?: boolean;
};

export type CheckedSentence = {
  text: string;
  claim_ids: string[];
  kept: boolean;
  reason: string;
  entailment?: number | null;
};

export type Redaction = { kind: string; exemption: string; start: number; end: number };

export type Review = {
  status: "none" | "pending_review" | "approved" | "rejected";
  decision: string | null;
  letter: string | null;
  redactions: Redaction[];
  final_letter: string | null;
  reviewer: string | null;
};

export type TraceStep = { node: string; ms: number; [key: string]: unknown };

export type RequestRecord = {
  request_id: string;
  text: string;
  analysis?: Analysis;
  routing_check?: string;
  claims?: Claim[];
  attempt?: number;
  decision?: "draft" | "clarify" | "needs_review";
  decision_reason?: string;
  uncovered_needs?: string[];
  draft?: { letter: string; sentences: CheckedSentence[]; used_fallback: boolean } | null;
  clarification?: string | null;
  error?: string | null;
  llm_calls?: { model?: string; ms?: number }[];
  trace?: TraceStep[];
  review: Review;
};

export type RequestRow = {
  request_id: string;
  received: string;
  status: Review["status"];
  decision: string | null;
  department: string | null;
  preview: string;
};

export type AuditEntry = {
  seq: number;
  ts: string;
  request_id: string;
  actor: string;
  action: string;
  payload: Record<string, unknown>;
  prev_hash: string;
  hash: string;
};

export type AuditCheck = { ok: boolean; entries: number; first_bad_seq: number | null; head: string | null };

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {}
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listRequests: () => call<RequestRow[]>("/requests"),
  createRequest: (text: string) =>
    call<RequestRecord>("/requests", { method: "POST", body: JSON.stringify({ text }) }),
  getRequest: (id: string) => call<RequestRecord>(`/requests/${id}`),
  review: (id: string, body: { reviewer: string; action: "approve" | "edit" | "reject"; letter?: string; note?: string }) =>
    call<{ request_id: string; review: Review }>(`/requests/${id}/review`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  audit: (id: string) => call<{ request_id: string; entries: AuditEntry[] }>(`/requests/${id}/audit`),
  verifyAudit: () => call<AuditCheck>("/audit/verify"),
};
