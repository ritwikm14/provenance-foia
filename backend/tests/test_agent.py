"""Workflow tests with a scripted LLM: they check the decisions, not the model."""

from collections import defaultdict

import pytest

from app.agent import MAX_RETRIES, Resources, build_graph, run_request
from app.evidence import ClaimProposals
from app.generation import DraftBody, DraftSentence
from app.llm import LLMCall, LLMError
from app.models import Chunk, InformationNeed, ProposedClaim, RetrievedPassage
from app.support import SupportScore
from app.understanding import Department, RequestAnalysis, RequestType

TEXT = (
    "Each agency shall determine within 20 days (excepting Saturdays, Sundays, and legal public "
    "holidays) after the receipt of any such request whether to comply with such request."
)
QUOTE = "shall determine within 20 days (excepting Saturdays, Sundays, and legal public holidays)"
CALL = LLMCall(model="fake", prompt_sha256="x", attempts=1, latency_ms=1)


def analysis(request_type=RequestType.PROCEDURAL, missing=()) -> RequestAnalysis:
    return RequestAnalysis(
        department=Department.FOIA_OFFICE,
        request_type=request_type,
        needs=[InformationNeed(id="N1", question="How long does an agency have to respond?")],
        missing_details=list(missing),
        rationale="test",
    )


def good_claim() -> ClaimProposals:
    return ClaimProposals(
        claims=[
            ProposedClaim(
                need_id="N1", passage_id="P1", quote=QUOTE, claim="Agencies decide in 20 days."
            )
        ]
    )


def fake_claim() -> ClaimProposals:
    quote = "agencies must release every record immediately upon request"
    return ClaimProposals(
        claims=[ProposedClaim(need_id="N1", passage_id="P1", quote=quote, claim="x")]
    )


class ScriptedLLM:
    """Returns queued responses per output schema; an exception in the queue is raised."""

    def __init__(self, script: dict[type, list]):
        self.script = defaultdict(list, {k: list(v) for k, v in script.items()})

    def structured(self, system, user, schema, max_attempts=2):
        if schema.__name__ == "QueryRewrites":
            return schema(queries=[{"need_id": "N1", "query": f"retry {len(user)}"}]), CALL
        item = self.script[schema].pop(0)
        if isinstance(item, Exception):
            raise item
        return item, CALL


class FakeRetriever:
    def search(self, query, k=8, **_):
        chunk = Chunk(
            chunk_id=f"statute#{len(query)}",
            doc_id="statute",
            title="FOIA",
            collection="guidance",
            citation="5 U.S.C. § 552",
            text=TEXT,
        )
        return [RetrievedPassage(chunk=chunk, score=1.0)]


class FakeSupport:
    def __init__(self, entailment=0.95):
        self.entailment = entailment

    def score(self, pairs):
        return [
            SupportScore(entailment=self.entailment, neutral=0.0, contradiction=0.0) for _ in pairs
        ]


class FakeRelevance:
    def score(self, pairs):
        return [5.0 for _ in pairs]


def run(tmp_path, script, entailment=0.95, text="How long do you have to respond?"):
    res = Resources(ScriptedLLM(script), FakeRetriever(), FakeSupport(entailment), FakeRelevance())
    graph = build_graph(res, tmp_path / "cp.sqlite")
    return run_request(graph, "t1", text)


def nodes(out) -> list[str]:
    return [t["node"] for t in out["trace"]]


def test_supported_evidence_produces_cited_draft(tmp_path):
    body = DraftBody(
        sentences=[DraftSentence(text="Agencies decide in 20 days.", claim_ids=["C1"])]
    )
    out = run(
        tmp_path, {RequestAnalysis: [analysis()], ClaimProposals: [good_claim()], DraftBody: [body]}
    )
    assert out["decision"] == "draft"
    assert nodes(out) == ["understand", "retrieve", "evidence", "draft"]
    assert "[C1]" in out["draft"]["letter"] and QUOTE in out["draft"]["letter"]
    assert out["draft"]["used_fallback"] is False


def test_vague_records_request_asks_for_clarification_without_searching(tmp_path):
    a = analysis(RequestType.RECORDS, missing=["Date range"])
    out = run(tmp_path, {RequestAnalysis: [a]})
    assert out["decision"] == "clarify"
    assert nodes(out) == ["understand", "clarify"]
    assert "- Date range" in out["clarification"]


def test_unverifiable_evidence_retries_then_clarifies(tmp_path):
    proposals = [fake_claim() for _ in range(MAX_RETRIES + 1)]
    out = run(tmp_path, {RequestAnalysis: [analysis()], ClaimProposals: proposals})
    assert out["decision"] == "clarify"
    assert nodes(out).count("rewrite") == MAX_RETRIES
    assert nodes(out)[-1] == "clarify"
    assert all(c["status"] == "rejected" for c in out["claims"])


def test_llm_failure_fails_closed_to_needs_review(tmp_path):
    out = run(tmp_path, {RequestAnalysis: [LLMError("bad json")]})
    assert out["decision"] == "needs_review"
    assert "draft" not in out or out["draft"] is None


def test_draft_sentences_that_overreach_are_dropped_for_verified_claims(tmp_path):
    # Claims pass (0.95) but the sentence check uses the same fake: force it to fail by
    # citing an unknown claim id, which must never reach the letter.
    body = DraftBody(sentences=[DraftSentence(text="All records are free.", claim_ids=["C9"])])
    out = run(
        tmp_path, {RequestAnalysis: [analysis()], ClaimProposals: [good_claim()], DraftBody: [body]}
    )
    draft = out["draft"]
    assert draft["used_fallback"] is True
    assert "All records are free" not in draft["letter"]
    assert "Agencies decide in 20 days. [C1]" in draft["letter"]


@pytest.mark.parametrize("entailment", [0.5])
def test_weak_support_never_drafts(tmp_path, entailment):
    proposals = [good_claim() for _ in range(MAX_RETRIES + 1)]
    out = run(tmp_path, {RequestAnalysis: [analysis()], ClaimProposals: proposals}, entailment)
    assert out["decision"] == "clarify"
