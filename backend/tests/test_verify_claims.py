from app.evidence import evidence_graph, graph_json, uncovered_needs, verify_claims
from app.models import (
    Chunk,
    ClaimProposals,
    InformationNeed,
    ProposedClaim,
    RetrievedPassage,
)
from app.support import SupportScore

TEXT = (
    "Each agency shall determine within 20 days (excepting Saturdays, Sundays, and legal public "
    "holidays) after the receipt of any such request whether to comply with such request."
)
PASSAGES = [
    RetrievedPassage(
        chunk=Chunk(
            chunk_id="statute#0001",
            doc_id="statute",
            title="FOIA",
            collection="guidance",
            text=TEXT,
        ),
        score=1.0,
    )
]
NEEDS = [InformationNeed(id="N1", question="How long does an agency have to respond?")]
QUOTE = "shall determine within 20 days (excepting Saturdays, Sundays, and legal public holidays)"


class FakeChecker:
    """Returns scores keyed by claim text, so tests don't load a model."""

    def __init__(self, scores: dict[str, tuple[float, float]]):
        self.scores = scores

    def score(self, pairs):
        return [
            SupportScore(entailment=e, contradiction=c, neutral=1 - e - c)
            for e, c in (self.scores[claim] for _, claim in pairs)
        ]


def run(claims: list[ProposedClaim], scores: dict[str, tuple[float, float]]):
    return verify_claims(ClaimProposals(claims=claims), NEEDS, PASSAGES, FakeChecker(scores))


def claim(text: str, quote: str = QUOTE, need: str = "N1", passage: str = "P1") -> ProposedClaim:
    return ProposedClaim(need_id=need, passage_id=passage, quote=quote, claim=text)


def test_supported_claim_covers_its_need_and_keeps_source_text():
    (c,) = run(
        [claim("Agencies decide within 20 days.")], {"Agencies decide within 20 days.": (0.95, 0.0)}
    )
    assert (c.status, c.chunk_id, c.quote_match) == ("supported", "statute#0001", "exact")
    assert c.quote in TEXT
    assert uncovered_needs(NEEDS, [c]) == []


def test_status_follows_entailment_thresholds():
    texts = {"strong": (0.9, 0.0), "partial": (0.5, 0.0), "unsupported": (0.1, 0.0)}
    claims = run([claim(t) for t in texts], texts)
    assert [c.status for c in claims] == ["supported", "weak", "rejected"]
    assert uncovered_needs(NEEDS, claims) == []


def test_weak_claims_alone_do_not_cover_a_need():
    claims = run([claim("partial")], {"partial": (0.5, 0.0)})
    assert uncovered_needs(NEEDS, claims) == ["N1"]


def test_contradiction_rejects_even_with_high_entailment():
    (c,) = run(
        [claim("Agencies decide within a year.")], {"Agencies decide within a year.": (0.9, 0.6)}
    )
    assert (c.status, c.reason) == ("rejected", "source contradicts the claim")


def test_guards_reject_what_the_nli_model_misses():
    # Seen in the silver evaluation: NLI accepts a changed number or a new obligation.
    texts = {
        "Each agency shall determine within 30 days whether to comply.": (0.99, 0.0),
        "Each agency must determine within 20 days whether to comply.": (0.99, 0.0),
        "Each agency shall not determine within 20 days whether to comply.": (0.99, 0.0),
    }
    claims = run([claim(t) for t in texts], texts)
    assert [c.status for c in claims] == ["rejected", "supported", "rejected"]
    assert claims[0].reason == "claim states a number the quote does not (30)"
    assert claims[2].reason == "claim adds a negation the quote does not have"


def test_fabricated_quote_is_rejected_before_scoring():
    (c,) = run(
        [claim("x", quote="agencies must release every record immediately upon request")], {}
    )
    assert (c.status, c.reason, c.quote) == ("rejected", "quote not in source", None)


def test_unknown_need_and_passage_are_rejected():
    claims = run([claim("a", need="N9"), claim("b", passage="P7")], {})
    assert [c.reason for c in claims] == ["unknown information need", "unknown passage"]


class FakeRelevance:
    def __init__(self, scores: dict[str, float]):
        self.scores = scores

    def score(self, pairs):
        return [self.scores[claim] for _, claim in pairs]


def test_off_topic_claim_is_rejected_even_if_supported():
    proposals = ClaimProposals(claims=[claim("on topic"), claim("off topic")])
    support = FakeChecker({"on topic": (0.95, 0.0), "off topic": (0.95, 0.0)})
    relevance = FakeRelevance({"on topic": 8.0, "off topic": -10.0})
    on, off = verify_claims(proposals, NEEDS, PASSAGES, support, relevance)
    assert (on.status, on.relevance) == ("supported", 8.0)
    assert (off.status, off.reason) == ("rejected", "claim does not address the need")


def test_graph_links_need_claim_and_source():
    claims = run([claim("ok")], {"ok": (0.95, 0.0)})
    data = graph_json(evidence_graph(NEEDS, claims))
    assert {n["id"] for n in data["nodes"]} == {"need:N1", "claim:C1", "source:statute#0001"}
    assert {(e["source"], e["target"]) for e in data["edges"]} == {
        ("need:N1", "claim:C1"),
        ("claim:C1", "source:statute#0001"),
    }
