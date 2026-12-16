"""The letter's sentence check: rule labels, guards and the agency premise, without models."""

from app.generation import DraftBody, DraftSentence, check_sentences
from app.guards import changes_day_unit, guard_failure, rule_numbers, strip_rule_refs
from app.models import VerifiedClaim
from app.support import SupportScore

QUOTE = (
    "The Bureau will determine whether to comply with a request within 20 working days after "
    "the FOIA Office receives it"
)
CLAIM = VerifiedClaim(
    id="C1",
    need_id="N1",
    claim="The Bureau decides within 20 working days.",
    status="supported",
    reason="quote supports the claim",
    source="FPSB Rules, Part F, Rule F-5 Timing of responses to requests",
    quote=QUOTE,
    agency=True,
)


class RecordingChecker:
    """Entails everything; records what it was asked, so tests see the exact NLI inputs."""

    def __init__(self):
        self.pairs: list[tuple[str, str]] = []

    def score(self, pairs):
        self.pairs.extend(pairs)
        return [SupportScore(entailment=0.99, contradiction=0.0, neutral=0.01) for _ in pairs]


def check(text: str, request: str = ""):
    checker = RecordingChecker()
    body = DraftBody(sentences=[DraftSentence(text=text, claim_ids=["C1"])])
    (row,) = check_sentences(body, [CLAIM], checker, request)
    return row, checker.pairs


def test_rule_label_is_stripped_before_nli_and_agency_named_in_premise():
    row, pairs = check("Under FPSB Rule F-5(b), we will decide within 20 working days.")
    assert row.kept
    ((premise, hypothesis),) = pairs
    assert hypothesis == "We will decide within 20 working days."
    assert premise.startswith("Federal Product Safety Bureau (FPSB) rules: ")


def test_sentence_naming_a_rule_it_does_not_cite_is_dropped():
    row, pairs = check("Under FPSB Rule F-8, we will decide within 20 working days.")
    assert not row.kept and "F-8" in row.reason and pairs == []


def test_calendar_days_against_working_days_is_dropped_before_nli():
    row, pairs = check("We will decide within 20 calendar days.")
    assert not row.kept and "calendar" in row.reason and pairs == []


def test_numbers_from_the_request_are_allowed_but_invented_ones_are_not():
    request = "My request FPSB-2026-00412 is pending."
    assert check("Request FPSB-2026-00412 will be decided within 20 working days.", request)[0].kept
    assert not check("We will decide within 30 working days.", request)[0].kept


def test_guard_helpers():
    assert changes_day_unit("within 20 calendar days", "within 20 working days") == {"calendar"}
    assert changes_day_unit("within 20 business days", "within 20 working days") == set()
    assert changes_day_unit("within 20 working days", "within 20 days") == set()
    assert rule_numbers("FPSB Rules, Part F, Rule F-10 Fees") == {"10"}
    assert strip_rule_refs("Fees are waived in some cases (FPSB Rule F-10(g)).") == (
        "Fees are waived in some cases."
    )
    assert guard_failure("Decided in 20 calendar days.", "decided in 20 working days") is not None


def test_agency_premise_only_for_agency_quotes():
    assert CLAIM.premise().endswith(QUOTE)
    other = CLAIM.model_copy(update={"agency": False})
    assert other.premise() == QUOTE


def test_uncited_supported_claims_are_added_unless_they_repeat_the_letter():
    from app.generation import CheckedSentence, uncited_claims

    kept = [
        CheckedSentence(
            text="We decide within 20 working days.", claim_ids=["C1"], kept=True, reason="ok"
        )
    ]
    same_quote_new_detail = CLAIM.model_copy(
        update={"id": "C2", "claim": "Weekends and legal public holidays are not counted."}
    )
    repeat = CLAIM.model_copy(
        update={"id": "C3", "claim": "The Bureau decides within 20 working days."}
    )
    other_agency = CLAIM.model_copy(
        update={"id": "C4", "claim": "Fees above $25 are confirmed in writing.", "agency": False}
    )
    extra = uncited_claims([CLAIM, same_quote_new_detail, repeat, other_agency], kept)
    # C3 repeats the letter; C4 is another agency's rule, which needs the writer's attribution.
    assert [c.id for c in extra] == ["C2"]
