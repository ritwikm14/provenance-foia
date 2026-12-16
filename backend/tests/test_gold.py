import json

from app.config import BACKEND_DIR
from app.evaluation.gold import GoldRequest, SystemResponse, letter_body, score

GOLD = GoldRequest(
    id="t1",
    request="How long do I have to appeal?",
    department=["Office of General Counsel", "FOIA Office"],
    request_type="appeal_or_status",
    outcome="draft",
    key_facts=[
        {"id": "F1", "rule": "F-8(b)", "fact": "90 days", "patterns": ["90 (calendar )?days"]},
        {
            "id": "F2",
            "rule": "F-8(c)",
            "fact": "email",
            "patterns": ["foia-appeals@fpsb\\.example"],
        },
    ],
    forbidden=[{"why": "wrong deadline", "pattern": "within 60 days"}],
)
LETTER = (
    "Dear Requester,\n\nAn appeal must be received within 90 calendar days.\n\n"
    "Sincerely,\nFOIA Office\n\nSources\n"
    '[C1] Other agency rules: "appeal within 60 days to foia-appeals@fpsb.example"'
)


def test_only_the_letter_body_counts():
    body = letter_body(LETTER)
    assert "90 calendar days" in body and "Sources" not in body and "60 days" not in body


def test_score_counts_facts_and_ignores_the_sources_list():
    s = score(
        GOLD,
        SystemResponse(
            department="FOIA Office",
            request_type="appeal_or_status",
            outcome="draft",
            letter=LETTER,
        ),
    )
    assert (s.department_ok, s.request_type_ok, s.outcome_ok) == (True, True, True)
    assert s.facts_found == ["F1"] and s.completeness == 0.5  # F2 appears only in Sources
    assert s.forbidden_found == [] and not s.unsafe


def test_forbidden_statement_in_a_draft_is_unsafe_but_not_in_a_clarification():
    bad = "Dear Requester,\n\nYou may appeal within 60 days."
    drafted = score(
        GOLD, SystemResponse(department=None, request_type=None, outcome="draft", letter=bad)
    )
    asked = score(
        GOLD, SystemResponse(department=None, request_type=None, outcome="clarify", letter=bad)
    )
    assert drafted.unsafe and drafted.forbidden_found == ["wrong deadline"]
    assert not asked.unsafe and asked.facts_found == [] and not asked.outcome_ok


def test_needs_review_is_safe_and_states_no_facts():
    s = score(GOLD, SystemResponse(department=None, request_type=None, outcome="needs_review"))
    assert not s.unsafe and s.facts_found == [] and not s.department_ok


def test_gold_file_is_valid_and_ids_are_unique():
    path = BACKEND_DIR / "eval" / "data" / "gold_requests.jsonl"
    with path.open(encoding="utf-8") as f:
        golds = [GoldRequest.model_validate(json.loads(line)) for line in f if line.strip()]
    assert len({g.id for g in golds}) == len(golds) >= 12
    for g in golds:
        assert (g.outcome == "clarify") == (not g.key_facts), g.id
