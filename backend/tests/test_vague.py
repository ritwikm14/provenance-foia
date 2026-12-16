import json

import pytest

from app.config import settings
from app.understanding import looks_vague


@pytest.mark.parametrize(
    "text",
    [
        "send me all your records about toys",
        "I need all emails from the Bureau.",
        "Can you send me the report?",
        "everything about employee misconduct",
    ],
)
def test_vague_requests(text):
    assert looks_vague(text)


@pytest.mark.parametrize(
    "text",
    [
        "Please provide the inspection reports for the Model K2 stroller, January 2024 to June 2025.",
        "I would like a copy of contract FPSB-C-2025-0117 with Apex Testing Labs.",
        "Can the FPSB tell me whether my neighbor has ever filed a complaint about a product?",
        "I used to work at the Bureau. How can I get a copy of my own personnel file?",
        "I want all correspondence between the FPSB and Kiddo Wheels Inc. from 2023 to 2025.",
    ],
)
def test_specific_requests_and_questions(text):
    assert not looks_vague(text)


def test_no_gold_request_that_should_be_drafted_looks_vague():
    path = settings.data_dir.parent / "eval" / "data" / "gold_requests.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    flagged = [r["id"] for r in rows if r["outcome"] == "draft" and looks_vague(r["request"])]
    assert flagged == []
