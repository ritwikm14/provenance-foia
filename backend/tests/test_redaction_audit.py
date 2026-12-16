import sqlite3

import pytest

from app.audit import AuditLog
from app.redaction import find_pii, redact
from app.review import ReviewAction


def kinds(text: str) -> list[str]:
    return [r.kind for r in find_pii(text)]


def test_finds_personal_data():
    assert kinds("SSN 123-45-6789, phone (617) 555-0142.") == ["ssn", "phone"]
    assert kinds("She lives at 42 Elm Street, Riverton.") == ["street_address"]
    assert kinds("Email jane.doe@gmail.com today.") == ["email"]
    assert kinds("Born on March 3, 1980 in Ohio.") == ["date_of_birth"]


def test_keeps_the_agencys_own_contact_details_and_ordinary_text():
    letter = (
        "Write to foia-appeals@fpsb.example or FOIA Office, 1200 Example Avenue NW, Suite 400. "
        "We decide within 20 working days; fees are $0.10 per page under 5 U.S.C. 552(b)(6)."
    )
    assert find_pii(letter) == []


def test_redact_replaces_spans_with_the_exemption():
    text, found = redact("Call 617-555-0142 or write jane@gmail.com.")
    assert text == "Call [REDACTED (b)(6)] or write [REDACTED (b)(6)]."
    assert [r.kind for r in found] == ["phone", "email"]


def test_audit_chain_detects_edits_and_deletions(tmp_path):
    db = tmp_path / "audit.sqlite"
    log = AuditLog(db)
    for i in range(3):
        log.append("req-1", "system", "proposed", {"n": i})
    assert log.verify()["ok"] and log.verify()["entries"] == 3

    con = sqlite3.connect(db)
    con.execute("UPDATE audit SET payload = '{\"n\": 99}' WHERE seq = 2")
    con.commit()
    assert log.verify() == {"ok": False, "entries": 3, "first_bad_seq": 2, "head": None}

    con.execute("UPDATE audit SET payload = '{\"n\": 1}' WHERE seq = 2")
    con.execute("DELETE FROM audit WHERE seq = 2")
    con.commit()
    assert log.verify()["first_bad_seq"] == 3


def test_edit_requires_a_letter():
    with pytest.raises(ValueError):
        ReviewAction(reviewer="ana", action="edit")
