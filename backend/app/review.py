"""Human review: nothing leaves the agency until a person approves it.

The audit log is the source of truth: a request's review state is replayed from its entries,
so the state shown to a reviewer is exactly what the log can prove.

    proposed --edit--> pending_review (new letter) --approve--> approved (final)
        \\--approve--> approved          \\--reject--> rejected (final)
"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.audit import AuditLog, text_hash
from app.redaction import redact

FINAL = {"approved", "rejected"}


class ReviewAction(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    action: Literal["approve", "edit", "reject"]
    letter: str | None = Field(None, max_length=20000)
    note: str = Field("", max_length=2000)

    @model_validator(mode="after")
    def _edit_needs_letter(self) -> "ReviewAction":
        if self.action == "edit" and not (self.letter and self.letter.strip()):
            raise ValueError("an edit must include the edited letter")
        return self


class ReviewState(BaseModel):
    status: Literal["none", "pending_review", "approved", "rejected"] = "none"
    decision: str | None = None
    letter: str | None = None
    redactions: list[dict] = []
    final_letter: str | None = None
    reviewer: str | None = None


class ReviewError(ValueError):
    pass


def proposed_letter(values: dict) -> str | None:
    if values.get("draft"):
        return values["draft"]["letter"]
    return values.get("clarification")


def _letter_payload(letter: str) -> dict:
    redacted, found = redact(letter)
    return {
        "letter": redacted,
        "letter_sha256": text_hash(redacted),
        "redactions": [r.model_dump(exclude={"text"}) for r in found],
    }


def open_review(log: AuditLog, request_id: str, text: str, values: dict) -> ReviewState:
    """Log the request and the system's proposal (with proposed redactions)."""
    log.append(request_id, "requester", "received", {"text_sha256": text_hash(text)})
    letter = proposed_letter(values)
    payload = {"decision": values.get("decision")}
    if letter:
        payload |= _letter_payload(letter)
    log.append(request_id, "system", "proposed", payload)
    return review_state(log, request_id)


def review_state(log: AuditLog, request_id: str) -> ReviewState:
    s = ReviewState()
    for e in log.entries(request_id):
        p = e.payload
        if e.action in ("proposed", "edited"):
            s.status = "pending_review"
            s.decision = p.get("decision", s.decision)
            s.letter, s.redactions = p.get("letter"), p.get("redactions", [])
        elif e.action == "approved":
            s.status, s.final_letter, s.reviewer = "approved", s.letter, e.actor
        elif e.action == "rejected":
            s.status, s.reviewer = "rejected", e.actor
    return s


def apply_review(log: AuditLog, request_id: str, act: ReviewAction) -> ReviewState:
    s = review_state(log, request_id)
    if s.status == "none":
        raise ReviewError("nothing to review for this request")
    if s.status in FINAL:
        raise ReviewError(f"request is already {s.status}")
    actor = f"reviewer:{act.reviewer}"
    if act.action == "edit":
        # The reviewer's text is scanned again: a person can reintroduce personal data too.
        log.append(request_id, actor, "edited", _letter_payload(act.letter) | {"note": act.note})
    elif act.action == "approve":
        if not s.letter:
            raise ReviewError("there is no letter to approve; edit one in first")
        log.append(
            request_id, actor, "approved", {"letter_sha256": text_hash(s.letter), "note": act.note}
        )
    else:
        log.append(request_id, actor, "rejected", {"note": act.note})
    return review_state(log, request_id)
