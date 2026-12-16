"""Deterministic redaction of personal information in outgoing letters (FOIA Exemption 6).

Rules, not a model: every proposed redaction has a kind and an exemption a reviewer can check,
and nothing is redacted silently. The reviewer sees the proposals and can edit the letter.
The agency's own published contact details are never redacted.
"""

import re

from pydantic import BaseModel

EXEMPTION_6 = "(b)(6)"

_STREET = r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Lane|Ln\.?|Drive|Dr\.?|Boulevard|Blvd\.?|Court|Ct\.?|Way|Place|Pl\.?)"
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("phone", re.compile(r"(?<!\w)(?:\+1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")),
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    (
        "street_address",
        re.compile(
            rf"\b\d{{1,6}}(?:\s+[A-Z][\w'.-]*){{1,4}}\s+{_STREET}(?=[\s,.;:]|$)(?:\s+(?:NW|NE|SW|SE))?"
        ),
    ),
    (
        "date_of_birth",
        re.compile(
            r"\b(?:born(?: on)?|date of birth|DOB)[:\s]+"
            r"(?:\d{1,2}/\d{1,2}/\d{2,4}|[A-Z][a-z]+ \d{1,2}, \d{4}|\d{4}-\d{2}-\d{2})",
            re.I,
        ),
    ),
]
# The agency's published addresses: reserved .example domains and its mailing address.
_PUBLIC = re.compile(r"@(?:[\w-]+\.)*example\b|\b1200 Example Avenue\b", re.I)


class Redaction(BaseModel):
    kind: str
    exemption: str = EXEMPTION_6
    start: int
    end: int
    text: str


def find_pii(text: str) -> list[Redaction]:
    """Proposed redactions, in order, without overlaps (the earlier, longer match wins)."""
    found: list[Redaction] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            if _PUBLIC.search(m.group(0)):
                continue
            found.append(Redaction(kind=kind, start=m.start(), end=m.end(), text=m.group(0)))
    found.sort(key=lambda r: (r.start, -(r.end - r.start)))
    kept: list[Redaction] = []
    for r in found:
        if not kept or r.start >= kept[-1].end:
            kept.append(r)
    return kept


def apply_redactions(text: str, redactions: list[Redaction]) -> str:
    out, pos = [], 0
    for r in sorted(redactions, key=lambda r: r.start):
        out += [text[pos : r.start], f"[REDACTED {r.exemption}]"]
        pos = r.end
    return "".join(out + [text[pos:]])


def redact(text: str) -> tuple[str, list[Redaction]]:
    found = find_pii(text)
    return apply_redactions(text, found), found
