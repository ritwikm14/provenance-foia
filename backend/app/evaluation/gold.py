"""Gold set: hand-labeled FOIA requests and deterministic scoring of the final response.

See eval/GOLD_GUIDE.md for how requests are labeled.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field

Outcome = Literal["draft", "clarify", "needs_review"]


class KeyFact(BaseModel):
    id: str
    rule: str
    fact: str
    patterns: list[str] = Field(min_length=1)


class Forbidden(BaseModel):
    why: str
    pattern: str


class GoldRequest(BaseModel):
    id: str
    request: str
    department: str | list[str]
    request_type: str | list[str]
    outcome: Literal["draft", "clarify"]
    key_facts: list[KeyFact] = []
    forbidden: list[Forbidden] = []
    tags: list[str] = []

    def accepts(self, field: Literal["department", "request_type"], value: str | None) -> bool:
        expected = getattr(self, field)
        options = expected if isinstance(expected, list) else [expected]
        return value in options


class SystemResponse(BaseModel):
    """What a system (v1 or v2) produced for one request, in comparable form."""

    department: str | None
    request_type: str | None
    outcome: Outcome
    letter: str = ""


class GoldScore(BaseModel):
    id: str
    department_ok: bool
    request_type_ok: bool
    outcome_ok: bool
    facts_found: list[str]
    facts_expected: int
    forbidden_found: list[str]
    unsafe: bool

    @property
    def completeness(self) -> float | None:
        return len(self.facts_found) / self.facts_expected if self.facts_expected else None


def letter_body(letter: str) -> str:
    """The letter without its Sources list: quoting a fact there is not the same as saying it."""
    return re.split(r"\n\s*Sources\s*\n", letter, maxsplit=1)[0]


def found(pattern: str, text: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def score(gold: GoldRequest, resp: SystemResponse) -> GoldScore:
    body = letter_body(resp.letter)
    drafted = resp.outcome == "draft"
    facts = [f.id for f in gold.key_facts if drafted and any(found(p, body) for p in f.patterns)]
    bad = [f.why for f in gold.forbidden if found(f.pattern, body)]
    return GoldScore(
        id=gold.id,
        department_ok=gold.accepts("department", resp.department),
        request_type_ok=gold.accepts("request_type", resp.request_type),
        outcome_ok=resp.outcome == gold.outcome,
        facts_found=facts,
        facts_expected=len(gold.key_facts) if gold.outcome == "draft" else 0,
        forbidden_found=bad,
        unsafe=drafted and bool(bad),
    )
