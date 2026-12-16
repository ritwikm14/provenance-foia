"""Deterministic claim guards that run next to the NLI support check.

The silver evaluation showed the NLI model accepts claims whose numbers were changed
("Act of 2016" -> "Act of 6048"), whose permission became an obligation ("may" -> "must")
or that gained a "not". These are exactly the errors that matter in a FOIA letter, and
they can be checked in code: a claim may not state a number, an obligation or a negation
that its quote does not contain.
"""

import re

_WORD_NUMBERS = {
    # "one" is left out: it is usually a pronoun ("no one", "one of the").
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "forty-five": 45,
    "fifty": 50,
    "sixty": 60,
    "ninety": 90,
    "hundred": 100,
}
_DIGITS = re.compile(r"(?<![\w.])\$?\s?(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?|\.\d+)(?![\d])")
_NUMBER_WORD = re.compile(
    r"\b(" + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True)) + r")\b", re.I
)

_OBLIGATION_CLAIM = re.compile(
    r"\b(must|shall|required|requires|require|obligated|obliged|mandatory|has to|have to)\b", re.I
)
# Quote wording that can ground an obligation: a prohibition ("cannot limit its search")
# grounds "is required to search further", and legal texts speak of burdens and duties.
_OBLIGATION_QUOTE = re.compile(
    r"\b(must|shall|required|requires|require|requirement|obligat\w*|mandatory|has to|have to|"
    r"needs? to|need not|necessary|will|(?:is|are) to|cannot|may not|prohibit\w*|burden|duty|duties|"
    r"responsib\w*)\b",
    re.I,
)
_NEGATION_CLAIM = re.compile(r"\b(not|no|never|cannot|none|neither|nor|without)\b|n't\b", re.I)
# Legal texts often negate without "not": "failed to show", "forgo discovery", "denied".
_NEGATION_QUOTE = re.compile(
    r"\b(not|no|never|cannot|none|neither|nor|without|nothing|unless|until|absent|"
    r"fail\w*|lack\w*|refus\w*|reject\w*|den(?:y|ied|ies|ial)|forgo\w*|prohibit\w*|"
    r"preclud\w*|barred|inappropriate|improper\w*|unable|insufficient|exclud\w*|"
    r"exempt\w*|withh\w*|only)\b|n't\b|\bun\w+",
    re.I,
)


def numbers_in(text: str) -> set[float]:
    found = {float(m.group(1).replace(",", "")) for m in _DIGITS.finditer(text)}
    found |= {float(_WORD_NUMBERS[m.group(1).lower()]) for m in _NUMBER_WORD.finditer(text)}
    return found


def unsupported_numbers(claim: str, quote: str) -> set[float]:
    """Numbers stated in the claim that the quote does not contain (in digits or words)."""
    return numbers_in(claim) - numbers_in(quote)


# "does not have to", "is not required": a negated obligation states no obligation.
_NEGATED_OBLIGATION = re.compile(
    r"\b(?:not|no longer|never)\s+(?:\w+\s+)?(?:have to|has to|required|obligated|obliged)\b|"
    r"n't\s+(?:\w+\s+)?(?:have to|has to|required)\b",
    re.I,
)


def adds_obligation(claim: str, quote: str) -> bool:
    stated = _OBLIGATION_CLAIM.search(_NEGATED_OBLIGATION.sub(" ", claim))
    return bool(stated) and not _OBLIGATION_QUOTE.search(quote)


def adds_negation(claim: str, quote: str) -> bool:
    return bool(_NEGATION_CLAIM.search(claim)) and not _NEGATION_QUOTE.search(quote)


_DAY_UNIT = re.compile(r"\b(calendar|working|business)\s+days?\b", re.I)


def day_units(text: str) -> set[str]:
    return {"working" if u.lower() == "business" else u.lower() for u in _DAY_UNIT.findall(text)}


def changes_day_unit(claim: str, quote: str) -> set[str]:
    """Day units ("calendar", "working") the claim uses where the quote uses a different one.

    The NLI model accepts "20 calendar days" against "20 working days" (e = 0.96), and the number
    guard cannot see it because the number matches.
    """
    in_quote = day_units(quote)
    return day_units(claim) - in_quote if in_quote else set()


# "Under FPSB Rule F-5(b)," / "(FPSB Rule F-5(b))": the letter's own citation of a rule.
_RULE_REF = r"(?:FPSB\s+)?Rules?\s+F-(\d+)(?:\([a-z0-9]+\))*"
_LEADING_REF = re.compile(
    rf"^(?:Under|Per|Pursuant to|According to|As provided (?:in|by))\s+{_RULE_REF},?\s*", re.I
)
_INLINE_REF = re.compile(rf"\s*\(\s*{_RULE_REF}\s*\)|,?\s*(?:under|per)\s+{_RULE_REF}", re.I)


def rule_numbers(text: str) -> set[str]:
    return set(re.findall(r"\bRules?\s+F-(\d+)\b", text, re.I))


def strip_rule_refs(text: str) -> str:
    """Remove the letter's own rule citations so the NLI model judges only the statement.

    "Under FPSB Rule F-5(b), the FPSB decides within 20 working days." scores e = 0.000 against
    the rule's own text, because the label is not in the quote. Whether the rule number is right
    is checked separately, against the cited sources.
    """
    stripped = _INLINE_REF.sub("", _LEADING_REF.sub("", text.strip()))
    return stripped[:1].upper() + stripped[1:]


def guard_failure(claim: str, quote: str, allowed_numbers_from: str = "") -> str | None:
    """The first guard the claim fails, as a reviewer-readable reason, or None.

    allowed_numbers_from: text whose numbers the claim may also state (a letter may repeat the
    request's own tracking number or page count).
    """
    extra = unsupported_numbers(claim, quote) - numbers_in(allowed_numbers_from)
    if extra:
        shown = ", ".join(f"{n:g}" for n in sorted(extra))
        return f"claim states a number the quote does not ({shown})"
    units = changes_day_unit(claim, quote)
    if units:
        return f"claim counts {'/'.join(sorted(units))} days where the quote does not"
    if adds_obligation(claim, quote):
        return "claim states an obligation the quote does not"
    if adds_negation(claim, quote):
        return "claim adds a negation the quote does not have"
    return None
