"""Turn a faithful (quote, claim) pair into claims the quote does NOT support.

Every perturbation is a deterministic text edit, so its label is known without an LLM:
- number:   change a number in the claim (20 -> 30). Contradicts the quote.
- negation: add or remove "not" after the first modal or auxiliary verb. Contradicts it.
- modal:    "may" -> "must" (permission becomes obligation). Not supported.
- swap:     pair the claim with a quote from another chunk. Not supported (unless the two
            passages happen to say the same thing, which is why the near-topic swap is
            reported separately from the random one).
A perturbation returns None when it does not apply to the claim.
"""

import random
import re

NUMBER_WORDS = {
    "two": "three",
    "three": "five",
    "five": "ten",
    "six": "nine",
    "ten": "fifteen",
    "fifteen": "thirty",
    "twenty": "thirty",
    "thirty": "sixty",
    "sixty": "ninety",
    "ninety": "thirty",
}
# Numbers inside legal citations (5 U.S.C. 552, § 16.3, Exemption 7) are skipped: changing
# them makes a different claim, but not a clean contradiction of the quote.
_NUMBER = re.compile(
    r"(?<![§.\d])(?<!§ )(?<!Exemption )(?<!section )(?<!Section )(?<!U\.S\.C\. )(?<!C\.F\.R\. )(?<!part )(?<!pt\. )\b(\d{1,4}(?:,\d{3})*(?:\.\d+)?)\b(?![.\d]*\s*(?:U\.S\.C|C\.F\.R|F\.\d|F\. Supp))"
)
_WORD_NUMBER = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)
_AUX = re.compile(
    r"\b(must|may|shall|will|can|should|is|are|was|were|does|do|has|have)\b(\s+not\b)?",
    re.IGNORECASE,
)
_MAY = re.compile(r"\bmay\b(?!\s+not\b)", re.IGNORECASE)


def _keep_case(old: str, new: str) -> str:
    return new.capitalize() if old[:1].isupper() else new


def change_number(claim: str, rng: random.Random) -> str | None:
    m = _NUMBER.search(claim)
    if m:
        raw = m.group(1)
        value = float(raw.replace(",", ""))
        new = value * rng.choice([2, 3]) if value >= 1 else value + 1
        text = f"{new:,.2f}" if "." in raw else f"{int(new):,}" if "," in raw else str(int(new))
        return claim[: m.start(1)] + text + claim[m.end(1) :]
    m = _WORD_NUMBER.search(claim)
    if m:
        word = m.group(1)
        return (
            claim[: m.start(1)] + _keep_case(word, NUMBER_WORDS[word.lower()]) + claim[m.end(1) :]
        )
    return None


# Adding "not" before these gives broken text ("is not no longer", "are not either"),
# which would test grammar rather than the support check.
_NO_NOT_BEFORE = re.compile(r"\s+(no|not|never|neither|either|nor|none|only|also)\b", re.IGNORECASE)


def flip_negation(claim: str) -> str | None:
    for m in _AUX.finditer(claim):
        if m.group(2):  # "must not" -> "must"
            return claim[: m.end(1)] + claim[m.end(2) :]
        if not _NO_NOT_BEFORE.match(claim, m.end(1)):
            return claim[: m.end(1)] + " not" + claim[m.end(1) :]
    return None


def strengthen_modal(claim: str) -> str | None:
    m = _MAY.search(claim)
    if not m:
        return None
    return claim[: m.start()] + _keep_case(m.group(0), "must") + claim[m.end() :]


def perturb(claim: str, rng: random.Random) -> dict[str, str]:
    """All perturbations that apply to the claim, by name."""
    out = {
        "number": change_number(claim, rng),
        "negation": flip_negation(claim),
        "modal": strengthen_modal(claim),
    }
    return {k: v for k, v in out.items() if v is not None and v != claim}
