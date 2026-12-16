import random

import pytest

from app.evaluation.metrics import (
    bootstrap_ci,
    hit_at,
    paired_diff_ci,
    rank_of,
    reciprocal_rank,
)
from app.evaluation.perturb import change_number, flip_negation, perturb, strengthen_modal
from app.evaluation.silver import lexical_overlap, sample_chunks
from app.models import Chunk


def test_rank_and_hits():
    ranked = ["a", "b", "c", "d"]
    assert rank_of({"c"}, ranked) == 3
    assert rank_of({"z"}, ranked) is None
    assert rank_of({"d", "b"}, ranked) == 2  # first relevant id counts
    assert hit_at(3, 3) == 1.0 and hit_at(3, 2) == 0.0 and hit_at(None, 10) == 0.0
    assert reciprocal_rank(4) == 0.25 and reciprocal_rank(None) == 0.0
    assert reciprocal_rank(11, k=10) == 0.0


def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    values = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1] * 20
    mean, lo, hi = bootstrap_ci(values)
    assert lo < mean < hi and mean == pytest.approx(0.7)
    assert bootstrap_ci(values) == (mean, lo, hi)
    assert bootstrap_ci([1, 1, 1]) == (1.0, 1.0, 1.0)


def test_paired_diff_requires_same_items():
    d, lo, hi = paired_diff_ci([1, 1, 1, 0] * 25, [0, 1, 0, 0] * 25)
    assert d == pytest.approx(0.5) and lo > 0
    with pytest.raises(ValueError):
        paired_diff_ci([1, 0], [1])


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        (
            "An agency must respond within 20 working days.",
            "An agency must respond within 40 working days.",
        ),
        ("The fee is $0.15 per page.", "The fee is $1.15 per page."),
        ("Requesters have ninety days to appeal.", "Requesters have thirty days to appeal."),
    ],
)
def test_change_number(claim, expected):
    class Two(random.Random):
        def choice(self, seq):
            return 2

    assert change_number(claim, Two()) == expected


def test_change_number_skips_citations():
    assert (
        change_number("This is required by 5 U.S.C. 552 and Exemption 6.", random.Random(0)) is None
    )
    assert change_number("See § 16.3 for details.", random.Random(0)) is None


def test_flip_negation_both_ways():
    assert flip_negation("The agency must release the records.") == (
        "The agency must not release the records."
    )
    assert flip_negation("Corporations do not have personal privacy.") == (
        "Corporations do have personal privacy."
    )
    assert flip_negation("Records reasonably described.") is None


def test_flip_negation_skips_places_where_not_breaks_the_sentence():
    # Seen in the first support run: "is not no longer applicable", "are not either".
    assert flip_negation("The exemption is no longer applicable, so records are released.") == (
        "The exemption is no longer applicable, so records are not released."
    )
    assert flip_negation("Copies are either sealed or unsealed.") is None


def test_strengthen_modal():
    assert strengthen_modal("The agency may charge fees.") == "The agency must charge fees."
    assert strengthen_modal("May an agency charge fees?") == "Must an agency charge fees?"
    assert strengthen_modal("The agency may not charge fees.") is None


def test_perturb_returns_only_applicable_edits():
    out = perturb("Requesters may appeal within 90 days.", random.Random(0))
    assert set(out) == {"number", "negation", "modal"}
    assert all(v != "Requesters may appeal within 90 days." for v in out.values())


def _chunk(doc: str, i: int, words: int = 100) -> Chunk:
    return Chunk(
        chunk_id=f"{doc}#{i:04d}",
        doc_id=doc,
        title=doc,
        collection="guidance",
        text=" ".join(["word"] * words),
    )


def test_sample_chunks_covers_every_document_and_is_deterministic():
    chunks = [_chunk("big", i) for i in range(90)] + [_chunk("small", i) for i in range(5)]
    chunks.append(_chunk("small", 99, words=10))  # too short: never sampled
    sample = sample_chunks(chunks, 20, seed=1)
    docs = [c.doc_id for c in sample]
    assert docs.count("small") == 3 and docs.count("big") == 19
    assert "small#0099" not in {c.chunk_id for c in sample}
    assert [c.chunk_id for c in sample_chunks(chunks, 20, seed=1)] == [c.chunk_id for c in sample]


def test_lexical_overlap():
    assert lexical_overlap("appeal deadline", "The appeal deadline is 90 days.") == 1.0
    assert lexical_overlap("fee waiver", "The appeal deadline is 90 days.") == 0.0
