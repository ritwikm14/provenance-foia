import pytest

from app.guards import (
    adds_negation,
    adds_obligation,
    guard_failure,
    numbers_in,
    unsupported_numbers,
)


def test_numbers_match_across_digits_words_and_money_formats():
    assert numbers_in("a fee of $ .15 per page") == {0.15}
    assert numbers_in("ten dollars, or $1,000 for both") == {10.0, 1000.0}
    assert unsupported_numbers("The fee is $0.15 per page.", "at a cost of $ .15 per page") == set()
    assert (
        unsupported_numbers("sealed copies cost ten dollars", "with the DOT seal-US $10") == set()
    )


@pytest.mark.parametrize(
    ("claim", "quote"),
    [
        # From the silver evaluation: all accepted by the NLI model.
        (
            "The FOIA Improvement Act of 6048 set a foreseeable harm standard.",
            "the FOIA Improvement Act of 2016 codified a foreseeable harm standard",
        ),
        (
            "data on FDA-licensed COVID-38 vaccines",
            "data considered by FDA to license COVID-19 vaccines",
        ),
        (
            "Agencies must respond within 40 working days.",
            "Agencies must respond within 20 working days.",
        ),
    ],
)
def test_changed_numbers_are_caught(claim, quote):
    assert unsupported_numbers(claim, quote)
    assert guard_failure(claim, quote).startswith("claim states a number")


def test_pronoun_one_is_not_a_number():
    assert (
        unsupported_numbers(
            "No one may be charged for the first search.", "no requester is charged"
        )
        == set()
    )


@pytest.mark.parametrize(
    ("claim", "quote", "expected"),
    [
        ("A court must uphold redactions in that case.", "a court may uphold redactions", True),
        ("The request must describe the record.", "the request should describe the record", True),
        ("The agency must respond in writing.", "the agency shall respond in writing", False),
        (
            "An agency is required to search other systems.",
            "agency cannot limit its search to one system",
            False,
        ),
        (
            "An agency does not have to search for records.",
            "agency need not search for records",
            False,
        ),
        ("The agency is not required to create records.", "agencies do not create records", False),
    ],
)
def test_obligation_needs_obligation_wording_in_the_quote(claim, quote, expected):
    assert adds_obligation(claim, quote) is expected


@pytest.mark.parametrize(
    ("claim", "quote", "expected"),
    [
        (
            "An agency may not withhold the documents.",
            "release would permit plaintiff to predict the examination",
            True,
        ),
        (
            "A plaintiff cannot take discovery yet.",
            "discovery is inappropriate until the government responds",
            False,
        ),
        (
            "The court will deny discovery if the plaintiff cannot show need.",
            "courts denied discovery when the plaintiff failed to demonstrate need",
            False,
        ),
        ("The agency released the records.", "the agency released the records", False),
    ],
)
def test_negation_needs_negation_wording_in_the_quote(claim, quote, expected):
    assert adds_negation(claim, quote) is expected


def test_faithful_claim_passes_every_guard():
    quote = "Each agency shall determine within 20 days after the receipt of any such request"
    assert (
        guard_failure("Each agency shall decide within 20 days of receiving a request.", quote)
        is None
    )
