from app.evidence import verify_quote

PASSAGE = (
    "Each agency, upon any request for records, shall determine within 20 days "
    "(excepting Saturdays, Sundays, and legal public holidays) after the receipt of any such "
    "request whether to comply with such request and shall immediately notify the person."
)


def test_exact_quote_returns_source_span():
    m = verify_quote("shall determine within 20 days", PASSAGE)
    assert m.status == "exact"
    assert PASSAGE[m.start : m.end] == m.source_text == "shall determine within 20 days"


def test_whitespace_case_and_curly_quotes_still_exact():
    passage = "The agency’s  decision\nis final in all cases."
    m = verify_quote("The agency's decision is final", passage)
    assert m.status == "exact"
    assert m.source_text == "The agency’s  decision\nis final"


def test_surrounding_quote_marks_and_ellipsis_are_ignored():
    m = verify_quote('"whether to comply with such request..."', PASSAGE)
    assert m.found and m.source_text == "whether to comply with such request"


def test_one_typo_is_near_match_and_shows_the_source_text():
    m = verify_quote("after the reciept of any such request whether to comply", PASSAGE)
    assert m.status == "near"
    assert m.source_text == "after the receipt of any such request whether to comply"


def test_single_digit_change_in_long_quote_shows_the_true_source_number():
    # A near match may pass, but the source's own text is what gets shown and checked for
    # support, so a misquoted number can never reach the draft.
    m = verify_quote(
        "shall determine within 21 days (excepting Saturdays, Sundays, and legal public holidays)",
        PASSAGE,
    )
    if m.found:
        assert "within 20 days" in m.source_text and "21" not in m.source_text


def test_span_never_starts_with_stray_punctuation():
    passage = (
        "Fees are listed above. Requests for a waiver of fees should be made at first submission."
    )
    m = verify_quote(". Requests for a waiver of fees should be made", passage)
    assert m.found and m.source_text.startswith("Requests for a waiver")


def test_span_is_widened_to_whole_words_at_the_start():
    m = verify_quote("ach agency, upon any request for records, shall determine", PASSAGE)
    assert m.found and m.source_text.startswith("Each agency")


def test_span_is_widened_to_whole_words_at_the_end_and_drops_closing_quote_mark():
    # Seen in the silver pilot: the alignment stopped at "appointmen".
    passage = (
        "Officials “do not surrender all rights to personal privacy when they accept a public "
        "appointment.” Courts agree."
    )
    m = verify_quote(
        "do not surrender all rights to personal privacy when they accept a public appointmen",
        passage,
    )
    assert m.found
    assert m.source_text == (
        "do not surrender all rights to personal privacy when they accept a public appointment."
    )


def test_brackets_inside_legal_quotes_are_kept():
    passage = (
        "The court held that “[d]isclosure under FOIA [will not] make that information public.”"
    )
    m = verify_quote("]isclosure under FOIA [will not] make that information public", passage)
    assert m.found and m.source_text.startswith("[d]isclosure under FOIA")


def test_changed_number_is_rejected():
    m = verify_quote("shall determine within 30 working days (excepting weekends)", PASSAGE)
    assert not m.found


def test_fabricated_quote_is_rejected():
    m = verify_quote("agencies must always release all records without exception", PASSAGE)
    assert m.status == "not_found"


def test_quotes_too_short_to_be_meaningful_are_rejected():
    assert verify_quote("the agency", PASSAGE).status == "too_short"
