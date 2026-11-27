"""Unit tests for the numeric guard (E4)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cgprr.guard import numeric_guard  # noqa: E402
from cgprr.text import extract_numbers, format_inr  # noqa: E402

HR = "Haryana - Service bond rules, session 2026-27. Bond amount payable in Haryana on breach: INR 10,00,000."
WB = "West Bengal - Service bond rules, session 2026-27. Bond amount payable in West Bengal on breach: INR 5,00,000."


def test_number_present_in_cited_chunk_passes() -> None:
    assert numeric_guard("The Haryana bond is INR 10,00,000 [BOND-HR-2026-27].", {"BOND-HR-2026-27": HR}).ok


def test_number_absent_from_cited_chunk_is_blocked() -> None:
    r = numeric_guard("The Haryana bond is INR 7,50,000 [BOND-HR-2026-27].", {"BOND-HR-2026-27": HR})
    assert not r.ok and r.offending == ["7,50,000"]


def test_incident_1_number_from_uncited_retrieved_chunk_is_blocked() -> None:
    # 5 lakh is in a retrieved chunk (WB) but the answer cites the Haryana notice -> must block
    r = numeric_guard("The Haryana bond is INR 5,00,000 [BOND-HR-2026-27].",
                      {"BOND-HR-2026-27": HR, "BOND-WB-2026-27": WB})
    assert not r.ok


def test_lakh_and_digit_forms_are_the_same_number() -> None:
    assert numeric_guard("Bond: 10 lakh [BOND-HR-2026-27].", {"BOND-HR-2026-27": HR}).ok
    assert extract_numbers("INR 10,00,000")[0].value == extract_numbers("10 lakh")[0].value == 1_000_000


def test_numbers_without_citation_are_blocked() -> None:
    r = numeric_guard("The bond is INR 10,00,000.", {"BOND-HR-2026-27": HR})
    assert not r.ok and "citation" in r.reason


def test_citation_to_unretrieved_source_is_blocked() -> None:
    assert not numeric_guard("INR 10,00,000 [FAKE-DOC].", {"BOND-HR-2026-27": HR}).ok


def test_digits_inside_citation_ids_are_not_claims() -> None:
    assert numeric_guard("See the notice [BOND-HR-2026-27].", {"BOND-HR-2026-27": HR}).ok


def test_multiple_citations_each_number_must_be_covered() -> None:
    both = "Haryana INR 10,00,000 [BOND-HR-2026-27]; West Bengal INR 5,00,000 [BOND-WB-2026-27]."
    assert numeric_guard(both, {"BOND-HR-2026-27": HR, "BOND-WB-2026-27": WB}).ok


def test_answer_without_numbers_passes() -> None:
    assert numeric_guard("I don't have a verified figure for this.", {}).ok


def test_decimal_years_and_indian_format() -> None:
    assert extract_numbers("4.5 years")[0].value == 4.5
    assert format_inr(1140000) == "11,40,000" and format_inr(96000) == "96,000" and format_inr(500) == "500"
