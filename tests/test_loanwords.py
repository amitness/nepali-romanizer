"""Unit tests for nepali_romanizer.loanwords."""

from __future__ import annotations

import pytest

from nepali_romanizer.loanwords import (
    LoanwordResolver,
    canonical_loan_key,
    default_loanwords,
    is_english_pair,
    load_english_vocab,
    phonetic_skeleton,
)


@pytest.fixture(scope="module")
def loans() -> LoanwordResolver:
    return default_loanwords()


def test_canonical_and_skeleton() -> None:
    assert canonical_loan_key("स्कूल") == canonical_loan_key("स्कुल")
    assert canonical_loan_key("लिंक") == canonical_loan_key("लिङ्क")
    assert phonetic_skeleton("मेमोरियल") == "MMRL"


def test_exact_and_fuzzy_lookup(loans: LoanwordResolver) -> None:
    assert loans.lookup_exact("अफिस") == "office"
    assert loans.lookup_exact("कलेज") == "college"
    assert loans.lookup("एक्साइटेड") == "excited"
    assert loans.lookup("सेलुलर") == "cellular"


@pytest.mark.parametrize("native", ["खेल", "माटो", "गुरु", "रानी", "गरेको", "भनेर"])
def test_native_nepali_guards(loans: LoanwordResolver, native: str) -> None:
    assert loans.lookup(native) is None


def test_empty_resolver() -> None:
    empty = LoanwordResolver.empty()
    assert empty.lookup("अफिस") is None
    assert empty.lookup_exact("कलेज") is None


def test_is_english_pair() -> None:
    vocab = load_english_vocab()
    assert is_english_pair("अफिस", "office", vocab)
    assert is_english_pair("चेक", "check", vocab)
    assert not is_english_pair("नेपाल", "nepal", vocab)
