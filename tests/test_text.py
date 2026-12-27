"""Unit tests for nepali_romanizer.text."""

from __future__ import annotations

from nepali_romanizer.text import (
    count_units,
    detokenize,
    edit_distance,
    is_devanagari_word,
    normalize_devanagari,
    strip_devanagari,
    strip_roman,
    tokenize,
)


def test_normalize_repairs_broken_sequences_and_strips_joiners() -> None:
    assert normalize_devanagari("काठमाडाैं") == "काठमाडौं"
    assert normalize_devanagari("अाज\u200d \u200cएेना") == "आज ऐना"


def test_strip_helpers() -> None:
    assert strip_devanagari("नेपाल! २०२६") == "नेपाल"
    assert strip_roman("Hello, World 123!") == "helloworld"


def test_count_units() -> None:
    assert count_units("नेपाल") == 3
    assert count_units("आज") == 2


def test_tokenize_and_detokenize() -> None:
    toks = tokenize("सन् २०२६ मा नेपाल।")
    assert toks == ["सन्", " ", "२०२६", " ", "मा", " ", "नेपाल", "।"]
    assert is_devanagari_word("नेपाल")
    assert not is_devanagari_word("२०२६")
    assert not is_devanagari_word("।")
    assert detokenize(toks) == "सन् 2026 मा नेपाल."


def test_edit_distance() -> None:
    assert edit_distance("nepal", "nepal") == 0
    assert edit_distance("", "abc") == 3
    assert edit_distance("kitten", "sitting") == 3
