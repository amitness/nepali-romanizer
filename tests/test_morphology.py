"""Unit tests for nepali_romanizer.morphology."""

from __future__ import annotations

import pytest

from nepali_romanizer.morphology import peel_nominal_suffixes


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("अफिसबाट", ("अफिस", ("bata",))),
        ("फ्रेन्डसँग", ("फ्रेन्ड", ("sanga",))),
        ("भारतसँगको", ("भारत", ("sanga", "ko"))),
        ("फूलहरूलाई", ("फूल", ("haru", "lai"))),
        ("सुपरमार्केटबाहिरको", ("सुपरमार्केट", ("bahira", "ko"))),
        ("प्रोजेक्ट्मा", ("प्रोजेक्ट", ("ma",))),
    ],
)
def test_peel_nominal_suffixes(word: str, expected: tuple[str, tuple[str, ...]]) -> None:
    assert peel_nominal_suffixes(word) == expected


@pytest.mark.parametrize("word", ["महिमा", "विकसित", "कहिले", "एकदमै"])
def test_false_split_guards(word: str) -> None:
    assert peel_nominal_suffixes(word) is None
