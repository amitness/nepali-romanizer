"""Devanagari normalization, tokenization, and basic string helpers."""

from __future__ import annotations

import re
import unicodedata

HALANT = "्"

CONSONANTS: frozenset[str] = frozenset(
    "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह"
)

INDEP_VOWELS: frozenset[str] = frozenset("अआइईउऊऋएऐओऔ")

DEV_WORD_RE = re.compile(r"[\u0900-\u0963\u0970-\u097f\u200c\u200d]+")
DEV_DIGITS_RE = re.compile(r"[०-९]+")
TOKEN_RE = re.compile(
    r"[\u0900-\u0963\u0970-\u097f\u200c\u200d]+"
    r"|[०-९]+"
    r"|।"
    r"|[^\u0900-\u097f]+"
)
_NON_DEV_RE = re.compile(r"[^\u0900-\u0963\u0970-\u097f]")
_NON_ALPHA_RE = re.compile(r"[^a-z]")

DEV_DIGITS_TABLE = str.maketrans("०१२३४५६७८९", "0123456789")

# Non-standard Nepali font sequences repaired to canonical NFC forms.
_BROKEN_SEQUENCES: tuple[tuple[str, str], ...] = (
    ("ाे", "ो"),
    ("ाै", "ौ"),
    ("अा", "आ"),
    ("एे", "ऐ"),
)


def normalize_devanagari(text: str) -> str:
    """Normalize Devanagari text to clean NFC form.

    Removes invisible joiners (ZWNJ/ZWJ) and repairs broken Nepali font sequences
    such as 'ाे' -> 'ो' and 'अा' -> 'आ' (for example, 'काठमाडाैं' -> 'काठमाडौं').
    """
    s = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    for broken, canonical in _BROKEN_SEQUENCES:
        if broken in s:
            s = s.replace(broken, canonical)
    return s


def strip_devanagari(word: str) -> str:
    """Keep only Devanagari letters and vowel marks from a token."""
    return _NON_DEV_RE.sub("", normalize_devanagari(word))


def strip_roman(word: str) -> str:
    """Keep only lowercase ASCII letters from a Romanized token."""
    return _NON_ALPHA_RE.sub("", word.lower())


def count_units(word: str) -> int:
    """Count Devanagari consonants and independent vowels in a word.

    Used as a quick stem-length check during suffix peeling so short roots don't
    get over-split.
    """
    return sum(1 for ch in word if ch in CONSONANTS or ch in INDEP_VOWELS)


def is_devanagari_word(token: str) -> bool:
    """Return True if the entire token is made of Devanagari word characters."""
    return DEV_WORD_RE.fullmatch(token) is not None


def tokenize(text: str) -> list[str]:
    """Split normalized text into Devanagari words, digits, danda, and other spans.

    Preserves whitespace and punctuation as separate tokens so we can reassemble
    the original formatting after decoding.
    """
    return TOKEN_RE.findall(normalize_devanagari(text))


def detokenize(tokens: list[str]) -> str:
    """Join tokens back into a string, converting Devanagari digits and danda to ASCII.

    For example, '२०२६' becomes '2026' and '।' becomes '.'.
    """
    parts: list[str] = []
    for tok in tokens:
        if tok == "।":
            parts.append(".")
        elif DEV_DIGITS_RE.fullmatch(tok):
            parts.append(tok.translate(DEV_DIGITS_TABLE))
        else:
            parts.append(tok)
    return "".join(parts)


def edit_distance(a: str, b: str) -> int:
    """Compute the Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]
