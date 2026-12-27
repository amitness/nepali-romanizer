"""Peel agglutinative Nepali nominal suffixes off Devanagari words."""

from __future__ import annotations

from .text import HALANT, count_units

CASE_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("द्वारा", "dwara"),
    ("देखि", "dekhi"),
    ("बाट", "bata"),
    ("सम्म", "samma"),
    ("तर्फ", "tarfa"),
    ("तिर", "tira"),
    ("सँग", "sanga"),
    ("सित", "sita"),
    ("लाई", "lai"),
    ("माथि", "mathi"),
    ("भित्र", "bhitra"),
    ("बाहिर", "bahira"),
    ("बीच", "bich"),
    ("पछि", "pachhi"),
    ("सहित", "sahit"),
    ("पूर्ण", "purna"),
    ("मै", "mai"),
    ("मा", "ma"),
    ("को", "ko"),
    ("का", "ka"),
    ("की", "ki"),
    ("ले", "le"),
)

STACKABLE_INNER_CASES: tuple[tuple[str, str], ...] = (
    ("सँग", "sanga"),
    ("सम्म", "samma"),
    ("भित्र", "bhitra"),
    ("बाहिर", "bahira"),
    ("माथि", "mathi"),
    ("बाट", "bata"),
    ("देखि", "dekhi"),
    ("तिर", "tira"),
    ("तर्फ", "tarfa"),
    ("पछि", "pachhi"),
    ("अघि", "aghi"),
    ("बासी", "basi"),
    ("वासी", "wasi"),
    ("सहित", "sahit"),
    ("पूर्ण", "purna"),
)

PLURAL_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("हरू", "haru"),
    ("हरु", "haru"),
)

_HALANT_ALLOWED_CASES = frozenset(("मा", "को", "का", "की", "ले", "लाई", "बाट", "सँग"))
_STACKABLE_OUTER_CASES = frozenset(("को", "का", "की", "ले", "लाई", "मा"))

# False-split guards for common native words and Sanskrit participles.
_MA_FALSE_STEMS = frozenset(("महि", "प्रति", "गरि", "अन्ति", "उत्त", "सिने", "पर", "चर", "प्रथ", "तमा", "क्ष"))
_SITA_ALLOWED_STEMS = frozenset((
    "तिमी", "उनी", "हामी", "तपाईं", "तपाईँ", "उस", "यस", "जस", "त्यस",
    "कस", "सबै", "कोही", "राम", "पैसा", "समय",
))
_LE_FALSE_STEMS = frozenset((
    "कहि", "जहि", "अहि", "पहि", "उहि", "तै", "मै", "सबै", "दुवै", "कति", "यति", "उति", "त्यति",
))


def peel_nominal_suffixes(word: str) -> tuple[str, tuple[str, ...]] | None:
    """Peel layered Nepali suffixes following Stem + [Plural] + [Inner Case] + [Outer Case].

    For example, 'भारतसँगको' splits into ('भारत', ('sanga', 'ko')) and 'अफिसबाट'
    splits into ('अफिस', ('bata',)). Returns None if no valid suffix can be peeled
    or if a false-split guard triggers (such as 'महिमा' or 'कहिले').
    """
    stem = word
    suffixes: list[str] = []

    if stem.endswith("सँगै") and len(stem) > 4:
        cand = stem[:-4]
        if count_units(cand) >= 2 and not cand.endswith(HALANT):
            stem = cand
            suffixes.append("sangai")

    if not suffixes:
        for suf, rom in CASE_SUFFIXES:
            if not (stem.endswith(suf) and len(stem) > len(suf)):
                continue
            cand = stem[: -len(suf)]
            if cand.endswith(HALANT):
                # Allow stripping a stray halant on loanword stems (e.g. प्रोजेक्ट्मा -> प्रोजेक्ट + मा).
                if len(cand) >= 4 and count_units(cand[:-1]) >= 2 and suf in _HALANT_ALLOWED_CASES:
                    cand = cand[:-1]
                else:
                    continue
            if count_units(cand) < 2:
                continue
            if suf == "मा" and cand in _MA_FALSE_STEMS:
                continue
            if suf == "मै" and (len(cand) <= 2 or cand == "एकद"):
                continue
            if suf == "सित" and cand not in _SITA_ALLOWED_STEMS and not cand.endswith(("हरू", "हरु")):
                continue
            if suf == "ले" and cand in _LE_FALSE_STEMS:
                continue

            stem = cand
            suffixes.append(rom)

            if suf in _STACKABLE_OUTER_CASES:
                for in_suf, in_rom in STACKABLE_INNER_CASES:
                    if stem.endswith(in_suf) and len(stem) > len(in_suf):
                        inner_cand = stem[: -len(in_suf)]
                        if count_units(inner_cand) >= 2 and not inner_cand.endswith(HALANT):
                            stem = inner_cand
                            suffixes.append(in_rom)
                            break
            break

    for suf, rom in PLURAL_SUFFIXES:
        if stem.endswith(suf) and len(stem) > len(suf):
            cand = stem[: -len(suf)]
            if count_units(cand) >= 2 and not cand.endswith(HALANT):
                stem = cand
                suffixes.append(rom)
                break

    if not suffixes:
        return None
    suffixes.reverse()
    return stem, tuple(suffixes)
