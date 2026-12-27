"""Resolve English loanwords written in Devanagari using NepType and CMUdict lexicons."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from .text import HALANT, edit_distance, normalize_devanagari

PACKAGE_DATA_DIR = Path(__file__).resolve().parent / "data"

EN_ORTHO_RE = re.compile(r"c(?!h)|[qxz]|ck|ea|ae|oe|oa|tion|sion|ight|ough|ould|wh|wr|kn")

_CANON_TRANS = str.maketrans({
    "ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ",
    "श": "स", "ष": "स", "ँ": "ं", "ॉ": "ो", "ॅ": "े",
})
_HOMORGANIC_NASAL_RE = re.compile(r"[ङञण]्(?=[कखगघचछजझटठडढ])")

# Retroflex ट/ड (English /t, d/) kept distinct from dental त/द (native Nepali).
_SKEL_CONS: dict[str, str] = {
    "क": "K", "ख": "K", "ग": "G", "घ": "G",
    "च": "C", "छ": "C", "ज": "J", "झ": "J",
    "ट": "T", "ठ": "T", "त": "t", "थ": "t",
    "ड": "D", "ढ": "D", "द": "d", "ध": "d",
    "न": "N", "ण": "N", "ञ": "N", "ङ": "N", "ं": "N", "ँ": "N",
    "प": "P", "फ": "P", "ब": "B", "भ": "B", "व": "B",
    "म": "M", "य": "Y", "र": "R", "ल": "L",
    "श": "S", "ष": "S", "स": "S", "ह": "H",
}
_INIT_VOW: dict[str, str] = {
    "अ": "A", "आ": "A", "ए": "A", "ऐ": "A", "इ": "A", "ई": "A",
    "उ": "U", "ऊ": "U", "ओ": "O", "औ": "O",
}

# Voiced aspirates and Sanskrit diacritics that never appear in English loanwords.
_NON_ENGLISH_CHARS = frozenset("ँषञणऋृःघझढध")

_FINE_NORM = str.maketrans({
    "ख": "क", "घ": "ग", "छ": "च", "झ": "ज", "ठ": "ट", "ढ": "ड",
    "थ": "त", "ध": "द", "ण": "न", "ञ": "न",
    "श": "स", "ष": "स", "ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ",
    "आ": "अ", "ए": "अ", "ा": "", "्": "", "ँ": "ं", "ॅ": "े", "ॉ": "ो",
})

_FINAL_VOWELS = frozenset(("अ", "ा", "ि", "ु", "े", "ै", "ो", "ौ"))
_VERBAL_INFLECTION_ENDINGS = ("नुस", "नुस्", "एको", "एका", "एकी", "एर")
_NON_LOAN_T_ENDINGS = ("ा", "ो", "ी", "ि", "े", "ै", "बाट", "गट", "पट", "छट")

# Phonological signature of English loanwords in Devanagari (excludes Sanskrit प्र-, ष्ट, र्श).
LOAN_SIGNATURE_RE = re.compile(
    r"(?:[टड]्[रय]|फ्[रल]|ब्[रल]|क्[ल]|ग्[रल]|प्[ल]|[कगचजटडतदपबफमवसशह]्या|्[टड](?:$|[ािीुूेैोौ])"
    r"|र्[जडट](?:$|[ािीुूेैोौ])|ल्[सडटक](?:$|[ािीुूेैोौ])|स्[टड](?:$|[ािीुूेैोौ])"
    r"|[िेो]ङ$|[िेो]ङ्ग$|लङ$|सङ$|फुल$|मेन्ट$|केशन$|नेशन$|बोर्ड$|हेभी$|चर$|टर$|टेड$|डेड$"
    r"|अफिस|फोन|फिल्म|स्कुल|स्कूल|डाक्टर|कम्प्युटर|मोबाइल|मोबाईल|हस्पिटल|पार्टी|बजेट|मार्केट"
    r"|मिडिया|क्लास|गेम|टिम|रोल|हिरो|मुभी|फ्री|ब्लक|ट्राफिक|फ्रेन्ड|प्रोजेक्ट|प्रिन्टर|प्रेसिडेन्ट|प्रब्लम|प्रोपोर्शन"
    r"|लेआउट|स्टाइल|पब्लिक|सोशल|लोकल|युथ|म्युजिक|अवार्ड|डिग्री|रेकर्ड|अप्रिल|अगस्ट|सेप्टेम्बर|फेब्रुअरी|मार्च|ग्यास|ब्याट्री|डिजास्टर|अस्ट्रेलिया|इमोजी)"
)

# Native Nepali words that collide with CMUdict pronunciations.
_NATIVE_GUARDS: frozenset[str] = frozenset({
    "बेर", "तेल", "खेल", "मेल", "जेल", "सेर", "चेन", "पेन", "लेन", "देन", "केन",
    "प्रस्ट", "क्रम", "सिसा", "अग्लो", "रानी", "मार्ग", "गोली", "स्वर", "गुरु", "ग्राम",
    "करियर", "काकी", "चाबी", "रासस", "दङ्गाल", "शिवलिङ्ग", "स्मारीका", "जनकराज", "सनाखत",
    "माटो", "पाटी", "भेरी", "होली", "ब्याज", "असुर", "एक्स",
})
_LOAN_EXEMPT_FROM_GUARDS: frozenset[str] = frozenset({
    "अक्सिजन", "फेसबुक", "अनलाइन", "फुटबल", "क्रिकेट",
})

# High-frequency irregular Nepali spellings and major proper nouns omitted from CMUdict's lowercase vocab.
_CURATED_LOANS: dict[str, str] = {
    "कांग्रेस": "congress", "काङ्ग्रेस": "congress", "काँग्रेस": "congress",
    "प्रेसिडेन्ट": "president", "फुटसल": "futsal", "बलिउड": "bollywood",
    "सङ": "song", "वाक": "walk", "सिट": "seat", "कप": "cup", "आउट": "out",
    "हेल्दी": "healthy", "मिनेट": "minute", "नलेज": "knowledge", "मेयर": "mayor",
    "स्टेरिङ": "steering", "इमोजी": "emoji", "अस्ट्रेलिया": "australia",
    "इन्भारमेन्ट": "environment", "इम्पोटेन्ट": "important", "फ्यामिली": "family",
    "क्वालिटी": "quality", "डिजास्टर": "disaster", "प्रब्लम": "problem",
    "ब्यालेन्स": "balance", "क्यान्सर": "cancer", "स्वीट": "sweet", "साल्टी": "salty",
    "बेकिङ": "baking", "ग्रुप": "group", "टाइम": "time", "वर्क": "work",
    "पार्क": "park", "चार्ज": "charge", "चेक": "check", "फिचर": "feature", "हेभी": "heavy",
    "एड्स": "aids", "लाइसेन्स": "license", "लाइभ": "live", "प्रेस": "press",
    "किलोमिटर": "kilometer", "काउन्टी": "county", "भ्यान": "van", "सेक्रेटरी": "secretary",
    "बोर्ड": "board", "वेस्ट": "west", "बैंक": "bank", "कलेज": "college", "जेनर": "genre",
    "फ्रान्स": "france", "ब्रिटिस": "british", "ब्रिटिश": "british",
    "पेरिस": "paris", "स्पेन": "spain", "इङ्ल्यान्ड": "england", "इंग्ल्यान्ड": "england", "जुलाई": "july",
}


def find_neptype_data_dir(neptype_root: Path | None = None) -> Path | None:
    """Find the NepType engine/data folder.

    Checks an explicit path first, then the NEPTYPE_ROOT environment variable,
    and finally the bundled package data directory.
    """
    candidates: list[Path] = []
    if neptype_root is not None:
        candidates.append(neptype_root)
    else:
        env = os.environ.get("NEPTYPE_ROOT")
        if env:
            candidates.append(Path(env))
        candidates.append(PACKAGE_DATA_DIR / "neptype")

    for root in candidates:
        data_dir = root / "engine" / "data" if (root / "engine" / "data").is_dir() else root
        if (data_dir / "english-nepali.tsv").exists():
            return data_dir
    return None


def _read_wordset(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        ln.strip().lower()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    }


def _read_tsv_ints(path: Path, *, normalize_key: bool = False) -> dict[str, int]:
    result: dict[str, int] = {}
    if not path.exists():
        return result
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#") or "\t" not in ln:
            continue
        parts = ln.split("\t")
        if len(parts) < 2:
            continue
        key = normalize_devanagari(parts[0].strip()) if normalize_key else parts[0].strip().lower()
        try:
            val = int(parts[1])
        except ValueError:
            continue
        result[key] = max(result.get(key, 0), val) if not normalize_key else val
    return result


def load_english_vocab(neptype_root: Path | None = None) -> set[str]:
    """Load English words that don't overlap with common Nepali spellings.

    We use this during training to route code-mixed English pairs into the
    separate code-mix lexicon instead of mixing them into the Nepali WFST.
    """
    data_dir = find_neptype_data_dir(neptype_root)
    if data_dir is None:
        return set()
    common = _read_wordset(data_dir / "english-common-words.txt")
    everyday = _read_wordset(data_dir / "english-everyday-words.txt")
    ambiguous = _read_wordset(data_dir / "english-or-nepali-words.txt")
    return (common | everyday) - ambiguous


def load_english_unigram_prior(neptype_root: Path | None = None) -> dict[str, float]:
    """Load mild English unigram weights from english-suggestions.tsv.

    Gives unseen English loanwords a small boost in the word language model so
    the decoder doesn't over-penalize them.
    """
    data_dir = find_neptype_data_dir(neptype_root)
    if data_dir is None:
        return {}
    freq = _read_tsv_ints(data_dir / "english-suggestions.tsv")
    return {
        word: (score - 60) * 0.25
        for word, score in freq.items()
        if word.isalpha() and len(word) >= 2 and score >= 65
    }


def is_english_pair(dev_word: str, rom_word: str, en_vocab: set[str]) -> bool:
    """Return True if a (Devanagari, Roman) pair looks like an English or code-mixed word."""
    del dev_word
    return (len(rom_word) >= 3 and rom_word in en_vocab) or bool(EN_ORTHO_RE.search(rom_word))


def canonical_loan_key(dev: str) -> str:
    """Normalize Devanagari spelling variations that don't change English pronunciation.

    Collapses long/short vowels ('स्कूल' == 'स्कुल'), s/sh ('फ्रेश' == 'फ्रेस'),
    homorganic nasals ('लिंक' == 'लिङ्क'), and Nepali epenthetic 'य' in diphthongs
    like '-ia' and '-ile'.
    """
    w = normalize_devanagari(dev).translate(_CANON_TRANS)
    if w.endswith("िङ्ग"):
        w = w[:-2]
    elif w.endswith("िंग"):
        w = w[:-2] + "ङ"
    w = _HOMORGANIC_NASAL_RE.sub("ं", w)
    w = w.replace("िया", "िअ").replace("िय", "िअ")
    w = w.replace("ायल", "ाइल").replace("ेयर", "ेर")
    return w


def phonetic_skeleton(dev: str) -> str:
    """Build a coarse consonant-class skeleton for fuzzy loanword matching.

    Keeps retroflex ट/ड (English /t, d/) separate from dental त/द (native Nepali)
    and only collapses halant-linked geminates, so consonants separated by a vowel
    stay distinct (for example, 'मेमोरियल' -> 'MMRL').
    """
    w = canonical_loan_key(dev).replace("िअ", "ि").replace("्या", "").replace("्य", "")
    out: list[str] = []
    for i, ch in enumerate(w):
        if i == 0 and ch in _INIT_VOW:
            out.append(_INIT_VOW[ch])
        elif ch in _SKEL_CONS:
            c = _SKEL_CONS[ch]
            if not (out and out[-1] == c and i > 0 and w[i - 1] == HALANT):
                out.append(c)
    return "".join(out)


def _fine_norm(dev: str) -> str:
    return (
        canonical_loan_key(dev)
        .replace("िअ", "ि")
        .replace("्या", "")
        .replace("्य", "")
        .translate(_FINE_NORM)
    )


class LoanwordResolver:
    """Two-tier Devanagari -> English loanword lookup backed by NepType lexicons.

    Tier 1 (lookup_exact) matches after canonical normalization, which is safe to
    run before suffix peeling. Tier 2 (lookup) falls back to consonant-skeleton
    fuzzy matching with strict phonological guards to avoid false positives on
    native Nepali words.
    """

    def __init__(
        self,
        canon_map: dict[str, str],
        canon_score: dict[str, int],
        skel_index: dict[str, list[tuple[int, str, str]]],
        native_devs: frozenset[str],
        trusted: dict[str, int],
        curated: dict[str, str],
    ) -> None:
        self.canon_map = canon_map
        self.canon_score = canon_score
        self.skel_index = skel_index
        self.native_devs = native_devs
        self.trusted = trusted
        self.curated = curated
        self._cache: dict[str, str | None] = {}

    @classmethod
    def empty(cls) -> LoanwordResolver:
        return cls({}, {}, {}, frozenset(), {}, {})

    @classmethod
    def load(cls, neptype_root: Path | None = None) -> LoanwordResolver:
        data_dir = find_neptype_data_dir(neptype_root)
        if data_dir is None:
            return cls.empty()

        en_nep_path = data_dir / "english-nepali.tsv"
        en_sugg_path = data_dir / "english-suggestions.tsv"
        if not (en_nep_path.exists() and en_sugg_path.exists()):
            return cls.empty()

        en_freq = _read_tsv_ints(en_sugg_path)
        en_common = _read_wordset(data_dir / "english-common-words.txt")
        en_everyday = _read_wordset(data_dir / "english-everyday-words.txt")
        en_or_nep = _read_wordset(data_dir / "english-or-nepali-words.txt")
        en_vocab = (en_common | en_everyday) - en_or_nep

        native_csp_romans: set[str] = set()
        native_csp_devs: set[str] = set()
        en_csp_pairs: dict[str, str] = {}
        csp_path = data_dir / "common-spelling-preferences.json"
        if csp_path.exists():
            csp = json.loads(csp_path.read_text(encoding="utf-8")).get("spellings", {})
            for rom, devs in csp.items():
                if not devs:
                    continue
                d0 = normalize_devanagari(devs[0])
                if rom in en_vocab and len(rom) >= 3:
                    en_csp_pairs[d0] = rom
                else:
                    native_csp_romans.add(rom)
                    native_csp_devs.add(d0)
            native_csp_devs -= set(en_csp_pairs)

        trusted = _read_tsv_ints(data_dir / "trusted-words.tsv", normalize_key=True)
        native_guards = frozenset((native_csp_devs | _NATIVE_GUARDS) - _LOAN_EXEMPT_FROM_GUARDS)

        canon_map: dict[str, str] = {}
        canon_score: dict[str, int] = {}
        skel_index: dict[str, list[tuple[int, str, str]]] = {}

        for ln in en_nep_path.read_text(encoding="utf-8").splitlines():
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split("\t")
            if len(parts) < 2:
                continue
            en = parts[0].strip().lower()
            dev = normalize_devanagari(parts[1].strip())
            if len(en) < 3 or not en.isalpha() or en not in en_vocab:
                continue
            if en in native_csp_romans or dev in native_guards:
                continue

            sc = en_freq.get(en, 0)
            if en in en_everyday:
                sc = max(sc, 86)
            elif sc <= 20:
                sc = 66  # Sentinel 20 in gwordlist for common words (college, memorial, center).
            if sc < 55:
                continue
            if en == "center":
                sc = max(sc, 84)

            ck = canonical_loan_key(dev)
            prev_sc = canon_score.get(ck, -1)
            prev_en = canon_map.get(ck, "")
            if sc > prev_sc or (sc == prev_sc and len(en) < len(prev_en)):
                canon_map[ck] = en
                canon_score[ck] = sc

            sk = phonetic_skeleton(dev)
            if len(sk) >= 4:
                skel_index.setdefault(sk, []).append((sc, en, dev))

        for dev, en in en_csp_pairs.items():
            ck = canonical_loan_key(dev)
            canon_map[ck] = en
            canon_score[ck] = 95

        for entries in skel_index.values():
            entries.sort(key=lambda x: (-x[0], len(x[1])))

        for dev, en in _CURATED_LOANS.items():
            ck = canonical_loan_key(dev)
            canon_map[ck] = en
            canon_score[ck] = 98

        return cls(canon_map, canon_score, skel_index, native_guards, trusted, dict(_CURATED_LOANS))

    def lookup_exact(self, dev: str) -> str | None:
        """Look up a Devanagari word by its canonical form (Tier 1).

        Safe to call before suffix peeling because it only accepts curated hits or
        canonical matches that pass frequency and native-Nepali guards.
        """
        w = normalize_devanagari(dev)
        if w in self.curated:
            return self.curated[w]
        if not self.canon_map or w in self.native_devs or any(c in _NON_ENGLISH_CHARS for c in w):
            return None
        ck = canonical_loan_key(w)
        if ck not in self.canon_map:
            return None

        sc = self.canon_score[ck]
        has_sig = bool(LOAN_SIGNATURE_RE.search(w))
        wf = self.trusted.get(w, 0)
        if len(w) >= 4:
            if sc < 62 and not has_sig:
                return None
            has_en_t = "ट" in w and not w.endswith(_NON_LOAN_T_ENDINGS)
            if wf >= 100 and sc < 74 and not (has_sig or has_en_t):
                return None
            if len(w) == 4 and sc < 72 and not (has_sig or has_en_t):
                return None
            return self.canon_map[ck]
        if has_sig or (sc >= 74 and wf < 12):
            return self.canon_map[ck]
        return None

    def lookup(self, dev: str) -> str | None:
        """Look up an English loanword using exact matching first, then fuzzy skeleton matching.

        Results are memoized in memory for fast repeated lookups.
        """
        w = normalize_devanagari(dev)
        if w in self._cache:
            return self._cache[w]
        res = self._lookup_uncached(w)
        self._cache[w] = res
        return res

    def _lookup_uncached(self, w: str) -> str | None:
        exact_hit = self.lookup_exact(w)
        if exact_hit is not None:
            return exact_hit
        if (
            not self.skel_index
            or len(w) < 5
            or w in self.native_devs
            or any(c in _NON_ENGLISH_CHARS for c in w)
            or w.endswith(_VERBAL_INFLECTION_ENDINGS)
        ):
            return None

        has_sig = bool(LOAN_SIGNATURE_RE.search(w))
        wf = self.trusted.get(w, 0)
        if w.startswith("प्र") and wf >= 10:
            return None
        if wf >= 100 and not has_sig:
            return None

        sk = phonetic_skeleton(w)
        if len(sk) < 4:
            return None

        cands: list[tuple[int, str, str, bool]] = [
            (sc, en, dc, False) for sc, en, dc in self.skel_index.get(sk, ())
        ]
        if "J" in sk[1:]:
            sk_js = sk[0] + sk[1:].replace("J", "S")
            cands.extend((sc, en, dc, True) for sc, en, dc in self.skel_index.get(sk_js, ()))
        if not cands:
            return None

        ck_w = canonical_loan_key(w)
        fn_w = _fine_norm(w)
        fn_w_js = fn_w[0] + fn_w[1:].replace("ज", "स") if len(fn_w) > 1 else fn_w
        w_onset_cl = len(w) >= 2 and w[1] == HALANT
        w_has_reph = "र्" in w
        w_has_u = "ु" in ck_w
        w_has_sh = "श" in w
        w_ends_ng = w.endswith(("ङ", "ङ्ग"))
        w_fin_v = ck_w[-1] in _FINAL_VOWELS

        best: tuple[tuple[int, int, int], str] | None = None
        for sc, en, dev_cmu, is_js in cands[:20]:
            if sc < 65:
                continue
            if w_has_sh and "श" not in dev_cmu:
                continue
            if w_ends_ng != dev_cmu.endswith(("ङ", "ङ्ग")):
                continue
            if w_onset_cl != (len(dev_cmu) >= 2 and dev_cmu[1] == HALANT):
                continue
            if w_has_reph != ("र्" in dev_cmu):
                continue
            ck_c = canonical_loan_key(dev_cmu)
            c_fin_v = ck_c[-1] in _FINAL_VOWELS
            if w_fin_v != c_fin_v or (w_fin_v and ck_w[-1] != ck_c[-1]):
                continue
            if w_has_u and ("ु" not in ck_c and "ो" not in ck_c and "्य" not in dev_cmu):
                continue

            fn_c = _fine_norm(dev_cmu)
            if w[0] == "ए" and dev_cmu[0] == "इ" and fn_c.startswith("इ"):
                fn_c = "अ" + fn_c[1:]
            elif w[0] == "इ" and dev_cmu[0] == "ए" and fn_w.startswith("इ"):
                fn_c = "इ" + fn_c[1:]

            dist = edit_distance(fn_w_js if is_js else fn_w, fn_c)
            ratio = dist / max(len(fn_w), len(fn_c), 1)
            max_ratio = 0.20 if (wf >= 20 and not has_sig) else 0.29
            if ratio <= max_ratio:
                rank = (dist, -sc, len(en))
                if best is None or rank < best[0]:
                    best = (rank, en)

        return best[1] if best is not None else None


@lru_cache(maxsize=4)
def default_loanwords(neptype_root: Path | None = None) -> LoanwordResolver:
    """Load and cache the default LoanwordResolver instance."""
    return LoanwordResolver.load(neptype_root)
