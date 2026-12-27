"""Joint-Multigram N-gram WFST for Devanagari -> Romanized Nepali transliteration."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from .aligner import EMCharAligner
from .text import strip_devanagari

_PAIR_SEP = "\x1f"
_CTX_SEP = "\x1e"
_BOS = f"^{_PAIR_SEP}^"
_EOS = f"${_PAIR_SEP}$"

# Only allow epsilon deletions on halant and diacritics, never on base consonants.
_ALLOW_EPSILON_CHARS = frozenset("्ँंः़ािीुूेैोौ")


def _encode_pair(dc: str, rc: str) -> str:
    return f"{dc}{_PAIR_SEP}{rc}"


class JointMultigramWFST:
    """N-gram WFST over joint (dev_char, rom_chunk) pairs with Witten-Bell backoff.

    Instead of hand-coding schwa deletion or consonant rules, this model learns
    contextual character-chunk probabilities directly from EM-aligned Nepali word
    pairs. Internally, it stores nested context dicts so saving and loading stays
    fast and compact. Runtime caches are kept in memory only.
    """

    def __init__(self, order: int = 5) -> None:
        self.order = order
        # levels[n] (1 <= n <= order) maps ctx_key -> {encoded_pair: count}.
        self.levels: list[dict[str, dict[str, int]]] = [{} for _ in range(order + 1)]
        self._ctx_totals: list[dict[str, int]] = [{} for _ in range(order + 1)]
        self.dev_emissions: dict[str, list[str]] = {}
        self.total_unigrams: int = 0
        # Transient runtime caches — never serialized.
        self._lp_cache: dict[tuple[tuple[str, ...], str], float] = {}
        self._decode_cache: dict[tuple[str, int], list[tuple[str, float]]] = {}

    def _rebuild_totals(self) -> None:
        self._ctx_totals = [
            {ctx: sum(toks.values()) for ctx, toks in lvl.items()}
            for lvl in self.levels
        ]

    def fit(
        self,
        pair_counts: Counter[tuple[str, str]],
        aligner: EMCharAligner,
        *,
        em_top: int = 16,
        em_min: float = 0.002,
    ) -> JointMultigramWFST:
        """Fit n-gram counts and allowed emissions from EM-aligned word pairs.

        Skips noisy alignments whose average log-likelihood per character falls below
        -3.6, and restricts empty ('') emissions to halant and vowel/nasal marks so
        whole consonants don't get dropped during decoding.
        """
        self.levels = [{} for _ in range(self.order + 1)]
        self.dev_emissions = {}
        self.total_unigrams = 0
        self._lp_cache.clear()
        self._decode_cache.clear()

        dev_em_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)

        for (dw, rw), freq in pair_counts.items():
            ll, path = aligner.viterbi_align(dw, rw)
            if not path or ll / len(dw) < -3.6:
                continue
            encoded = [_encode_pair(dc, rc) for dc, rc in path]
            seq = [_BOS] * (self.order - 1) + encoded + [_EOS]
            for dc, rc in path:
                dev_em_counts[dc][rc] += freq
            for idx in range(self.order - 1, len(seq)):
                tok = seq[idx]
                for n in range(1, self.order + 1):
                    ctx_key = _CTX_SEP.join(seq[idx - n + 1 : idx]) if n > 1 else ""
                    bucket = self.levels[n].get(ctx_key)
                    if bucket is None:
                        self.levels[n][ctx_key] = {tok: freq}
                    else:
                        bucket[tok] = bucket.get(tok, 0) + freq
            self.total_unigrams += freq * (len(path) + 1)

        for dc, rc_map in dev_em_counts.items():
            tot = sum(rc_map.values())
            kept = [
                rc
                for rc, cnt in rc_map.most_common(em_top)
                if (rc != "" or dc in _ALLOW_EPSILON_CHARS)
                and (cnt / tot >= em_min or len(rc_map) <= 4)
            ]
            if not kept:
                kept = [rc for rc, _ in rc_map.most_common(3) if rc != ""] or [
                    rc_map.most_common(1)[0][0]
                ]
            self.dev_emissions[dc] = kept

        self._rebuild_totals()
        return self

    def _prob(self, ctx: tuple[str, ...], tok: str) -> float:
        n = len(ctx) + 1
        if n == 1:
            c = self.levels[1].get("", {}).get(tok, 0)
            return (c + 0.5) / (self.total_unigrams + 1000.0)
        ctx_key = _CTX_SEP.join(ctx)
        tot = self._ctx_totals[n].get(ctx_key, 0)
        if tot == 0:
            return self._prob(ctx[1:], tok)
        tok_map = self.levels[n][ctx_key]
        lam = tot / (tot + len(tok_map))
        c = tok_map.get(tok, 0)
        return lam * (c / tot) + (1.0 - lam) * self._prob(ctx[1:], tok)

    def logp(self, ctx: tuple[str, ...], tok: str) -> float:
        """Return log P(tok | ctx) using interpolated Witten-Bell smoothing."""
        key = (ctx, tok)
        cached = self._lp_cache.get(key)
        if cached is None:
            cached = math.log(max(self._prob(ctx, tok), 1e-12))
            self._lp_cache[key] = cached
        return cached

    def decode_topk(
        self,
        dev_word: str,
        k: int = 5,
        beam_width: int = 20,
    ) -> list[tuple[str, float]]:
        """Decode a Devanagari word with beam search and return the top-K (roman, logp) spellings."""
        w = strip_devanagari(dev_word)
        if not w:
            return [(dev_word, 0.0)]

        cache_key = (w, beam_width)
        cached = self._decode_cache.get(cache_key)
        if cached is not None:
            return cached[:k]

        init_ctx = (_BOS,) * (self.order - 1)
        beam: list[tuple[float, tuple[str, ...], str]] = [(0.0, init_ctx, "")]

        for dc in w:
            emissions = self.dev_emissions.get(dc) or [""]
            next_beam: dict[tuple[tuple[str, ...], str], float] = {}
            for sc, ctx, rom in beam:
                for rc in emissions:
                    tok = _encode_pair(dc, rc)
                    nsc = sc + self.logp(ctx, tok)
                    state = (ctx[1:] + (tok,), rom + rc)
                    prev = next_beam.get(state)
                    if prev is None or nsc > prev:
                        next_beam[state] = nsc
            top = sorted(next_beam.items(), key=lambda x: -x[1])[:beam_width]
            beam = [(sc, st[0], st[1]) for st, sc in top]

        finals: dict[str, float] = {}
        for sc, ctx, rom in beam:
            if not rom:
                continue
            fsc = sc + self.logp(ctx, _EOS)
            prev = finals.get(rom)
            if prev is None or fsc > prev:
                finals[rom] = fsc

        res = sorted(finals.items(), key=lambda x: -x[1])
        self._decode_cache[cache_key] = res
        return res[:k]

    def to_dict(self) -> dict[str, Any]:
        """Export model counts to plain JSON-safe dicts without runtime caches."""
        return {
            "order": self.order,
            "total_unigrams": self.total_unigrams,
            "dev_emissions": self.dev_emissions,
            "levels": self.levels[1:],
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> JointMultigramWFST:
        """Rebuild a WFST from a dict produced by to_dict()."""
        wfst = cls(order=int(state["order"]))
        wfst.total_unigrams = int(state["total_unigrams"])
        wfst.dev_emissions = state["dev_emissions"]
        wfst.levels = [{}] + list(state["levels"])
        wfst._rebuild_totals()
        return wfst
