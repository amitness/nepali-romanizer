"""Interpolated Kneser-Ney trigram language model."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Protocol


class LanguageModel(Protocol):
    """Protocol for any trigram language model used by ViterbiDecoder."""

    def logp(self, w0: str, w1: str, w2: str) -> float: ...


class KneserNeyLM:
    """Interpolated Kneser-Ney trigram word language model in pure Python.

    Internally, bigrams and trigrams are stored as nested dicts so we can compute
    context totals and unique continuation counts without keeping duplicate tables
    in sync. Lookup caches stay in memory and are never serialized.
    """

    def __init__(self, discount: float = 0.75) -> None:
        self.discount = discount
        self.c1: dict[str, int] = {}
        self.c2: dict[str, dict[str, int]] = {}
        self.c3: dict[str, dict[str, dict[str, int]]] = {}
        self.cont_count: dict[str, float] = {}
        self._ctx2_tot: dict[str, int] = {}
        self._ctx3_tot: dict[str, dict[str, int]] = {}
        self.total_bigrams_types: float = 1.0
        self.vocab_size: int = 1
        # Transient runtime cache — never serialized.
        self._cache: dict[tuple[str, str, str], float] = {}

    def _rebuild_derived(self) -> None:
        self._ctx2_tot = {a: sum(bs.values()) for a, bs in self.c2.items()}
        self._ctx3_tot = {
            a: {b: sum(cs.values()) for b, cs in inner.items()}
            for a, inner in self.c3.items()
        }
        self.total_bigrams_types = sum(self.cont_count.values()) + 1
        self.vocab_size = len(self.cont_count) + 1

    def fit(
        self,
        sentences: list[list[str]],
        extra_unigrams: dict[str, float] | None = None,
    ) -> KneserNeyLM:
        """Fit unigram, bigram, trigram, and continuation counts from tokenized sentences.

        If extra_unigrams is provided, unseen words get a mild continuation prior
        (used to keep English loanwords from being over-penalized when they didn't
        appear in the training sentences).
        """
        c1: dict[str, int] = {}
        c2: dict[str, dict[str, int]] = {}
        c3: dict[str, dict[str, dict[str, int]]] = {}
        left_ctxs: defaultdict[str, set[str]] = defaultdict(set)

        for sent in sentences:
            toks = ["<s>", "<s>"] + sent + ["</s>"]
            for w in sent:
                c1[w] = c1.get(w, 0) + 1
            c1["</s>"] = c1.get("</s>", 0) + 1

            for i in range(1, len(toks)):
                w1, w2 = toks[i - 1], toks[i]
                b_map = c2.get(w1)
                if b_map is None:
                    c2[w1] = {w2: 1}
                else:
                    b_map[w2] = b_map.get(w2, 0) + 1
                left_ctxs[w2].add(w1)

            for i in range(2, len(toks)):
                w0, w1, w2 = toks[i - 2], toks[i - 1], toks[i]
                inner = c3.get(w0)
                if inner is None:
                    c3[w0] = {w1: {w2: 1}}
                else:
                    t_map = inner.get(w1)
                    if t_map is None:
                        inner[w1] = {w2: 1}
                    else:
                        t_map[w2] = t_map.get(w2, 0) + 1

        cont_count: dict[str, float] = {w: float(len(ctxs)) for w, ctxs in left_ctxs.items()}
        if extra_unigrams:
            for w, weight in extra_unigrams.items():
                if w not in cont_count:
                    cont_count[w] = weight

        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.cont_count = cont_count
        self._cache.clear()
        self._rebuild_derived()
        return self

    def unigram_count(self, word: str) -> int:
        return self.c1.get(word, 0)

    def _p1(self, w: str) -> float:
        c = self.cont_count.get(w, 0.0)
        return (c + 0.05) / (self.total_bigrams_types + 0.05 * self.vocab_size)

    def _p2(self, w1: str, w2: str) -> float:
        tot = self._ctx2_tot.get(w1, 0)
        if tot == 0:
            return self._p1(w2)
        b_map = self.c2[w1]
        c = b_map.get(w2, 0)
        d = self.discount
        lam = (d * len(b_map)) / tot
        return max(c - d, 0.0) / tot + lam * self._p1(w2)

    def logp(self, w0: str, w1: str, w2: str) -> float:
        """Return log P(w2 | w0, w1) with interpolated Kneser-Ney backoff."""
        key = (w0, w1, w2)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        inner_tot = self._ctx3_tot.get(w0)
        tot = inner_tot.get(w1, 0) if inner_tot is not None else 0
        if tot == 0:
            p = self._p2(w1, w2)
        else:
            t_map = self.c3[w0][w1]
            c = t_map.get(w2, 0)
            d = self.discount
            lam = (d * len(t_map)) / tot
            p = max(c - d, 0.0) / tot + lam * self._p2(w1, w2)

        lp = math.log(max(p, 1e-12))
        self._cache[key] = lp
        return lp

    def to_dict(self) -> dict[str, Any]:
        """Export language model counts to plain JSON-safe dicts without runtime caches."""
        return {
            "discount": self.discount,
            "c1": self.c1,
            "c2": self.c2,
            "c3": self.c3,
            "cont_count": self.cont_count,
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> KneserNeyLM:
        """Rebuild a KneserNeyLM from a dict produced by to_dict()."""
        lm = cls(discount=float(state["discount"]))
        lm.c1 = state["c1"]
        lm.c2 = state["c2"]
        lm.c3 = state["c3"]
        lm.cont_count = state["cont_count"]
        lm._rebuild_derived()
        return lm
