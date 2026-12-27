"""Unsupervised EM character aligner for Devanagari -> Romanized Nepali pairs."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .text import strip_devanagari, strip_roman

_NEG_INF = -1e18
_HALF_NEG_INF = _NEG_INF / 2.0


def _logaddexp(a: float, b: float) -> float:
    if a <= _HALF_NEG_INF:
        return b
    if b <= _HALF_NEG_INF:
        return a
    hi, lo = (a, b) if a >= b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


class EMCharAligner:
    """Learn character-to-chunk alignments P(rom_chunk | dev_char) using EM.

    Each Devanagari character can emit 0 to max_rom Roman characters (for example,
    'क्ष' -> 'ksh' or halant '्' -> ''). Internally, it runs Forward-Backward in
    log space during EM and Viterbi DP to extract the best alignment path.
    """

    def __init__(self, max_rom: int = 4, default_logp: float = -12.0) -> None:
        self.max_rom = max_rom
        self.default_logp = default_logp
        self.logp: dict[tuple[str, str], float] = {}
        self.dev_choices: dict[str, list[tuple[str, float]]] = {}

    def _init_proportional(self, pair_counts: Counter[tuple[str, str]]) -> None:
        counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
        for (dw, rw), freq in pair_counts.items():
            ld, lr = len(dw), len(rw)
            if ld == 0:
                continue
            weight = math.log1p(freq)
            for i, dc in enumerate(dw):
                center = int(round((i + 0.5) * lr / ld))
                lo = max(0, center - 3)
                hi = min(lr, center + 3)
                counts[dc][""] += 0.2 * weight
                for j in range(lo, hi):
                    for k in range(1, min(self.max_rom, lr - j) + 1):
                        counts[dc][rw[j : j + k]] += weight
        self._normalize(counts)

    def _normalize(self, counts: defaultdict[str, Counter[str]]) -> None:
        self.logp.clear()
        self.dev_choices.clear()
        for dc, rc_map in counts.items():
            total = sum(rc_map.values()) + 1e-9
            items: list[tuple[str, float]] = []
            for rc, cnt in rc_map.items():
                prob = cnt / total
                if prob >= 1e-4:
                    lp = math.log(prob)
                    self.logp[(dc, rc)] = lp
                    items.append((rc, lp))
            items.sort(key=lambda x: -x[1])
            self.dev_choices[dc] = items[:24]

    def _forward_backward(self, dw: str, rw: str) -> tuple[float, list[tuple[str, str, float]]]:
        """Run log-space forward-backward for one (dev, rom) word pair and collect posteriors."""
        ld, lr = len(dw), len(rw)
        max_r = self.max_rom
        logp = self.logp
        def_lp = self.default_logp

        alpha = [[_NEG_INF] * (lr + 1) for _ in range(ld + 1)]
        alpha[0][0] = 0.0
        for i in range(ld):
            dc = dw[i]
            ai = alpha[i]
            ai1 = alpha[i + 1]
            j_min = max(0, lr - (ld - i) * max_r)
            j_max = min(lr, i * max_r)
            for j in range(j_min, j_max + 1):
                a_ij = ai[j]
                if a_ij <= _HALF_NEG_INF:
                    continue
                lim = min(max_r, lr - j)
                for k in range(lim + 1):
                    rc = rw[j : j + k]
                    v = a_ij + logp.get((dc, rc), def_lp)
                    ai1[j + k] = _logaddexp(ai1[j + k], v)

        total = alpha[ld][lr]
        if total <= _HALF_NEG_INF:
            return _NEG_INF, []

        beta = [[_NEG_INF] * (lr + 1) for _ in range(ld + 1)]
        beta[ld][lr] = 0.0
        posteriors: list[tuple[str, str, float]] = []
        for i in range(ld - 1, -1, -1):
            dc = dw[i]
            ai = alpha[i]
            bi = beta[i]
            bi1 = beta[i + 1]
            j_min = max(0, lr - (ld - i) * max_r)
            j_max = min(lr, i * max_r)
            for j in range(j_min, j_max + 1):
                lim = min(max_r, lr - j)
                acc = _NEG_INF
                a_ij = ai[j]
                for k in range(lim + 1):
                    b_next = bi1[j + k]
                    if b_next <= _HALF_NEG_INF:
                        continue
                    rc = rw[j : j + k]
                    v = logp.get((dc, rc), def_lp) + b_next
                    acc = _logaddexp(acc, v)
                    if a_ij > _HALF_NEG_INF:
                        p_post = math.exp(a_ij + v - total)
                        if p_post > 1e-4:
                            posteriors.append((dc, rc, p_post))
                bi[j] = acc
        return total, posteriors

    def viterbi_align(self, dw: str, rw: str) -> tuple[float, list[tuple[str, str]]]:
        """Find the highest-probability (dev_char, rom_chunk) alignment path via Viterbi DP."""
        ld, lr = len(dw), len(rw)
        max_r = self.max_rom
        logp = self.logp
        def_lp = self.default_logp

        dp = [[_NEG_INF] * (lr + 1) for _ in range(ld + 1)]
        back = [[-1] * (lr + 1) for _ in range(ld + 1)]
        dp[0][0] = 0.0
        for i in range(ld):
            dc = dw[i]
            di = dp[i]
            di1 = dp[i + 1]
            bi1 = back[i + 1]
            j_min = max(0, lr - (ld - i) * max_r)
            j_max = min(lr, i * max_r)
            for j in range(j_min, j_max + 1):
                cur = di[j]
                if cur <= _HALF_NEG_INF:
                    continue
                lim = min(max_r, lr - j)
                for k in range(lim + 1):
                    rc = rw[j : j + k]
                    v = cur + logp.get((dc, rc), def_lp)
                    if v > di1[j + k]:
                        di1[j + k] = v
                        bi1[j + k] = k

        score = dp[ld][lr]
        if score <= _HALF_NEG_INF:
            return _NEG_INF, []
        path: list[tuple[str, str]] = []
        j = lr
        for i in range(ld, 0, -1):
            k = back[i][j]
            path.append((dw[i - 1], rw[j - k : j]))
            j -= k
        path.reverse()
        return score, path

    def fit(self, pair_counts: Counter[tuple[str, str]], n_iters: int = 4) -> EMCharAligner:
        """Fit character emission probabilities from weighted (dev, rom) word pairs.

        Starts with a proportional position-based initialization and runs n_iters
        rounds of EM over the top 15,000 most frequent pairs for fast convergence.
        """
        self._init_proportional(pair_counts)
        items = [
            (dw, rw, 1.0 + math.log(freq))
            for (dw, rw), freq in pair_counts.items()
            if 1 <= len(dw) <= 18 and 1 <= len(rw) <= len(dw) * self.max_rom
        ]
        if len(items) > 15_000:
            items.sort(key=lambda x: -x[2])
            items = items[:15_000]

        for _ in range(n_iters):
            counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
            for dw, rw, weight in items:
                ll, posteriors = self._forward_backward(dw, rw)
                if ll <= -1e17 or ll / max(len(dw), 1) < -5.5:
                    continue
                for dc, rc, prob in posteriors:
                    counts[dc][rc] += weight * prob
            self._normalize(counts)
        return self


def bootstrap_word_pairs(
    train_rows: list[tuple[str, str]],
    max_rom: int = 4,
) -> tuple[Counter[tuple[str, str]], EMCharAligner]:
    """Bootstrap word-level pairs from raw parallel sentences in two passes.

    At first, we train a seed aligner on sentences that already have the same word
    count on both sides. Then, we use banded DP (allowing 1:1, 1:2, and 2:1 merges)
    to align all training sentences and refit the final character aligner.
    """
    seed_pairs: Counter[tuple[str, str]] = Counter()
    for rom_s, dev_s in train_rows:
        rw_list = [strip_roman(w) for w in rom_s.split()]
        dw_list = [strip_devanagari(w) for w in dev_s.split()]
        if len(rw_list) == len(dw_list):
            for dw, rw in zip(dw_list, rw_list):
                if dw and rw and len(rw) <= len(dw) * max_rom:
                    seed_pairs[(dw, rw)] += 1

    seed_aligner = EMCharAligner(max_rom=max_rom).fit(seed_pairs, n_iters=3)

    all_pairs: Counter[tuple[str, str]] = Counter()
    score_cache: dict[tuple[str, str], float] = {}

    def pair_score(dw: str, rw: str) -> float:
        ld, lr = len(dw), len(rw)
        if ld == 0 or lr == 0 or lr > ld * max_rom or lr < ld * 0.45 or ld > 20:
            return -1e9
        key = (dw, rw)
        cached = score_cache.get(key)
        if cached is None:
            ll, _ = seed_aligner.viterbi_align(dw, rw)
            cached = ll / ld if ll > -1e17 else -1e9
            score_cache[key] = cached
        return cached

    neg = -1e12
    for rom_s, dev_s in train_rows:
        dw_list = [w for w in (strip_devanagari(t) for t in dev_s.split()) if w]
        rw_list = [w for w in (strip_roman(t) for t in rom_s.split()) if w]
        m, n = len(dw_list), len(rw_list)
        if m == 0 or n == 0 or m > 35 or n > 42:
            continue

        dp = [[neg] * (n + 1) for _ in range(m + 1)]
        back: list[list[tuple[int, int] | None]] = [[None] * (n + 1) for _ in range(m + 1)]
        dp[0][0] = 0.0
        band = max(4, abs(m - n) + 3)

        for i in range(m + 1):
            center = int(round(i * n / m))
            for j in range(max(0, center - band), min(n, center + band) + 1):
                cur = dp[i][j]
                if cur <= neg / 2:
                    continue
                if i < m and j < n:
                    v = cur + max(pair_score(dw_list[i], rw_list[j]), -6.0)
                    if v > dp[i + 1][j + 1]:
                        dp[i + 1][j + 1] = v
                        back[i + 1][j + 1] = (1, 1)
                if i < m and j + 1 < n:
                    v = cur + max(pair_score(dw_list[i], rw_list[j] + rw_list[j + 1]), -6.5) - 0.15
                    if v > dp[i + 1][j + 2]:
                        dp[i + 1][j + 2] = v
                        back[i + 1][j + 2] = (1, 2)
                if i + 1 < m and j < n:
                    v = cur + max(pair_score(dw_list[i] + dw_list[i + 1], rw_list[j]), -6.5) - 0.20
                    if v > dp[i + 2][j + 1]:
                        dp[i + 2][j + 1] = v
                        back[i + 2][j + 1] = (2, 1)
                if i < m and cur - 4.2 > dp[i + 1][j]:
                    dp[i + 1][j] = cur - 4.2
                    back[i + 1][j] = (1, 0)
                if j < n and cur - 4.2 > dp[i][j + 1]:
                    dp[i][j + 1] = cur - 4.2
                    back[i][j + 1] = (0, 1)

        i, j = m, n
        while i > 0 or j > 0:
            step = back[i][j]
            if step is None:
                break
            di, dj = step
            if di == 1 and dj == 1:
                dw, rw = dw_list[i - 1], rw_list[j - 1]
                if pair_score(dw, rw) > -3.4:
                    all_pairs[(dw, rw)] += 1
            elif di == 1 and dj == 2:
                dw, rw = dw_list[i - 1], rw_list[j - 2] + rw_list[j - 1]
                if pair_score(dw, rw) > -3.2:
                    all_pairs[(dw, rw)] += 1
            elif di == 2 and dj == 1:
                dw, rw = dw_list[i - 2] + dw_list[i - 1], rw_list[j - 1]
                if pair_score(dw, rw) > -3.2:
                    all_pairs[(dw, rw)] += 1
            i -= di
            j -= dj

    final_aligner = EMCharAligner(max_rom=max_rom).fit(all_pairs, n_iters=4)
    return all_pairs, final_aligner
