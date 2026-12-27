"""Word candidate lattice generation, trigram Viterbi decoding, and confidence scoring."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .config import ModelConfig
from .lm import LanguageModel
from .loanwords import LoanwordResolver, canonical_loan_key
from .morphology import peel_nominal_suffixes
from .text import detokenize, is_devanagari_word, normalize_devanagari, strip_devanagari, tokenize
from .wfst import JointMultigramWFST

_SHORT_LOAN_HINTS: dict[str, tuple[str, float]] = {
    "द": ("the", -1.2),
    "फग": ("fog", -0.8),
}


def _logaddexp(a: float, b: float) -> float:
    hi, lo = (a, b) if a >= b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


@dataclass(frozen=True)
class WordConfidence:
    """Per-word decoding diagnostics and calibrated confidence score."""

    dev: str
    rom: str
    conf: float
    wfst_lpc: float
    posterior: float
    lm_lp: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DecodeResult:
    """Romanized sentence paired with sentence-level and per-word confidence scores."""

    text: str
    confidence: float
    min_word_conf: float
    avg_wfst_lpc: float
    words: tuple[WordConfidence, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "min_word_conf": self.min_word_conf,
            "avg_wfst_lpc": self.avg_wfst_lpc,
            "words": [w.to_dict() for w in self.words],
        }


class CodeMixLexicon:
    """Frequent English and code-mixed pairs learned from parallel training corpora.

    Kept separate from the Nepali WFST so English orthography (like 'office' or
    'facebook') doesn't distort Nepali character-level probabilities.
    """

    def __init__(
        self,
        en_counts: dict[str, dict[str, int]] | None = None,
        dev_totals: dict[str, int] | None = None,
        *,
        bonus_hi: float = 0.5,
        bonus_mid: float = 0.1,
        bonus_low: float = -0.6,
    ) -> None:
        self.en_counts: dict[str, dict[str, int]] = en_counts or {}
        self.dev_totals: dict[str, int] = dev_totals or {}
        self.bonus_hi = bonus_hi
        self.bonus_mid = bonus_mid
        self.bonus_low = bonus_low
        # Pre-sort top 3 entries per key so candidate generation avoids Counter.most_common overhead.
        self._top_entries: dict[str, tuple[tuple[str, int], ...]] = {
            dw: tuple(sorted(cnts.items(), key=lambda x: -x[1])[:3])
            for dw, cnts in self.en_counts.items()
        }

    def __contains__(self, dev_word: str) -> bool:
        return dev_word in self.en_counts

    def __bool__(self) -> bool:
        return bool(self.en_counts)

    def candidates_for_word(self, dev_word: str) -> list[tuple[str, float]]:
        entries = self._top_entries.get(dev_word)
        if not entries:
            return []
        tot = max(self.dev_totals.get(dev_word, 0), 1)
        out: list[tuple[str, float]] = []
        for rw, cnt in entries:
            share = cnt / tot
            if cnt >= 2 and share >= 0.25:
                if share >= 0.7:
                    bonus = self.bonus_hi
                elif share >= 0.45:
                    bonus = self.bonus_mid
                else:
                    bonus = self.bonus_low
                out.append((rw, bonus))
        return out

    def candidate_for_stem(self, stem_word: str) -> tuple[str, float] | None:
        entries = self._top_entries.get(stem_word)
        if not entries:
            return None
        rw, cnt = entries[0]
        tot = max(self.dev_totals.get(stem_word, 0), 1)
        if cnt >= 2 and (cnt / tot) >= 0.5:
            return (rw, 0.6)
        return None


class CandidateGenerator:
    """Build a small candidate lattice for each Devanagari word.

    Combines top-K spellings from the Nepali WFST with hits from the CMUdict
    loanword resolver and the learned code-mix lexicon. When a whole word isn't
    found directly, we peel nominal suffixes once (for example, 'अफिसबाट' ->
    'अफिस' + 'bata') and check the stem instead.
    """

    def __init__(
        self,
        wfst: JointMultigramWFST,
        *,
        loans: LoanwordResolver | None = None,
        use_cmu: bool = True,
        code_mix: CodeMixLexicon | None = None,
        wfst_k: int = 5,
        wfst_beam: int = 20,
        max_candidates: int = 8,
    ) -> None:
        self.wfst = wfst
        self.loans = loans
        self.use_cmu = use_cmu
        self.code_mix = code_mix or CodeMixLexicon()
        self.wfst_k = wfst_k
        self.wfst_beam = wfst_beam
        self.max_candidates = max_candidates

    def candidates(self, dev_word: str) -> list[tuple[str, float]]:
        return [(rom, sc) for rom, sc, _ in self.candidates_for_decoding(dev_word)]

    def candidates_for_decoding(self, dev_word: str) -> list[tuple[str, float, bool]]:
        """Return (rom, score, use_sum_lm) candidates for a Devanagari word.

        Multi-word candidates from the loanword/code-mix resolver set use_sum_lm=False
        so the decoder length-normalizes their LM logprob and never penalizes a valid
        loanword hit like 'supermarket bahirako' relative to a single OOV token.
        Appended Nepali nominal-suffix peels set use_sum_lm=True so the trigram LM
        only splits a native Nepali word when the spaced parts genuinely fit better.
        """
        w = normalize_devanagari(dev_word)
        cands = dict(self.wfst.decode_topk(w, k=self.wfst_k, beam_width=self.wfst_beam))
        if not cands:
            return [(dev_word, 0.0, False)]

        top_wfst_lp = max(cands.values())
        peeled_computed = False
        peeled: tuple[str, tuple[str, ...]] | None = None

        def get_peeled() -> tuple[str, tuple[str, ...]] | None:
            nonlocal peeled_computed, peeled
            if not peeled_computed:
                peeled = peel_nominal_suffixes(w)
                peeled_computed = True
            return peeled

        def add_candidate(rom: str, score: float) -> None:
            prev = cands.get(rom)
            if prev is None or score > prev:
                cands[rom] = score

        if self.use_cmu and self.loans is not None:
            en_hit = self.loans.lookup(w)
            if en_hit is not None:
                bonus = 0.8 if self.loans.lookup_exact(w) is not None else 0.2
                add_candidate(en_hit, top_wfst_lp + bonus)
            else:
                p = get_peeled()
                if p is not None:
                    stem, sufs = p
                    en_stem = self.loans.lookup(stem)
                    if en_stem is not None:
                        comb = f"{en_stem} {''.join(sufs)}"
                        bonus = 0.8 if self.loans.lookup_exact(stem) is not None else 0.2
                        add_candidate(comb, top_wfst_lp + bonus)

            ck = canonical_loan_key(w)
            if ck in self.loans.canon_map and self.loans.canon_score[ck] >= 75:
                en_opt = self.loans.canon_map[ck]
                if en_opt not in cands:
                    cands[en_opt] = top_wfst_lp - 1.2

            hint = _SHORT_LOAN_HINTS.get(w)
            if hint is not None:
                cands[hint[0]] = top_wfst_lp + hint[1]

        if self.code_mix:
            dw = strip_devanagari(w)
            if dw in self.code_mix:
                for rw, bonus in self.code_mix.candidates_for_word(dw):
                    add_candidate(rw, top_wfst_lp + bonus)
            else:
                p = get_peeled()
                if p is not None:
                    stem, sufs = p
                    stem_hit = self.code_mix.candidate_for_stem(strip_devanagari(stem))
                    if stem_hit is not None:
                        rw, bonus = stem_hit
                        add_candidate(f"{rw} {''.join(sufs)}", top_wfst_lp + bonus)

        ranked = sorted(cands.items(), key=lambda x: -x[1])[: self.max_candidates]
        out: list[tuple[str, float, bool]] = [(rom, sc, False) for rom, sc in ranked]

        # Offer a spaced Nepali stem+suffix option alongside the joined WFST spelling
        # unless the top candidate is already a spaced loanword/code-mix hit.
        if out and " " not in out[0][0]:
            p = get_peeled()
            if p is not None:
                stem, sufs = p
                stem_top = self.wfst.decode_topk(stem, k=1, beam_width=self.wfst_beam)
                if stem_top:
                    suf_str = "".join(sufs) if len(sufs) > 1 else sufs[0]
                    comb = f"{stem_top[0][0]} {suf_str}"
                    if all(rom != comb for rom, _, _ in out):
                        out.append((comb, out[0][1], True))

        return out


def _score_candidate_lm(
    lm: LanguageModel,
    w0: str,
    w1: str,
    cand: str,
    use_sum_lm: bool,
) -> tuple[float, tuple[str, str]]:
    """Score a (possibly multi-word) candidate through the trigram LM."""
    if " " not in cand:
        return lm.logp(w0, w1, cand), (w1, cand)
    parts = cand.split()
    cw0, cw1 = w0, w1
    tok_lp = 0.0
    for pt in parts:
        tok_lp += lm.logp(cw0, cw1, pt)
        cw0, cw1 = cw1, pt
    lm_term = tok_lp if use_sum_lm else (tok_lp / len(parts))
    return lm_term, (cw0, cw1)


class ViterbiDecoder:
    """Beam-pruned trigram Viterbi decoder that picks the best word sequence in context."""

    def __init__(
        self,
        lm: LanguageModel | None = None,
        lm_weight: float = 0.5,
        beam_size: int = 40,
    ) -> None:
        self.lm = lm
        self.lm_weight = lm_weight
        self.beam_size = beam_size

    def decode(self, lattices: list[list[tuple[str, ...]]]) -> list[str]:
        if not lattices:
            return []
        if self.lm is None or self.lm_weight == 0.0:
            return [lat[0][0] for lat in lattices]

        lm = self.lm
        lam = self.lm_weight
        dp: dict[tuple[str, str], float] = {("<s>", "<s>"): 0.0}
        back: list[dict[tuple[str, str], tuple[tuple[str, str], str]]] = []

        for lat in lattices:
            ndp: dict[tuple[str, str], float] = {}
            nback: dict[tuple[str, str], tuple[tuple[str, str], str]] = {}
            for (w0, w1), prev_sc in dp.items():
                for entry in lat:
                    w2, ch_lp = entry[0], entry[1]
                    use_sum_lm = bool(entry[2]) if len(entry) > 2 else False
                    lm_lp, st = _score_candidate_lm(lm, w0, w1, w2, use_sum_lm)
                    sc = prev_sc + ch_lp + lam * lm_lp
                    prev = ndp.get(st)
                    if prev is None or sc > prev:
                        ndp[st] = sc
                        nback[st] = ((w0, w1), w2)
            if len(ndp) > self.beam_size:
                ndp = dict(sorted(ndp.items(), key=lambda x: -x[1])[: self.beam_size])
            dp = ndp
            back.append(nback)

        best_st = max(dp, key=lambda st: dp[st] + lam * lm.logp(st[0], st[1], "</s>"))
        chosen = [""] * len(lattices)
        st = best_st
        for t in range(len(lattices) - 1, -1, -1):
            prev_st, cand = back[t][st]
            chosen[t] = cand
            st = prev_st
        return chosen

    def decode_nbest(
        self,
        lattices: list[list[tuple[str, ...]]],
        n: int = 5,
        *,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> list[tuple[list[str], float]]:
        """Run beam search over word lattices and return up to n (words, score) hypotheses.

        Unlike 1-best Viterbi, which merges paths sharing the same trailing bigram,
        beam N-best keeps distinct full sequences alive so earlier word alternatives
        survive into the final top-N list. Identical sequences are deduplicated by
        default by summing their probabilities (logsumexp in log-space).
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        if not lattices:
            return [([], 0.0)]

        use_lm = self.lm is not None and self.lm_weight != 0.0
        lm = self.lm
        lam = self.lm_weight
        eff_beam = max(beam_size if beam_size is not None else self.beam_size, n * 4)

        # Each beam entry: (score, (w0, w1), path_tuple)
        beam: list[tuple[float, tuple[str, str], tuple[str, ...]]] = [(0.0, ("<s>", "<s>"), ())]

        for lat in lattices:
            if deduplicate:
                next_paths: dict[tuple[str, ...], tuple[float, tuple[str, str]]] = {}
                for prev_sc, (w0, w1), path in beam:
                    for entry in lat:
                        w2, ch_lp = entry[0], entry[1]
                        use_sum_lm = bool(entry[2]) if len(entry) > 2 else False
                        sc = prev_sc + ch_lp
                        if use_lm and lm is not None:
                            lm_lp, st = _score_candidate_lm(lm, w0, w1, w2, use_sum_lm)
                            sc += lam * lm_lp
                        else:
                            st = (w1, w2)
                        npath = path + (w2,)
                        prev = next_paths.get(npath)
                        if prev is None:
                            next_paths[npath] = (sc, st)
                        else:
                            next_paths[npath] = (_logaddexp(prev[0], sc), st)
                top = sorted(next_paths.items(), key=lambda x: -x[1][0])[:eff_beam]
                beam = [(sc, st, npath) for npath, (sc, st) in top]
            else:
                next_beam: list[tuple[float, tuple[str, str], tuple[str, ...]]] = []
                for prev_sc, (w0, w1), path in beam:
                    for entry in lat:
                        w2, ch_lp = entry[0], entry[1]
                        use_sum_lm = bool(entry[2]) if len(entry) > 2 else False
                        sc = prev_sc + ch_lp
                        if use_lm and lm is not None:
                            lm_lp, st = _score_candidate_lm(lm, w0, w1, w2, use_sum_lm)
                            sc += lam * lm_lp
                        else:
                            st = (w1, w2)
                        next_beam.append((sc, st, path + (w2,)))
                next_beam.sort(key=lambda x: -x[0])
                beam = next_beam[:eff_beam]

        scored: list[tuple[list[str], float]] = []
        for sc, (w0, w1), path in beam:
            final_sc = sc + (lam * lm.logp(w0, w1, "</s>") if (use_lm and lm is not None) else 0.0)
            scored.append((list(path), final_sc))
        scored.sort(key=lambda x: -x[1])
        return scored[:n]


class RomanizerPipeline:
    """Full dual-channel pipeline from raw Devanagari text to Romanized output.

    Tokenizes the input, builds candidate lattices for Devanagari words, runs
    trigram Viterbi decoding, and reassembles punctuation and digits.
    """

    def __init__(
        self,
        wfst: JointMultigramWFST,
        *,
        lm: LanguageModel | None = None,
        loans: LoanwordResolver | None = None,
        config: ModelConfig | None = None,
        en_lex_counts: dict[str, dict[str, int]] | None = None,
        dev_tot_counts: dict[str, int] | None = None,
    ) -> None:
        cfg = config or ModelConfig()
        self.config = cfg
        self.wfst = wfst
        self.lm = lm
        self.loans = loans
        self.code_mix = CodeMixLexicon(
            en_lex_counts,
            dev_tot_counts,
            bonus_hi=cfg.en_lex_b_hi,
            bonus_mid=cfg.en_lex_b_mid,
            bonus_low=cfg.en_lex_b_low,
        )
        self.candidate_gen = CandidateGenerator(
            wfst,
            loans=loans,
            use_cmu=cfg.use_cmu,
            code_mix=self.code_mix,
        )
        self.decoder = ViterbiDecoder(lm=lm, lm_weight=cfg.lm_weight)

    def _decode_tokens(
        self,
        text: str,
    ) -> tuple[list[str], list[int], list[list[tuple[str, float, bool]]], list[str]]:
        tokens = tokenize(text)
        dev_positions = [idx for idx, tok in enumerate(tokens) if is_devanagari_word(tok)]
        if not dev_positions:
            return tokens, [], [], []
        lattices = [self.candidate_gen.candidates_for_decoding(tokens[idx]) for idx in dev_positions]
        chosen = self.decoder.decode(lattices)
        return tokens, dev_positions, lattices, chosen

    def decode_sentence(self, text: str) -> str:
        """Convert Devanagari text into natural Romanized Nepali."""
        tokens, dev_positions, _, chosen = self._decode_tokens(text)
        if not dev_positions:
            return detokenize(tokens)
        out = list(tokens)
        for pos, rom in zip(dev_positions, chosen):
            out[pos] = rom
        return detokenize(out)

    def decode_nbest(
        self,
        text: str,
        n: int = 5,
        *,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> list[tuple[str, float]]:
        """Return up to n (romanized_text, prob) beam candidates.

        Scores are softmax-normalized probabilities over the full beam, so they
        always lie in (0, 1] and stay consistent regardless of n.
        Deduplicates identical rendered strings by default by summing their
        probabilities (logsumexp in log-space) and backfills from the beam.
        """
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        tokens = tokenize(text)
        dev_positions = [idx for idx, tok in enumerate(tokens) if is_devanagari_word(tok)]
        if not dev_positions:
            return [(detokenize(tokens), 1.0)]

        lattices = [self.candidate_gen.candidates_for_decoding(tokens[idx]) for idx in dev_positions]
        eff_beam = max(beam_size if beam_size is not None else self.decoder.beam_size, n * 4)
        nbest = self.decoder.decode_nbest(
            lattices,
            n=eff_beam,
            beam_size=eff_beam,
            deduplicate=deduplicate,
        )

        if not deduplicate:
            ranked: list[tuple[str, float]] = []
            for chosen, score in nbest:
                out = list(tokens)
                for pos, rom in zip(dev_positions, chosen):
                    out[pos] = rom
                ranked.append((detokenize(out), score))
        else:
            seen: dict[str, float] = {}
            for chosen, score in nbest:
                out = list(tokens)
                for pos, rom in zip(dev_positions, chosen):
                    out[pos] = rom
                surface = detokenize(out)
                prev = seen.get(surface)
                seen[surface] = score if prev is None else _logaddexp(prev, score)
            ranked = sorted(seen.items(), key=lambda x: -x[1])

        if not ranked:
            return []

        mx = ranked[0][1]
        weights = [math.exp(max(sc - mx, -50.0)) for _, sc in ranked]
        z = sum(weights) + 1e-12
        return [
            (surface, w / z)
            for (surface, _), w in zip(ranked[:n], weights[:n])
        ]

    def decode_with_confidence(self, text: str) -> DecodeResult:
        """Romanize text and compute calibrated per-word and sentence confidence.

        Each word's confidence blends three signals: length-normalized WFST score
        (catches unseen character patterns), lattice posterior (captures ambiguity
        among candidates), and LM fluency in context. Sentence confidence focuses
        on the hardest words by weighting the lowest 3 words at 65% and the full
        sentence mean at 35%.
        """
        tokens, dev_positions, lattices, chosen = self._decode_tokens(text)
        if not dev_positions:
            return DecodeResult(
                text=detokenize(tokens),
                confidence=1.0,
                min_word_conf=1.0,
                avg_wfst_lpc=0.0,
                words=(),
            )

        lm = self.lm
        lam = self.config.lm_weight
        word_infos: list[WordConfidence] = []
        w0, w1 = "<s>", "<s>"

        for idx, lat, ch in zip(dev_positions, lattices, chosen):
            dw = tokens[idx]
            w_clean = strip_devanagari(dw)

            wfst_top = self.wfst.decode_topk(w_clean, k=2, beam_width=20)
            wfst_lpc = (wfst_top[0][1] / max(len(w_clean), 1)) if wfst_top else -6.0

            scores = [
                ch_lp + (lam * _score_candidate_lm(lm, w0, w1, cand, use_sum_lm)[0] if lm is not None else 0.0)
                for cand, ch_lp, use_sum_lm in lat
            ]
            mx = max(scores)
            exps = [math.exp(max(s - mx, -30.0)) for s in scores]
            z = sum(exps) + 1e-12
            chosen_idx = next((i for i, (c, _, _) in enumerate(lat) if c == ch), 0)
            posterior = exps[chosen_idx] / z

            lm_lp, (w0, w1) = (
                _score_candidate_lm(lm, w0, w1, ch, lat[chosen_idx][2])
                if lm is not None
                else (-5.0, (w1, ch))
            )
            in_lex = (w_clean in self.code_mix) or (
                self.loans is not None and self.loans.lookup_exact(w_clean) is not None
            )

            wfst_conf = 1.0 / (1.0 + math.exp(-1.5 * (wfst_lpc + 1.6)))
            if in_lex:
                wfst_conf = max(wfst_conf, 0.85)
            lm_conf = 1.0 / (1.0 + math.exp(-0.5 * (lm_lp + 9.0)))
            conf = 0.50 * wfst_conf + 0.30 * posterior + 0.20 * lm_conf

            word_infos.append(
                WordConfidence(
                    dev=dw,
                    rom=ch,
                    conf=round(conf, 4),
                    wfst_lpc=round(wfst_lpc, 3),
                    posterior=round(posterior, 3),
                    lm_lp=round(lm_lp, 2),
                )
            )

        out = list(tokens)
        for pos, rom in zip(dev_positions, chosen):
            out[pos] = rom

        confs = sorted(w.conf for w in word_infos)
        bottom_k = confs[: min(3, len(confs))]
        sent_conf = 0.65 * (sum(bottom_k) / len(bottom_k)) + 0.35 * (sum(confs) / len(confs))
        avg_lpc = sum(w.wfst_lpc for w in word_infos) / len(word_infos)

        return DecodeResult(
            text=detokenize(out),
            confidence=round(sent_conf, 4),
            min_word_conf=round(confs[0], 4),
            avg_wfst_lpc=round(avg_lpc, 3),
            words=tuple(word_infos),
        )
