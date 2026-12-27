"""Training and held-out evaluation pipeline for the C10 romanizer."""

from __future__ import annotations

import csv
import json
import logging
import re
import time
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .aligner import EMCharAligner, bootstrap_word_pairs
from .config import ModelConfig
from .lm import KneserNeyLM
from .loanwords import is_english_pair, load_english_unigram_prior, load_english_vocab
from .romanizer import DEFAULT_MODEL_PATH, PACKAGE_DATA_DIR, Romanizer
from .serialization import ModelArtifact, save_model
from .text import edit_distance, strip_devanagari, strip_roman
from .wfst import JointMultigramWFST

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = PACKAGE_DATA_DIR / "c10_config.json"
LIPIMIX_DIR = PACKAGE_DATA_DIR / "lipimix"
LIPIMIX_CSV_PATH = LIPIMIX_DIR / "Parallel_orginal.csv"
LIPIMIX_WORD_PAIRS_PATH = LIPIMIX_DIR / "lipimix_word_pairs.json"
TRANSLATED_CSV_PATH = LIPIMIX_DIR / "unlabeled_comments_translated.csv"

# Pinned upstream commit of oceangiri23/Transliteration so training stays reproducible.
LIPIMIX_COMMIT = "2cb5a442cbefeec5ae375a715d2b93741e1ef4f9"
LIPIMIX_PARALLEL_URL = (
    f"https://raw.githubusercontent.com/oceangiri23/Transliteration/"
    f"{LIPIMIX_COMMIT}/Final%20Datasets/Parallel/Parallel_orginal.csv"
)

_NEP_SUFFIX_TOKENS = frozenset({
    "ko", "ka", "ki", "le", "lai", "ma", "mai", "bata", "dekhi", "sanga",
    "sangai", "samma", "bich", "tarfa", "tira", "bahira", "bhitra", "pachhi",
    "mathi", "sahit", "haru", "haruko", "harule", "harulai", "haruma",
})
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]")
_MIXED_TOKEN_RE = re.compile(r"[\u0900-\u097f]+|[A-Za-z]+")
_DEV_TOKEN_RE = re.compile(r"[\u0900-\u097f]+")


@dataclass(frozen=True)
class EvalMetrics:
    """Character error rate, exact word accuracy, and speed metrics for one dataset."""

    dataset: str
    cer_raw: float
    cer_no_space: float
    exact_word_acc: float
    exact_words: int
    total_aligned_words: int
    elapsed_ms: float
    words_per_sec: float

    def format_row(self) -> str:
        return (
            f"  {self.dataset:24s} | "
            f"CER raw={100 * self.cer_raw:5.2f}%  "
            f"no-sp={100 * self.cer_no_space:5.2f}%  "
            f"Exact={100 * self.exact_word_acc:5.2f}% "
            f"({self.exact_words}/{self.total_aligned_words}) | "
            f"{self.elapsed_ms:6.0f}ms ({self.words_per_sec:,.0f} w/s)"
        )


def ensure_lipimix_csv(
    csv_path: Path = LIPIMIX_CSV_PATH,
    *,
    url: str = LIPIMIX_PARALLEL_URL,
) -> Path:
    """Return the local LipiMix CSV path, downloading and caching it if missing."""
    if csv_path.exists():
        logger.info("Using cached LipiMix CSV: %s", csv_path)
        return csv_path

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    logger.info("Downloading LipiMix CSV from pinned commit %s...", LIPIMIX_COMMIT[:7])
    req = urllib.request.Request(url, headers={"User-Agent": "nepali-romanizer"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        tmp_path.write_bytes(resp.read())
    tmp_path.replace(csv_path)
    logger.info("Cached LipiMix CSV: %s (%.2f MB)", csv_path, csv_path.stat().st_size / 1e6)
    return csv_path


def load_lipimix_splits(
    csv_path: Path = LIPIMIX_CSV_PATH,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Split LipiMix into disjoint (train_rows, held_out_rows) of (roman, devanagari) pairs.

    Downloads and caches Parallel_orginal.csv from the pinned upstream commit if
    missing. Holds out every 20th row starting from index 1 (up to 1,000 sentences)
    so evaluation never overlaps with training.
    """
    csv_path = ensure_lipimix_csv(csv_path)
    with csv_path.open(encoding="utf-8", errors="ignore") as f:
        rows = list(csv.reader(f))[1:]

    held_idx = set(range(1, len(rows), 20)[:1000])
    train: list[tuple[str, str]] = []
    held: list[tuple[str, str]] = []
    for i, row in enumerate(rows):
        if len(row) < 2:
            continue
        rom_s, dev_s = row[0].strip(), row[1].strip()
        if not (rom_s and dev_s):
            continue
        (held if i in held_idx else train).append((rom_s, dev_s))
    return train, held


def load_lipimix_word_pairs(
    path: Path = LIPIMIX_WORD_PAIRS_PATH,
    *,
    train_rows: list[tuple[str, str]] | None = None,
    max_rom: int = 4,
) -> Counter[tuple[str, str]]:
    """Load cached LipiMix (dev_word, rom_word) pair counts, bootstrapping if missing."""
    if path.exists():
        pairs: Counter[tuple[str, str]] = Counter()
        for dw, rw, cnt in json.loads(path.read_text(encoding="utf-8")):
            pairs[(dw, rw)] = cnt
        logger.info("Using cached LipiMix word pairs: %s (%d pairs)", path, len(pairs))
        return pairs

    if train_rows is None:
        train_rows, _ = load_lipimix_splits()
    logger.info("Bootstrapping word pairs from %d LipiMix training sentences...", len(train_rows))
    t0 = time.perf_counter()
    pairs, _ = bootstrap_word_pairs(train_rows, max_rom=max_rom)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [[dw, rw, cnt] for (dw, rw), cnt in pairs.items()]
    path.write_text(json.dumps(serialized, ensure_ascii=False), encoding="utf-8")
    logger.info("Cached %d bootstrapped word pairs to %s in %.1fs", len(pairs), path, time.perf_counter() - t0)
    return pairs


def extract_translated_pairs(
    csv_path: Path = TRANSLATED_CSV_PATH,
) -> tuple[Counter[tuple[str, str]], list[list[str]]]:
    """Extract aligned word pairs and LM sentences from DeepSeek-translated LipiMix rows.

    The source is DeepSeek Devanagari and the target is the original Romanized comment.
    Mixed-script (Latin/English) source tokens are preserved during token alignment
    instead of being dropped, so token counts stay aligned.
    """
    pairs: Counter[tuple[str, str]] = Counter()
    lm_sents: list[list[str]] = []

    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dev_s = row["devanagari"]
            rom_s = row["romanized"]
            src = [m.group(0) for m in _MIXED_TOKEN_RE.finditer(dev_s)]
            tgt = [m.group(0).lower() for m in _MIXED_TOKEN_RE.finditer(rom_s)]
            lm_sents.append([w for w in (strip_roman(t) for t in rom_s.split()) if w])
            if len(src) == len(tgt):
                for a, b in zip(src, tgt):
                    if _DEV_TOKEN_RE.fullmatch(a) and len(b) <= len(a) * 4:
                        pairs[(a, b)] += 1
            elif len(tgt) > len(src):
                merged: list[str] = []
                i = 0
                while i < len(tgt):
                    if (
                        i + 1 < len(tgt)
                        and tgt[i + 1] in _NEP_SUFFIX_TOKENS
                        and len(merged) + (len(tgt) - i - 1) >= len(src)
                    ):
                        merged.append(f"{tgt[i]} {tgt[i + 1]}")
                        i += 2
                    else:
                        merged.append(tgt[i])
                        i += 1
                if len(merged) == len(src):
                    for a, b in zip(src, merged):
                        if not _DEV_TOKEN_RE.fullmatch(a):
                            continue
                        token = b.replace(" ", "") if " " in b else b
                        if len(token) <= len(a) * 4:
                            pairs[(a, token)] += 1
    return pairs, lm_sents
def evaluate_model(
    decode_fn: Callable[[str], str],
    dataset_name: str,
    pairs: list[tuple[str, str]],
) -> EvalMetrics:
    """Measure raw CER, no-space CER, exact word match, and throughput on (dev, ref) pairs."""
    t0 = time.perf_counter()
    raw_ed = raw_len = ns_ed = ns_len = ex_w = tot_w = total_words = 0

    for dev_s, gt_s in pairs:
        pred = decode_fn(dev_s).lower().strip()
        gt = gt_s.lower().strip()
        total_words += len(dev_s.split())

        p_clean = _PUNCT_STRIP_RE.sub("", pred)
        g_clean = _PUNCT_STRIP_RE.sub("", gt)
        raw_ed += edit_distance(p_clean, g_clean)
        raw_len += max(len(g_clean), 1)

        p_ns = p_clean.replace(" ", "")
        g_ns = g_clean.replace(" ", "")
        ns_ed += edit_distance(p_ns, g_ns)
        ns_len += max(len(g_ns), 1)

        pw, gw = p_clean.split(), g_clean.split()
        if len(pw) == len(gw):
            for a, b in zip(pw, gw):
                tot_w += 1
                if a == b:
                    ex_w += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    wps = total_words / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0
    return EvalMetrics(
        dataset=dataset_name,
        cer_raw=raw_ed / max(raw_len, 1),
        cer_no_space=ns_ed / max(ns_len, 1),
        exact_word_acc=ex_w / max(tot_w, 1),
        exact_words=ex_w,
        total_aligned_words=tot_w,
        elapsed_ms=elapsed_ms,
        words_per_sec=wps,
    )


def train_model(
    config: ModelConfig | None = None,
    *,
    model_path: Path | None = DEFAULT_MODEL_PATH,
    config_path: Path | None = DEFAULT_CONFIG_PATH,
    lipimix_dir: Path = LIPIMIX_DIR,
    translated_csv: Path | None = None,
    evaluate: bool = True,
) -> tuple[ModelArtifact, EvalMetrics | None]:
    """Train the C10 model from LipiMix (auto-downloaded and cached) plus optional translated comments.

    At first, we ensure Parallel_orginal.csv and bootstrapped word pairs are cached
    locally, then split pairs into pure Nepali (for the EM aligner and 5-gram WFST)
    and English/code-mixed (for the code-mix lexicon). Next, we fit the Kneser-Ney
    word LM, save the cache-free .nrm artifact, and optionally score it on held-out
    LipiMix.
    """
    cfg = config or ModelConfig()
    t0 = time.perf_counter()

    csv_path = lipimix_dir / "Parallel_orginal.csv"
    pairs_path = lipimix_dir / "lipimix_word_pairs.json"
    trans_path = translated_csv if translated_csv is not None else (lipimix_dir / "unlabeled_comments_translated.csv")

    logger.info("Loading corpora and lexicons...")
    en_vocab = load_english_vocab()
    train_rows, held_rows = load_lipimix_splits(csv_path)
    lipi_pairs = load_lipimix_word_pairs(pairs_path, train_rows=train_rows, max_rom=cfg.max_rom)
    if trans_path.exists():
        cur_pairs, cur_lm = extract_translated_pairs(trans_path)
    else:
        logger.warning("Translated comments CSV not found at %s; training on LipiMix only.", trans_path)
        cur_pairs, cur_lm = Counter(), []
    lipi_lm = [
        [w for w in (strip_roman(t) for t in rom_s.split()) if w]
        for rom_s, _ in train_rows
    ]
    logger.info(
        "Loaded corpora (lipimix_train=%d, lipimix_held=%d, translated=%d, lipi_pairs=%d, trans_pairs=%d)",
        len(train_rows),
        len(held_rows),
        len(cur_lm),
        len(lipi_pairs),
        len(cur_pairs),
    )

    nep_pairs: Counter[tuple[str, str]] = Counter()
    en_lex: defaultdict[str, Counter[str]] = defaultdict(Counter)
    dev_tot: Counter[str] = Counter()

    for (dw, rw), cnt in lipi_pairs.items():
        dev_tot[dw] += cnt
        if is_english_pair(dw, rw, en_vocab):
            en_lex[dw][rw] += cnt
        else:
            nep_pairs[(dw, rw)] += cnt

    for (dw, rw), cnt in cur_pairs.items():
        weight = cnt * cfg.curated_w
        dev_tot[dw] += weight
        if is_english_pair(dw, rw, en_vocab):
            en_lex[dw][rw] += weight
        else:
            nep_pairs[(dw, rw)] += weight

    lm_sents = lipi_lm + [sent for sent in cur_lm for _ in range(cfg.curated_w)]
    en_prior = load_english_unigram_prior() if cfg.extra_unigrams else None
    logger.info(
        "Split word pairs (nepali_pairs=%d, en_lex_keys=%d, lm_sentences=%d)",
        len(nep_pairs),
        len(en_lex),
        len(lm_sents),
    )

    t_stage = time.perf_counter()
    aligner = EMCharAligner(max_rom=cfg.max_rom).fit(nep_pairs, n_iters=cfg.em_iters)
    logger.info("Fitted EM character aligner (%d iters) in %.2fs", cfg.em_iters, time.perf_counter() - t_stage)

    t_stage = time.perf_counter()
    wfst = JointMultigramWFST(order=cfg.wfst_order).fit(
        nep_pairs,
        aligner,
        em_top=cfg.wfst_em_top,
        em_min=cfg.wfst_em_min,
    )
    logger.info(
        "Fitted %d-gram JointMultigramWFST (unigrams=%d) in %.2fs",
        cfg.wfst_order,
        wfst.total_unigrams,
        time.perf_counter() - t_stage,
    )

    t_stage = time.perf_counter()
    word_lm = KneserNeyLM(discount=cfg.kn_discount).fit(lm_sents, extra_unigrams=en_prior)
    logger.info(
        "Fitted KneserNeyLM (vocab=%d, discount=%.2f) in %.2fs",
        word_lm.vocab_size,
        cfg.kn_discount,
        time.perf_counter() - t_stage,
    )

    artifact = ModelArtifact(
        config=cfg,
        wfst=wfst,
        word_lm=word_lm,
        en_lex={dw: dict(cnts) for dw, cnts in en_lex.items()},
        dev_tot={dw: dev_tot[dw] for dw in en_lex},
    )

    elapsed = time.perf_counter() - t0
    logger.info(
        "Trained C10 in %.1fs (pairs=%d, en_keys=%d, word_lm_vocab=%d)",
        elapsed,
        len(nep_pairs),
        len(en_lex),
        word_lm.vocab_size,
    )

    if model_path is not None:
        save_model(artifact, model_path)
        logger.info("Saved model: %s (%.2f MB)", model_path, model_path.stat().st_size / 1e6)
    if config_path is not None:
        cfg.to_json(config_path)
        logger.info("Saved config: %s", config_path)

    metrics: EvalMetrics | None = None
    if evaluate:
        logger.info("Evaluating on LipiMix held-out (%d sentences)...", len(held_rows))
        romanizer = Romanizer(artifact=artifact)
        lipi_ds = [(dev_s, rom_s) for rom_s, dev_s in held_rows]
        metrics = evaluate_model(romanizer.romanize, "LipiMix held-out", lipi_ds)
        logger.info("Evaluation result:\n%s", metrics.format_row())

    return artifact, metrics
