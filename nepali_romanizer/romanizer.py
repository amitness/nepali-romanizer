"""High-level Romanizer entry point and human-friendly top-level helpers."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Literal, overload

from .config import ModelConfig
from .decoder import DecodeResult, RomanizerPipeline
from .loanwords import LoanwordResolver, default_loanwords
from .serialization import ModelArtifact, load_model

PACKAGE_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_MODEL_PATH = PACKAGE_DATA_DIR / "romanizer_20261227.nrm"


class Romanizer:
    """Convert Devanagari Nepali text into natural Romanized Nepali.

    Loads a trained .nrm model (the bundled C10 model by default) and can be
    called directly like a function:

        r = Romanizer()
        r("आज मौसम राम्रो छ।")
        r(["नेपाल", "आज"])
        r("आज मौसम राम्रो छ।", n=3)
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        artifact: ModelArtifact | None = None,
        loans: LoanwordResolver | None = None,
    ) -> None:
        if artifact is None:
            path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
            artifact = load_model(path)

        cfg: ModelConfig = artifact.config
        self.config = cfg

        loan_resolver = loans if loans is not None else (default_loanwords() if cfg.use_cmu else None)
        self.pipeline = RomanizerPipeline(
            artifact.wfst,
            lm=artifact.word_lm,
            loans=loan_resolver,
            config=cfg,
            en_lex_counts=artifact.en_lex,
            dev_tot_counts=artifact.dev_tot,
        )

    @overload
    def romanize(
        self,
        text: str,
        *,
        n: None = None,
        return_scores: Literal[False] = False,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> str: ...

    @overload
    def romanize(
        self,
        text: str,
        *,
        n: None = None,
        return_scores: Literal[True],
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> tuple[str, float]: ...

    @overload
    def romanize(
        self,
        text: str,
        *,
        n: int,
        return_scores: Literal[False] = False,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> list[str]: ...

    @overload
    def romanize(
        self,
        text: str,
        *,
        n: int,
        return_scores: Literal[True],
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> list[tuple[str, float]]: ...

    @overload
    def romanize(
        self,
        text: Iterable[str],
        *,
        n: None = None,
        return_scores: Literal[False] = False,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> list[str]: ...

    @overload
    def romanize(
        self,
        text: Iterable[str],
        *,
        n: int,
        return_scores: Literal[False] = False,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> list[list[str]]: ...

    def romanize(
        self,
        text: str | Iterable[str],
        *,
        n: int | None = None,
        return_scores: bool = False,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> str | tuple[str, float] | list[str] | list[tuple[str, float]] | list[list[str]]:
        """Convert one Devanagari string or an iterable of strings to Romanized Nepali.

        Pass n (for example, n=3) to get deduplicated top-N beam
        candidates ordered best-first. Set return_scores=True to include
        softmax-normalized beam probabilities alongside each candidate.
        """
        if not isinstance(text, str):
            return [
                self.romanize(
                    item,
                    n=n,
                    return_scores=return_scores,
                    beam_size=beam_size,
                    deduplicate=deduplicate,
                )
                for item in text
            ]  # type: ignore[return-value]

        if n is not None:
            scored = self.pipeline.decode_nbest(
                text,
                n=n,
                beam_size=beam_size,
                deduplicate=deduplicate,
            )
            return scored if return_scores else [cand for cand, _ in scored]

        if return_scores:
            return self.pipeline.decode_nbest(
                text,
                n=1,
                beam_size=beam_size,
                deduplicate=deduplicate,
            )[0]

        return self.pipeline.decode_sentence(text)

    __call__ = romanize
    romanize_text = romanize

    def romanize_with_confidence(self, text: str) -> DecodeResult:
        """Convert text and return per-word and sentence confidence diagnostics."""
        return self.pipeline.decode_with_confidence(text)

    def romanize_batch(self, texts: Iterable[str]) -> list[str]:
        """Convert an iterable of Devanagari strings (alias for romanize(texts))."""
        return [self.pipeline.decode_sentence(t) for t in texts]

    def romanize_nbest(
        self,
        text: str,
        n: int = 5,
        *,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> list[str]:
        """Return up to n deduplicated beam candidates (alias for romanize(text, n=...))."""
        return self.romanize(
            text,
            n=n,
            beam_size=beam_size,
            deduplicate=deduplicate,
        )

    def romanize_nbest_with_scores(
        self,
        text: str,
        n: int = 5,
        *,
        beam_size: int | None = None,
        deduplicate: bool = True,
    ) -> list[tuple[str, float]]:
        """Return up to n (romanized_text, score) pairs (alias for romanize(..., return_scores=True))."""
        return self.romanize(
            text,
            n=n,
            return_scores=True,
            beam_size=beam_size,
            deduplicate=deduplicate,
        )


@lru_cache(maxsize=1)
def _default_romanizer() -> Romanizer:
    return Romanizer()


def load_romanizer(model_path: str | Path | None = None) -> Romanizer:
    """Return a Romanizer instance, caching the default bundled model across calls."""
    if model_path is not None:
        return Romanizer(model_path)
    return _default_romanizer()


@overload
def romanize(
    text: str,
    *,
    n: None = None,
    return_scores: Literal[False] = False,
    beam_size: int | None = None,
    deduplicate: bool = True,
) -> str: ...


@overload
def romanize(
    text: str,
    *,
    n: None = None,
    return_scores: Literal[True],
    beam_size: int | None = None,
    deduplicate: bool = True,
) -> tuple[str, float]: ...


@overload
def romanize(
    text: str,
    *,
    n: int,
    return_scores: Literal[False] = False,
    beam_size: int | None = None,
    deduplicate: bool = True,
) -> list[str]: ...


@overload
def romanize(
    text: str,
    *,
    n: int,
    return_scores: Literal[True],
    beam_size: int | None = None,
    deduplicate: bool = True,
) -> list[tuple[str, float]]: ...


@overload
def romanize(
    text: Iterable[str],
    *,
    n: None = None,
    return_scores: Literal[False] = False,
    beam_size: int | None = None,
    deduplicate: bool = True,
) -> list[str]: ...


@overload
def romanize(
    text: Iterable[str],
    *,
    n: int,
    return_scores: Literal[False] = False,
    beam_size: int | None = None,
    deduplicate: bool = True,
) -> list[list[str]]: ...


def romanize(
    text: str | Iterable[str],
    *,
    n: int | None = None,
    return_scores: bool = False,
    beam_size: int | None = None,
    deduplicate: bool = True,
) -> str | tuple[str, float] | list[str] | list[tuple[str, float]] | list[list[str]]:
    """Romanize a Devanagari string or iterable of strings using the default C10 model.

    Loads and caches the bundled model on first call. Pass n for top-N
    beam variations and return_scores=True to include softmax-normalized beam
    probabilities.
    """
    return load_romanizer().romanize(
        text,
        n=n,
        return_scores=return_scores,
        beam_size=beam_size,
        deduplicate=deduplicate,
    )


def romanize_with_confidence(text: str) -> DecodeResult:
    """Romanize text using the default C10 model and return confidence diagnostics."""
    return load_romanizer().romanize_with_confidence(text)


# Backwards-compatible alias.
romanize_text = romanize
