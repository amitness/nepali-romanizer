"""Convert Devanagari Nepali text into natural Romanized Nepali.

Quick start:
    from nepali_romanizer import romanize, romanize_with_confidence

    romanize("आज मौसम राम्रो छ।")
    romanize(["नेपाल", "आज"])
    romanize("आज मौसम राम्रो छ।", n=3)
    romanize_with_confidence("मेरो फ्रेन्डसँग आज अफिसबाट घर गयौँ।")
"""

from __future__ import annotations

from .config import ModelConfig
from .decoder import DecodeResult, RomanizerPipeline, WordConfidence
from .lm import KneserNeyLM, LanguageModel
from .loanwords import LoanwordResolver, default_loanwords
from .romanizer import (
    DEFAULT_MODEL_PATH,
    Romanizer,
    load_romanizer,
    romanize,
    romanize_text,
    romanize_with_confidence,
)
from .serialization import ModelArtifact, load_model, save_model
from .wfst import JointMultigramWFST

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MODEL_PATH",
    "DecodeResult",
    "JointMultigramWFST",
    "KneserNeyLM",
    "LanguageModel",
    "LoanwordResolver",
    "ModelArtifact",
    "ModelConfig",
    "Romanizer",
    "RomanizerPipeline",
    "WordConfidence",
    "__version__",
    "default_loanwords",
    "load_model",
    "load_romanizer",
    "romanize",
    "romanize_text",
    "romanize_with_confidence",
    "save_model",
]
