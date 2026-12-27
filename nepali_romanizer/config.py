"""Configuration dataclass for training and running the C10 romanizer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters shared by training and inference for the C10 model.

    Stored alongside the trained weights inside `.nrm` artifacts so loading a model
    always reproduces the exact decoding settings it was trained with.
    """

    curated_w: int = 1
    max_rom: int = 4
    em_iters: int = 4
    wfst_order: int = 5
    wfst_em_top: int = 16
    wfst_em_min: float = 0.002
    kn_discount: float = 0.75
    extra_unigrams: bool = True
    lm_weight: float = 0.5
    use_cmu: bool = True
    en_lex_b_hi: float = 0.5
    en_lex_b_mid: float = 0.1
    en_lex_b_low: float = -0.6

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        valid_fields = cls.__dataclass_fields__
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> ModelConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
