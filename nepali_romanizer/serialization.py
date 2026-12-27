"""Versioned, pickle-free model serialization (.nrm files).

Why not raw pickle? Raw pickles couple saved weights to internal module paths,
can execute arbitrary code on load, and accidentally bloat files if runtime
caches aren't stripped. Instead, we write a small NRM1 header followed by
zlib-compressed JSON of plain dicts and lists.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

from .config import ModelConfig
from .lm import KneserNeyLM
from .wfst import JointMultigramWFST

MAGIC_HEADER = b"NRM1"
FORMAT_VERSION = 1


@dataclass
class ModelArtifact:
    """Trained C10 model components ready to save to disk or pass into Romanizer."""

    config: ModelConfig
    wfst: JointMultigramWFST
    word_lm: KneserNeyLM
    en_lex: dict[str, dict[str, int]]
    dev_tot: dict[str, int]


def save_model(artifact: ModelArtifact, path: Path, *, compress_level: int = 6) -> None:
    """Write a trained ModelArtifact to a compressed, pickle-free .nrm file."""
    # Store dev_tot only for keys actually present in en_lex to avoid dead payload.
    en_lex_clean = {dw: dict(cnts) for dw, cnts in artifact.en_lex.items()}
    dev_tot_clean = {dw: int(artifact.dev_tot.get(dw, 0)) for dw in en_lex_clean}

    payload = {
        "version": FORMAT_VERSION,
        "config": artifact.config.to_dict(),
        "wfst": artifact.wfst.to_dict(),
        "word_lm": artifact.word_lm.to_dict(),
        "en_lex": en_lex_clean,
        "dev_tot": dev_tot_clean,
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw, level=compress_level)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MAGIC_HEADER + compressed)


def load_model(path: Path) -> ModelArtifact:
    """Load a ModelArtifact from an NRM1 .nrm file."""
    blob = path.read_bytes()
    if not blob.startswith(MAGIC_HEADER):
        raise ValueError(
            f"Unsupported model file format at {path}: expected NRM1 header. "
            "Retrain with `python3 train_romanizer.py` to generate a `.nrm` artifact."
        )
    payload = json.loads(zlib.decompress(blob[len(MAGIC_HEADER) :]).decode("utf-8"))
    version = payload.get("version")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported model format version {version}; expected {FORMAT_VERSION}.")

    return ModelArtifact(
        config=ModelConfig.from_dict(payload["config"]),
        wfst=JointMultigramWFST.from_dict(payload["wfst"]),
        word_lm=KneserNeyLM.from_dict(payload["word_lm"]),
        en_lex=payload["en_lex"],
        dev_tot=payload["dev_tot"],
    )
