#!/usr/bin/env python3
"""CLI wrapper to train the C10 Nepali Romanizer model."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from nepali_romanizer.config import ModelConfig
from nepali_romanizer.romanizer import DEFAULT_MODEL_PATH
from nepali_romanizer.training import DEFAULT_CONFIG_PATH, LIPIMIX_DIR, train_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the Nepali Romanizer C10 model.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config file")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH, help="Output .nrm model path")
    parser.add_argument("--config-out", type=Path, default=DEFAULT_CONFIG_PATH, help="Output JSON config path")
    parser.add_argument(
        "--lipimix-dir",
        type=Path,
        default=LIPIMIX_DIR,
        help="Cache directory for downloaded LipiMix data (default: nepali_romanizer/data/lipimix)",
    )
    parser.add_argument(
        "--translated-csv",
        type=Path,
        default=None,
        help="Optional CSV of translated unlabeled comments to mix into training",
    )
    parser.add_argument("--no-eval", action="store_true", help="Skip held-out LipiMix evaluation")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = ModelConfig.from_json(args.config) if args.config is not None else ModelConfig()
    train_model(
        cfg,
        model_path=args.output,
        config_path=args.config_out,
        lipimix_dir=args.lipimix_dir,
        translated_csv=args.translated_csv,
        evaluate=not args.no_eval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
