"""Command-line interface for running Nepali Romanizer from arguments or stdin."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, load_romanizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nepali-romanizer",
        description="Romanize Devanagari Nepali text into natural Romanized Nepali.",
    )
    parser.add_argument("text", nargs="*", help="Text to romanize (reads stdin if omitted)")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to a custom .nrm model artifact",
    )
    parser.add_argument(
        "-n",
        type=int,
        default=None,
        help="Return top N beam-decoded romanization candidates",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output JSON (confidence metrics for 1-best, or scored list with -n)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    text = " ".join(args.text) if args.text else sys.stdin.read()
    if not text.strip():
        parser.error("provide text as arguments or via stdin")
    if args.n is not None and args.n < 1:
        parser.error("-n must be >= 1")

    romanizer = load_romanizer(args.model)
    if args.n is not None:
        candidates = romanizer.romanize_nbest_with_scores(text, n=args.n)
        if args.as_json:
            payload = [
                {"text": cand, "score": round(score, 4)} for cand, score in candidates
            ]
            sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        else:
            for cand, _ in candidates:
                sys.stdout.write(cand + "\n")
        return 0

    if args.as_json:
        result = romanizer.romanize_with_confidence(text)
        sys.stdout.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(romanizer.romanize(text) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
