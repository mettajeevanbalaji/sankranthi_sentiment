"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
import sys

from .chain import analyze_states, build_chain
from .config import load_settings
from .exceptions import SankranthiError
from .llm import build_structured_llm
from .report import save_report, to_markdown
from .states import ALL_STATE_NAMES, resolve_states


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sankranthi",
        description="Cultural, business and harvest sentiment for Sankranthi in South Indian states.",
    )
    p.add_argument(
        "--states",
        nargs="+",
        metavar="STATE",
        help=f"States to analyse (default: all). Choices: {', '.join(ALL_STATE_NAMES)}. "
        "Quote multi-word names, e.g. \"Tamil Nadu\".",
    )
    p.add_argument("--year", type=int, help="Festival year (default: the upcoming January).")
    p.add_argument("--model", help="Gemini model name (default: GEMINI_MODEL env or gemini-2.5-flash).")
    p.add_argument("--output-dir", default="reports", help="Where to save reports (default: ./reports).")
    p.add_argument("--no-save", action="store_true", help="Print only; do not write files.")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.year is not None and not 2000 <= args.year <= 2100:
        print("error: --year must be between 2000 and 2100.", file=sys.stderr)
        return 2

    try:
        states = resolve_states(args.states)
        settings = load_settings(model_override=args.model)
        chain = build_chain(build_structured_llm(settings), parse_retries=settings.parse_retries)

        print(f"Analysing {len(states)} state(s) with {settings.model} ...", file=sys.stderr)
        report = analyze_states(
            chain,
            states,
            model_name=settings.model,
            festival_year=args.year,
            max_concurrency=settings.max_concurrency,
        )

        print(to_markdown(report))
        if not args.no_save:
            for path in save_report(report, args.output_dir):
                print(f"Saved: {path}", file=sys.stderr)

        return 1 if report.errors else 0  # non-zero if partially failed
    except SankranthiError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:  # last-resort guard: never dump secrets via a traceback
        logging.getLogger(__name__).debug("Unexpected failure", exc_info=True)
        print(f"error: unexpected {type(exc).__name__}. Re-run with -v for details.", file=sys.stderr)
        return 3
