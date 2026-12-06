"""Run: python app.py --all   |   python app.py --state Kerala   |   python app.py --all --demo"""
import argparse
import csv
import json
import sys
from pathlib import Path

from chain import build_chain, build_llm
from config import STATES, ConfigError
from demo import demo_llm

OUT_DIR = Path("results")


def analyse(chain, states):
    results, errors = [], {}
    for state in states:
        try:
            report = chain.invoke({"state": state})
            report.state = state
            results.append(report)
            print(f"  done: {state}")
        except Exception as exc:  # keep going; report per-state failures
            errors[state] = f"{type(exc).__name__}: {str(exc)[:150]}"
            print(f"  FAILED: {state} ({type(exc).__name__})")
    return results, errors


def save(results):
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "sankranthi_sentiment.json").write_text(
        json.dumps([r.model_dump() for r in results], indent=2, ensure_ascii=False), encoding="utf-8")
    with open(OUT_DIR / "sankranthi_sentiment.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["state", "aspect", "sentiment", "confidence", "summary"])
        for r in results:
            for name in ("cultural", "business", "harvesting"):
                a = getattr(r, name)
                w.writerow([r.state, name, a.sentiment, a.confidence, a.summary])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sankranthi sentiment (Chain-of-Thought, LangChain + Gemini)")
    ap.add_argument("--state", choices=STATES, help="One state")
    ap.add_argument("--all", action="store_true", help="All five states")
    ap.add_argument("--demo", action="store_true", help="Run offline with a fake model")
    args = ap.parse_args(argv)
    if not (args.state or args.all):
        ap.error("use --all or --state NAME")
    states = STATES if args.all else [args.state]
    try:
        chain = build_chain(demo_llm() if args.demo else build_llm())
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    results, errors = analyse(chain, states)
    if results:
        save(results)
        print(f"\nSaved {len(results)} state report(s) to {OUT_DIR}/")
        for r in results:
            print(f"{r.state:15} cultural={r.cultural.sentiment:9} business={r.business.sentiment:9} "
                  f"harvesting={r.harvesting.sentiment}")
    for s, e in errors.items():
        print(f"ERROR {s}: {e}", file=sys.stderr)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
