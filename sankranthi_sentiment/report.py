"""Render and save reports (JSON + Markdown) safely."""

from __future__ import annotations

from pathlib import Path

from .exceptions import ReportError
from .schemas import DimensionSentiment, RegionReport, label_for


def _dim_line(name: str, d: DimensionSentiment) -> str:
    return f"- **{name}**: {d.score:+.2f} ({label_for(d.score)})"


def to_markdown(report: RegionReport) -> str:
    lines: list[str] = [
        "# Sankranthi Sentiment Report - South India",
        "",
        f"_Generated: {report.generated_at:%Y-%m-%d %H:%M UTC} | Model: {report.model}_",
        "",
        "> AI-generated estimate from model knowledge, not live market data.",
        "",
        f"## Regional outlook: {report.regional_label} ({report.regional_score:+.2f})",
        "",
        "| Rank | State | Score | Sentiment | Confidence |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(report.ranking(), start=1):
        lines.append(f"| {i} | {r.state} | {r.overall_score:+.2f} | {r.overall_label} | {r.confidence} |")

    for r in report.ranking():
        lines += [
            "",
            f"## {r.state} - {r.festival_name}",
            "",
            r.summary,
            "",
            _dim_line("Cultural", r.cultural),
            _dim_line("Business", r.business),
            _dim_line("Harvest", r.harvest),
            "",
            "**Sectors to watch:** " + (", ".join(r.sectors_to_watch) or "n/a"),
            "",
            "<details><summary>Chain of thought</summary>",
            "",
        ]
        lines += [f"{n}. **{s.step}** - {s.finding}" for n, s in enumerate(r.reasoning_steps, start=1)]
        lines += ["", "</details>"]

    if report.errors:
        lines += ["", "## Failed states", ""]
        lines += [f"- {state}: {msg}" for state, msg in report.errors.items()]

    return "\n".join(lines) + "\n"


def save_report(report: RegionReport, output_dir: str | Path, formats: tuple[str, ...] = ("json", "md")) -> list[Path]:
    """Write the report into ``output_dir`` using fixed, safe file names."""
    try:
        out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        stamp = report.generated_at.strftime("%Y%m%d_%H%M%S")
        written: list[Path] = []
        if "json" in formats:
            path = out / f"sankranthi_sentiment_{stamp}.json"
            path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            written.append(path)
        if "md" in formats:
            path = out / f"sankranthi_sentiment_{stamp}.md"
            path.write_text(to_markdown(report), encoding="utf-8")
            written.append(path)
        return written
    except OSError as exc:
        raise ReportError(f"Could not write report to {output_dir!r}: {exc.strerror or exc}") from exc
