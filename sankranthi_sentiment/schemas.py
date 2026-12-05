"""Pydantic schemas: the contract between Gemini and the rest of the code.

``with_structured_output(StateSentiment)`` makes Gemini return JSON that is
validated against these models. The ``reasoning_steps`` field is where the
chain-of-thought is captured in a structured, auditable way.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


def label_for(score: float) -> str:
    """Map a -1..1 score to a human label (computed in code, not by the LLM)."""
    if score >= 0.6:
        return "Very Positive"
    if score >= 0.2:
        return "Positive"
    if score > -0.2:
        return "Neutral"
    if score > -0.6:
        return "Negative"
    return "Very Negative"


class ReasoningStep(BaseModel):
    step: str = Field(description="Short name of the reasoning step, e.g. 'Harvest conditions'.")
    finding: str = Field(description="What was concluded in this step (1-3 sentences).")


class DimensionSentiment(BaseModel):
    score: float = Field(ge=-1.0, le=1.0, description="-1 very negative ... 0 neutral ... +1 very positive.")
    drivers: list[str] = Field(min_length=1, max_length=5, description="Factors pushing sentiment up.")
    risks: list[str] = Field(max_length=5, description="Factors that could pull sentiment down.")


class StateSentiment(BaseModel):
    state: str
    festival_name: str
    reasoning_steps: list[ReasoningStep] = Field(
        min_length=5, max_length=10, description="Ordered chain-of-thought steps."
    )
    cultural: DimensionSentiment
    business: DimensionSentiment
    harvest: DimensionSentiment
    overall_score: float = Field(ge=-1.0, le=1.0)
    confidence: Literal["low", "medium", "high"]
    sectors_to_watch: list[str] = Field(max_length=6)
    summary: str = Field(max_length=700, description="Plain-language 2-4 sentence conclusion.")

    @property
    def overall_label(self) -> str:
        return label_for(self.overall_score)


class RegionReport(BaseModel):
    """Aggregated output for all requested states."""

    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    model: str
    results: list[StateSentiment]
    errors: dict[str, str] = Field(default_factory=dict, description="state -> error message")

    @property
    def regional_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.overall_score for r in self.results) / len(self.results)

    @property
    def regional_label(self) -> str:
        return label_for(self.regional_score)

    def ranking(self) -> list[StateSentiment]:
        return sorted(self.results, key=lambda r: r.overall_score, reverse=True)
