"""Structured output schema: what the model must return for every state."""
from typing import Literal

from pydantic import BaseModel, Field

Sentiment = Literal["Positive", "Neutral", "Negative"]


class AspectSentiment(BaseModel):
    reasoning_steps: list[str] = Field(description="Short step-by-step reasoning, 3 to 5 steps")
    sentiment: Sentiment
    confidence: float = Field(ge=0, le=1, description="0 to 1")
    summary: str = Field(description="One sentence conclusion")


class StateReport(BaseModel):
    state: str
    cultural: AspectSentiment
    business: AspectSentiment
    harvesting: AspectSentiment
