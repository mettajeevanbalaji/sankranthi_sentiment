"""LangChain (LCEL) pipeline: prompt -> Gemini (structured output) -> retry.

The LLM is injected, so tests can pass a fake runnable and never hit the API.
"""

from __future__ import annotations

import logging
from datetime import date

from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable
from pydantic import ValidationError

from .exceptions import AnalysisError
from .prompts import build_prompt
from .schemas import RegionReport, StateSentiment
from .states import StateInfo

logger = logging.getLogger(__name__)

# Output-quality problems worth retrying (transient network/API errors are
# already retried inside the Gemini client via ``max_retries``).
_RETRYABLE = (OutputParserException, ValidationError, ValueError, TypeError)


def build_chain(structured_llm: Runnable, parse_retries: int = 3) -> Runnable:
    """prompt | structured LLM, retried on malformed/invalid output."""
    chain = build_prompt() | structured_llm
    return chain.with_retry(
        retry_if_exception_type=_RETRYABLE,
        wait_exponential_jitter=True,
        stop_after_attempt=parse_retries,
    )


def default_festival_year(today: date | None = None) -> int:
    """The January in which the upcoming festival falls."""
    today = today or date.today()
    return today.year + 1 if today.month > 1 else today.year


def _inputs_for(state: StateInfo, festival_year: int, today: date) -> dict[str, str]:
    return {
        "today": today.isoformat(),
        "festival_year": str(festival_year),
        "state": state.name,
        "festival_name": state.festival_name,
        "local_context": state.local_context,
    }


def analyze_states(
    chain: Runnable,
    states: list[StateInfo],
    *,
    model_name: str,
    festival_year: int | None = None,
    max_concurrency: int = 3,
    today: date | None = None,
) -> RegionReport:
    """Run the chain for every state in parallel.

    A failure for one state is recorded in ``report.errors`` and does not
    stop the others. AnalysisError is raised only if *every* state fails.
    """
    if not states:
        raise AnalysisError("No states to analyse.")

    today = today or date.today()
    year = festival_year or default_festival_year(today)
    inputs = [_inputs_for(s, year, today) for s in states]

    outputs = chain.batch(
        inputs,
        config={"max_concurrency": max_concurrency},
        return_exceptions=True,  # isolate per-state failures
    )

    results: list[StateSentiment] = []
    errors: dict[str, str] = {}
    for state, out in zip(states, outputs):
        if isinstance(out, StateSentiment):
            # Never trust the model to echo identity fields correctly.
            results.append(out.model_copy(update={"state": state.name, "festival_name": state.festival_name}))
        elif isinstance(out, BaseException):
            logger.error("Analysis failed for %s: %s", state.name, type(out).__name__)
            errors[state.name] = f"{type(out).__name__}: {str(out)[:200]}"
        else:
            errors[state.name] = f"Unexpected output type: {type(out).__name__}"

    if not results:
        details = "; ".join(f"{k}: {v}" for k, v in errors.items())
        raise AnalysisError(f"All state analyses failed. {details}")

    return RegionReport(model=model_name, results=results, errors=errors)
