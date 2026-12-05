"""The Chain-of-Thought prompt.

The model is told to reason through a fixed sequence of steps and to record
each step in the ``reasoning_steps`` field before giving its scores. Forcing
the steps into the structured output keeps the reasoning auditable and
machine-readable.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """\
You are a senior market analyst who specialises in South Indian festival \
economics, agriculture and consumer behaviour.

Your task: estimate the sentiment for the upcoming Sankranthi / Pongal \
harvest festival in ONE state, across three dimensions: CULTURAL, BUSINESS \
and HARVEST.

Think step by step. Work through ALL of the steps below in order, and record \
each one as an entry in `reasoning_steps` (short name + 1-3 sentence finding):

1. Festival profile - What is the festival called here, when is it \
(mid-January), how many days, and how important is it locally?
2. Cultural mood - Traditions, family travel, community events, \
religious/pilgrimage activity, and any recent cultural debates or changes.
3. Harvest conditions - Main crops harvested around this time, the outcome of \
the last monsoon season as far as you know, expected yields, and farmer \
income/price pressures (MSP, sugarcane/turmeric/paddy prices, input costs).
4. Business demand - Retail (clothing, gold, FMCG, sweets, kites, flowers, \
sugarcane), travel and transport rush, hospitality, e-commerce, rural cash \
flow, government festival gifts or cash support.
5. Risks and headwinds - Weather (unseasonal rain, cold, drought), inflation, \
price spikes, policy or regulatory changes, local disruptions.
6. Score each dimension from -1.0 (very negative) to +1.0 (very positive), \
justify each score with 1-5 drivers and 0-5 risks.
7. Self-check - Look for overconfidence or contradictions between steps, then \
set the overall score and your confidence (low / medium / high).

Rules:
- You do NOT have live data. Base your analysis on your general knowledge up \
to your training cutoff and on the context given. Treat the result as an \
informed estimate.
- Never invent precise statistics, prices, percentages or named reports. \
Prefer qualitative statements; if you are unsure, say so and lower your \
confidence.
- Keep the festival_name and state exactly as provided.
- `summary` must be a plain-language conclusion of 2-4 sentences.
- Be balanced; do not default to optimism.
"""

HUMAN_PROMPT = """\
Today's date: {today}
Festival season being analysed: January {festival_year}
State: {state}
Festival name here: {festival_name}
Local context: {local_context}

Analyse this state now, following the steps in order."""


def build_prompt() -> ChatPromptTemplate:
    """Return the chat prompt template used by the chain."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )
