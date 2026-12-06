"""Offline demo model: returns a different, clearly-labelled sample reply per state (no API key)."""
import json

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from config import STATES

# (cultural, business, harvesting) sentiment + confidence per state. Sample data only.
_SAMPLE = {
    "Andhra Pradesh": (("Positive", .8), ("Positive", .7), ("Neutral", .6)),
    "Telangana": (("Positive", .8), ("Neutral", .6), ("Negative", .6)),
    "Tamil Nadu": (("Positive", .9), ("Positive", .8), ("Positive", .7)),
    "Kerala": (("Neutral", .6), ("Positive", .6), ("Negative", .5)),
    "Karnataka": (("Positive", .7), ("Neutral", .6), ("Neutral", .5)),
}
_STEPS = ["Recall what the festival means locally", "List the main activities and drivers",
          "Weigh positive against negative factors", "Choose a sentiment and confidence"]


def _aspect(name, state, pair):
    sentiment, conf = pair
    return {"reasoning_steps": [f"{s} ({name}, {state})." for s in _STEPS], "sentiment": sentiment,
            "confidence": conf, "summary": f"Demo sample: {name} outlook for {state} is {sentiment.lower()}."}


def _reply(prompt_value) -> AIMessage:
    text = prompt_value.to_string()
    state = next((s for s in STATES if f"State: {s}" in text), STATES[0])
    c, b, h = _SAMPLE[state]
    return AIMessage(content=json.dumps({"state": state, "cultural": _aspect("cultural", state, c),
                                         "business": _aspect("business", state, b),
                                         "harvesting": _aspect("harvesting", state, h)}))


def demo_llm():
    return RunnableLambda(_reply)
