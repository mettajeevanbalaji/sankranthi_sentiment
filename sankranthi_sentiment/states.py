"""Allow-list of supported states and their local festival context.

Only values from this table ever reach the prompt, so user input can never
inject text into the LLM prompt (prompt-injection safe by construction).
"""

from __future__ import annotations

from dataclasses import dataclass

from .exceptions import InvalidStateError


@dataclass(frozen=True)
class StateInfo:
    name: str
    festival_name: str
    local_context: str


STATES: dict[str, StateInfo] = {
    "andhra pradesh": StateInfo(
        name="Andhra Pradesh",
        festival_name="Makara Sankranti (3-day Sankranthi: Bhogi, Sankranthi, Kanuma)",
        local_context=(
            "Biggest festival of the year; Bhogi bonfires, rangoli (muggu) contests, "
            "Haridasu and Gangireddu traditions, kite flying, Kanuma cattle worship, "
            "cockfighting debates in the Godavari delta, huge return-travel rush from "
            "Hyderabad/Bengaluru/Chennai. Paddy, sugarcane, turmeric, chilli, aqua crops."
        ),
    ),
    "telangana": StateInfo(
        name="Telangana",
        festival_name="Makara Sankranti (Sankranthi)",
        local_context=(
            "Kite festival culture (Hyderabad), sweets like sakinalu and ariselu, "
            "multi-day school holidays, heavy bus/rail travel to Andhra and home districts. "
            "Paddy, cotton, maize, turmeric (Nizamabad) and rural cash-flow after harvest."
        ),
    ),
    "tamil nadu": StateInfo(
        name="Tamil Nadu",
        festival_name="Thai Pongal (4 days: Bhogi, Thai Pongal, Mattu Pongal, Kaanum Pongal)",
        local_context=(
            "Harvest festival of thanksgiving; Pongal gift hampers and cash support from "
            "government, sugarcane and turmeric bundles, new clothes, jallikattu events, "
            "kolam, cattle worship. Paddy (Samba/Thaladi) delta harvest, sugarcane, banana."
        ),
    ),
    "kerala": StateInfo(
        name="Kerala",
        festival_name="Makara Sankranti / Makaravilakku (Sabarimala) - Pongal observed by Tamil communities",
        local_context=(
            "Sankranti is a minor harvest festival here; the dominant event is "
            "Makaravilakku at Sabarimala with large pilgrim footfall, plus Pongal in "
            "Palakkad/Idukki border areas. Rubber, coconut, spices, paddy (Kuttanad "
            "second crop), and remittance-driven consumer spending."
        ),
    ),
    "karnataka": StateInfo(
        name="Karnataka",
        festival_name="Makara Sankranti (Suggi Habba)",
        local_context=(
            "Ellu-Bella exchange (sesame-jaggery), Kichchu Hayisuvudu cattle fire-walk "
            "in rural areas, rangoli, new clothes and sweets. Sugarcane, ragi, jowar, "
            "paddy, rabi crops; strong rural/urban contrast between Bengaluru and "
            "north-interior districts."
        ),
    ),
}

ALL_STATE_NAMES: list[str] = [info.name for info in STATES.values()]

_ALIASES = {
    "ap": "andhra pradesh",
    "andhra": "andhra pradesh",
    "ts": "telangana",
    "tn": "tamil nadu",
    "tamilnadu": "tamil nadu",
    "kl": "kerala",
    "ka": "karnataka",
}


def resolve_states(requested: list[str] | None) -> list[StateInfo]:
    """Turn user input into validated StateInfo objects.

    ``None``, an empty list or ``["all"]`` selects every supported state.
    Raises InvalidStateError for anything not in the allow-list.
    """
    if not requested or [r.strip().lower() for r in requested] == ["all"]:
        return list(STATES.values())

    resolved: list[StateInfo] = []
    seen: set[str] = set()
    for raw in requested:
        key = " ".join(raw.strip().lower().split())
        key = _ALIASES.get(key, key)
        if key not in STATES:
            valid = ", ".join(ALL_STATE_NAMES)
            raise InvalidStateError(f"Unsupported state {raw!r}. Supported: {valid}.")
        if key not in seen:
            seen.add(key)
            resolved.append(STATES[key])
    return resolved
