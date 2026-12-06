"""Beautiful web interface. Run: python -m streamlit run ui.py"""
import json

import pandas as pd
import streamlit as st

from chain import build_chain, build_llm
from config import STATES, ConfigError, get_model_name
from demo import demo_llm

st.set_page_config(page_title="Sankranthi Sentiment", page_icon="🪁", layout="wide")

COLORS = {"Positive": ("#1b8a4b", "rgba(27,138,75,.14)", "▲"),
          "Neutral": ("#b7791f", "rgba(214,158,46,.16)", "●"),
          "Negative": ("#c53030", "rgba(197,48,48,.14)", "▼")}
ASPECTS = [("cultural", "🎉 Cultural"), ("business", "🛍️ Business"), ("harvesting", "🌾 Harvesting")]

st.markdown("""
<style>
.block-container{padding-top:1.5rem;max-width:1200px}
.hero{background:linear-gradient(120deg,#ff9933 0%,#f6c445 55%,#2e9e5b 100%);border-radius:22px;
 padding:2rem 2.2rem;color:#fff;margin-bottom:1.4rem;box-shadow:0 10px 30px rgba(246,153,51,.28)}
.hero h1{margin:0;font-size:2.3rem;font-weight:800;letter-spacing:-.5px;color:#fff}
.hero p{margin:.4rem 0 0;font-size:1.05rem;opacity:.95;color:#fff}
.chip{display:inline-block;padding:.22rem .7rem;border-radius:999px;font-weight:700;font-size:.82rem}
.card{border:1px solid rgba(128,128,128,.25);border-radius:18px;padding:1rem 1.1rem;height:100%;
 background:rgba(128,128,128,.05)}
.card h4{margin:0 0 .5rem;font-size:1rem}
.conf{height:7px;border-radius:6px;background:rgba(128,128,128,.25);margin:.6rem 0 .3rem;overflow:hidden}
.conf>div{height:100%;border-radius:6px}
.small{font-size:.85rem;opacity:.75}
.state-title{font-size:1.35rem;font-weight:800;margin:1.2rem 0 .6rem}
.matrix td,.matrix th{padding:.55rem .9rem;text-align:center}
.matrix{width:100%;border-collapse:separate;border-spacing:6px}
.matrix th{opacity:.7;font-weight:600}
.matrix td.s{text-align:left;font-weight:700}
</style>
<div class="hero"><h1>🪁 Sankranthi Sentiment</h1>
<p>Cultural, business and harvesting outlook across five South Indian states, reasoned step by step with LangChain + Gemini.</p></div>
""", unsafe_allow_html=True)


def chip(sentiment: str) -> str:
    fg, bg, icon = COLORS[sentiment]
    return f'<span class="chip" style="color:{fg};background:{bg}">{icon} {sentiment}</span>'


with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Demo (no key)", "Live (Gemini)"])
    chosen = st.multiselect("States", STATES, default=STATES)
    st.caption(f"Model: `{get_model_name()}`" if mode.startswith("Live") else "Demo shows sample data only.")
    run = st.button("Run analysis", type="primary", use_container_width=True)

if run:
    if not chosen:
        st.warning("Pick at least one state.")
    else:
        try:
            chain = build_chain(demo_llm() if mode.startswith("Demo") else build_llm())
        except ConfigError as exc:
            st.error(str(exc))
            st.stop()
        results, errors = [], {}
        bar = st.progress(0.0, text="Starting…")
        for i, state in enumerate(chosen):
            bar.progress(i / len(chosen), text=f"Analysing {state}…")
            try:
                rep = chain.invoke({"state": state})
                rep.state = state
                results.append(rep)
            except Exception as exc:  # show per-state failure, keep going
                errors[state] = f"{type(exc).__name__}: {str(exc)[:160]}"
        bar.empty()
        st.session_state.update(results=results, errors=errors, demo=mode.startswith("Demo"))

results = st.session_state.get("results")
if not results:
    st.info("Choose a mode in the sidebar and press **Run analysis**. Start with *Demo* to see how it looks.")
    st.stop()

if st.session_state.get("demo"):
    st.caption("🧪 Demo mode: sample data, not a real analysis.")
for state, msg in st.session_state.get("errors", {}).items():
    st.error(f"{state}: {msg}")

# --- Overview matrix -------------------------------------------------------
st.subheader("Overview")
rows = "".join(
    f'<tr><td class="s">{r.state}</td>' + "".join(f"<td>{chip(getattr(r, k).sentiment)}</td>" for k, _ in ASPECTS) + "</tr>"
    for r in results)
head = "".join(f"<th>{label}</th>" for _, label in ASPECTS)
st.markdown(f'<table class="matrix"><tr><th></th>{head}</tr>{rows}</table>', unsafe_allow_html=True)

counts = {k: 0 for k in COLORS}
for r in results:
    for key, _ in ASPECTS:
        counts[getattr(r, key).sentiment] += 1
m = st.columns(3)
for col, (name, (fg, bg, icon)) in zip(m, COLORS.items()):
    col.markdown(f'<div class="card" style="text-align:center;background:{bg}"><div style="font-size:2rem;'
                 f'font-weight:800;color:{fg}">{counts[name]}</div><div class="small">{icon} {name} signals</div></div>',
                 unsafe_allow_html=True)

# --- State cards -----------------------------------------------------------
for r in results:
    st.markdown(f'<div class="state-title">📍 {r.state}</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, (key, label) in zip(cols, ASPECTS):
        a = getattr(r, key)
        fg = COLORS[a.sentiment][0]
        with col:
            st.markdown(
                f'<div class="card"><h4>{label}</h4>{chip(a.sentiment)}'
                f'<div class="conf"><div style="width:{a.confidence*100:.0f}%;background:{fg}"></div></div>'
                f'<div class="small">Confidence {a.confidence:.0%}</div><p style="margin-top:.6rem">{a.summary}</p></div>',
                unsafe_allow_html=True)
            with st.expander("Reasoning steps"):
                for n, step in enumerate(a.reasoning_steps, 1):
                    st.write(f"{n}. {step}")

# --- Downloads -------------------------------------------------------------
st.divider()
flat = pd.DataFrame([{"state": r.state, "aspect": k, "sentiment": getattr(r, k).sentiment,
                      "confidence": getattr(r, k).confidence, "summary": getattr(r, k).summary}
                     for r in results for k, _ in ASPECTS])
c1, c2, _ = st.columns([1, 1, 3])
c1.download_button("⬇ JSON", json.dumps([r.model_dump() for r in results], indent=2, ensure_ascii=False),
                   "sankranthi_sentiment.json", "application/json")
c2.download_button("⬇ CSV", flat.to_csv(index=False), "sankranthi_sentiment.csv", "text/csv")
