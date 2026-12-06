# Sankranthi Sentiment — Chain-of-Thought with LangChain + Gemini

Analyses **cultural, business and harvesting** sentiment for Sankranthi in Andhra Pradesh, Telangana, Tamil Nadu, Kerala and Karnataka.

## Run (3 steps)
```bash
pip install -r requirements.txt
python app.py --all --demo          # no key needed, offline test
cp .env.example .env                # put your Gemini key in .env
python app.py --all                 # real Gemini run (5 API calls)
```
Beautiful web interface (colored cards, overview table, downloads):
```bash
python -m streamlit run ui.py
```
One state: `python app.py --state Kerala`. Output: `results/sankranthi_sentiment.json` and `.csv`.
The default model is `gemini-3.8-flash`; override it by setting `GEMINI_MODEL` in `.env`.

## Files
| File | Job |
|---|---|
| `prompts.py` | Chain-of-Thought prompt (5 reasoning steps per aspect) |
| `models.py` | Pydantic schema for the structured answer |
| `chain.py` | `prompt \| ChatGoogleGenerativeAI \| PydanticOutputParser` + retry |
| `config.py` | States list, API key from environment |
| `ui.py` | Streamlit web interface |
| `demo.py` | Offline sample model for `--demo` |
| `app.py` | CLI, per-state error handling, saves JSON/CSV |

## Checklist
1. **Task completeness** – 5 states × 3 aspects, saved as JSON and CSV.
2. **Secure coding** – key only from env/.env (git-ignored), never printed; state names allow-listed; no eval.
3. **Modularity** – prompt, schema, chain, config, CLI separated.
4. **Error handling** – missing key, API failure, bad output; one failing state does not stop the rest.
5. **LangChain API** – `ChatPromptTemplate`, `ChatGoogleGenerativeAI`, `PydanticOutputParser`, LCEL `|`, `.with_retry()`.

Model output is general knowledge, not live data. Test: `pip install pytest && python -m pytest`.
