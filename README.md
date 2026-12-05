# Sankranthi Business Sentiment (LangChain + Gemini)

Chain-of-Thought sentiment analysis of **cultural, business and harvest** mood for the upcoming
Sankranthi / Pongal festival in **Andhra Pradesh, Telangana, Tamil Nadu, Kerala, Karnataka**.

## Quick start

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env   # then put your Gemini key in .env
python main.py                # all 5 states
python main.py --states "Tamil Nadu" kerala
python main.py --no-save
pytest                        # offline tests, no API key needed
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env          # then put your Gemini key in .env
python main.py
python main.py --states "Tamil Nadu" kerala
python main.py --no-save
pytest                        # offline tests, no API key needed
```

Output: Markdown printed to the terminal, plus JSON + Markdown files in `./reports/`.

## How it works

```
CLI -> allow-listed states -> ChatPromptTemplate (CoT) -> Gemini .with_structured_output(StateSentiment)
    -> .with_retry -> chain.batch (parallel, per-state error isolation) -> RegionReport -> JSON / Markdown
```

**Chain-of-Thought prompt** (`prompts.py`): the model must work through 7 ordered steps (festival profile,
cultural mood, harvest conditions, business demand, risks, scoring, self-check) and record each in the
`reasoning_steps` field. The reasoning is therefore structured, validated and shown in the report.

## Structure (modularity)

| File | Responsibility |
|---|---|
| `config.py` | Env/.env settings, validation, `SecretStr` API key |
| `states.py` | Allow-list of states + local festival context |
| `prompts.py` | CoT system/human prompt |
| `schemas.py` | Pydantic output contract, score labels, regional aggregate |
| `llm.py` | Gemini client factory (only place touching the Gemini SDK) |
| `chain.py` | LCEL chain, retries, parallel batch, failure isolation |
| `report.py` | Markdown/JSON rendering and safe file writing |
| `cli.py` / `main.py` | Argument parsing, exit codes |
| `exceptions.py` | Typed errors |

## Secure coding

- API key only from environment/`.env`; held as `SecretStr` (never in `repr`/logs); `.env` is git-ignored.
- User input is never placed in the prompt: states must match an allow-list, so no prompt injection.
- LLM output is schema-validated (score ranges, list sizes); identity fields are overwritten in code.
- Fixed output file names, resolved output directory, no `eval`/shell calls, error messages truncated.
- Last-resort handler prints only the exception type, not tracebacks that could expose secrets.

## Error handling

- Missing/invalid config -> `ConfigError`; bad state -> `InvalidStateError` (exit code 2).
- Transient API/network errors -> retried by the Gemini client (`max_retries`, `timeout`).
- Malformed or invalid structured output -> retried by `Runnable.with_retry` with exponential backoff.
- One state failing does not stop the rest (`return_exceptions=True`); exit code 1 signals partial failure;
  `AnalysisError` only if all states fail.

## Notes and limits

- Gemini has **no live data** here; results are informed estimates from model knowledge. The prompt tells
  the model not to invent statistics and to lower its confidence when unsure.
- Default model is `gemini-2.5-flash`; change with `--model` or `GEMINI_MODEL`.
- Exit codes: 0 ok, 1 partial failure, 2 config/input error, 3 unexpected, 130 interrupted.
