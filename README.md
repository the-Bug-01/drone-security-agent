# Drone Security Analyst Agent

Prototype for the FlytBase Agentic AI assignment. A docked drone patrols a warehouse campus; the agent
reads its telemetry and (simulated) video frames, recognises objects and activity, remembers them across
frames, raises security and drone-safety alerts, and indexes every frame for search and Q&A.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q test_agent.py
```

## LLM (optional)
The app runs fully offline with a rule-based extractor. To switch on the LLM extractor and LLM-phrased
answers, set **one** of these as an environment variable or a Streamlit secret:
`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or `GEMINI_API_KEY` (optionally `LLM_MODEL`).

## Layout
| File | Role |
|---|---|
| `simulator.py` | day of frames + telemetry + ground truth; 3 scenarios |
| `extractor.py` | object/event extraction: offline rules or LLM structured JSON (with fallback) |
| `memory.py` | cross-frame re-identification, dwell time, visits, gate entries |
| `rules.py` | 11 security + drone-safety rules with cooldown dedup |
| `index.py` | SQLite frame/detection/alert index with FTS5 |
| `agent.py` | pipeline, summary, recommendations, Q&A, evaluation |
| `app.py` | Streamlit dashboard |
| `test_agent.py` | pytest suite |
