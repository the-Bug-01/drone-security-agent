# 🛰️ Drone Security Analyst Agent

[![Live app](https://img.shields.io/badge/Live%20app-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://drone-security-agent-12.streamlit.app/)
![Tests](https://img.shields.io/badge/tests-41%20passing-2ea44f)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Gemini%20(free%20tier)-4285F4?logo=google&logoColor=white)

**Live demo: https://drone-security-agent-12.streamlit.app/**

A docked drone patrols a warehouse campus every day. This agent reads the drone's **telemetry** and
**video frames** (simulated as text descriptions, as the brief allows), recognises people, vehicles and
activity, **remembers them across the whole day**, raises **security and drone-safety alerts**, groups them
into **incidents with a risk score**, indexes **every frame** for search, and answers follow-up questions
through a **tool-using LLM agent**.

> Built for the FlytBase *Agentic AI Engineer* assignment.

![Overview](screenshot_overview.png)

## What it does

| Capability | How |
|---|---|
| **Understand frames** | Gemini extracts objects as structured JSON (type, colour, make/model, action, re-ID cues), with an offline rule extractor as a fallback |
| **Remember across frames** | Entity memory re-identifies objects: *"blue Ford F150 entered 2 times today"*, *"person in dark hoodie at the gate for 7 min"* |
| **Alert** | 11 rules (perimeter breach, loitering, night trespass, night vehicle, repeat vehicle, no-parking, unattended package, door open at night, low battery, geofence altitude, high wind) with a 30-minute de-duplication cooldown |
| **Correlate incidents** | Related alerts are merged into incidents (shared entity, same or neighbouring zone, within 20 min), scored 0-100 and narrated |
| **Index every frame** | SQLite with FTS5: query by object, zone, time window or free text, plus a read-only SQL box |
| **Answer questions** | A ReAct-style agent: the LLM chooses tools (index search, entity history, alerts, incidents) and the UI shows each step |
| **Summarise** | A one-sentence summary of the whole day |
| **Score itself** | Every simulated frame carries ground truth, so detection and alert precision/recall are computed on each run |

## Architecture

```mermaid
flowchart LR
    SIM["Drone simulator<br/>frames + telemetry<br/>+ ground truth"] --> EXT["Extractor<br/>Gemini JSON, batched + cached<br/>(rules fallback)"]
    EXT --> MEM["Cross-frame memory<br/>re-ID, dwell, visits"]
    MEM --> RULES["Rule engine<br/>security + drone safety<br/>cooldown dedup"]
    RULES --> INC["Incident correlation<br/>risk score + narrative"]
    EXT --> IDX[("SQLite frame index<br/>+ FTS5")]
    MEM --> IDX
    RULES --> IDX
    IDX --> AG["Tool-using agent<br/>LLM picks tools"]
    MEM --> AG
    INC --> AG
    INC --> UI["Streamlit dashboard"]
    RULES --> UI
    AG --> UI
```

**Design choices**
* **The LLM does perception and language; deterministic code does the decisions.** Alerts come from explicit,
  testable rules over memory, so they are explainable and never hallucinated.
* **Batching and caching.** Frames go to the LLM in batches of up to 60 per request and answers are cached by
  description, which keeps the app inside Gemini's free-tier rate limit (a whole day is about 2-3 requests).
* **Graceful degradation.** If the LLM fails (quota, network), each frame falls back to the rule extractor,
  and the UI says so in red. The app never stops working.

## Results

Benchmark (Evaluation tab), offline rule extractor vs. ground truth:

| Scenario | Detection recall | Alert recall | Alert precision |
|---|---|---|---|
| Standard day (break-in attempt, F150 visits) | 1.00 | 1.00 | 1.00 |
| Quiet business day (control, should raise nothing) | 1.00 | 1.00 | 1.00 |
| Paraphrase stress test (unseen wording) | 0.64 | **0.25** | 1.00 |

What these taught me:
* **The control day found a real false alarm.** A delivery truck at the loading bay was flagged as a fire-lane
  violation. The rule now allows trucks and vans unloading during business hours.
* **Keyword rules do not generalise.** On reworded events ("hooded figure lurking", "scaling the boundary wall")
  the rule extractor catches only 25% of alerts. This is why the LLM extractor exists. A test with a correct
  LLM output shows the rest of the pipeline (memory, rules) then reaches 100% alert recall, so the gap is
  purely in perception. Run the benchmark in the live app to see Gemini's numbers.

| Incidents | Memory |
|---|---|
| ![Incidents](screenshot_incidents.png) | ![Memory](screenshot_memory.png) |

![Evaluation](screenshot_evaluation.png)

## Scaling path

* **Ingest:** one stream per dock into a queue (Kafka/Kinesis); stateless extraction workers scale horizontally.
* **Vision:** a detector + tracker (YOLO + ByteTrack) on every frame, with a VLM caption only when the scene changes,
  so LLM cost grows with *activity*, not video length.
* **Memory:** per-site entity store keyed by track id plus appearance embeddings (CLIP) for re-ID across days.
* **Index:** Postgres/TimescaleDB for telemetry and detections, pgvector for semantic frame search.
* **Alerts:** rules evaluated on the stream with per-entity cooldowns, pushed over webhooks/SMS; LLM triage only for
  ambiguous cases.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q test_agent.py
```

Optional LLM: set **one** of `GEMINI_API_KEY` (free at aistudio.google.com), `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`
as an environment variable or Streamlit secret. Without a key the app runs fully offline.

## Files

| File | Role |
|---|---|
| `simulator.py` | A day of frames + telemetry + ground truth; 3 scenarios |
| `extractor.py` | Object extraction: Gemini structured JSON (batched, cached, rate-limit aware) or offline rules |
| `memory.py` | Cross-frame re-identification, dwell time, visits, gate entries |
| `rules.py` | 11 security and drone-safety rules with cooldown |
| `incidents.py` | Alert correlation, risk scoring, narratives |
| `index.py` | SQLite frame/detection/alert index with FTS5 |
| `agent.py` | The pipeline, summary, recommendations, rule-based Q&A, evaluation |
| `agent_loop.py` | Tool-using LLM agent for follow-up questions |
| `llm.py` | Provider layer: Gemini, OpenAI, Claude |
| `app.py` | Streamlit dashboard |
| `test_agent.py` | 41 pytest tests |

## How I used AI tools

The code was written with Claude Code, directed step by step: I set the scope from the brief, asked for a
simulator with ground truth first so every later change could be measured, reviewed the rule and memory logic,
and used the benchmark to decide what to change (the loading-bay false alarm, then the LLM extractor for reworded
events, then batching once the free tier's rate limit showed up in testing).
