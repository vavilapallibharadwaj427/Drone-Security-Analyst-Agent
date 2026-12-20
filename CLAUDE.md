# Project: Drone Security Analyst Agent (FlytBase hiring assignment)

## Goal
A prototype agent that monitors a fixed property through a docked drone. It ingests drone
telemetry + video frames, detects objects/events, keeps context across the whole day, logs
events, raises security/safety alerts from defined rules, indexes every frame for querying by
time or object, and answers follow-up questions. Evaluators only see: deployed app, report,
video. They never read code — so everything must be visible and clear in the UI.

## Stack (do not change without asking me)
- Python 3.12, Streamlit (dashboard + deployment on Streamlit Community Cloud)
- SQLite (structured frame/event/alert index) via the standard sqlite3 module
- Semantic search: embeddings from the LLM provider, fallback to our own TF-IDF (src/tfidf.py).
  scikit-learn was dropped: Windows Smart App Control blocks its DLLs on the dev PC
- LLM + vision: Google Gemini (google-genai SDK), API key from env var GEMINI_API_KEY
  (read from st.secrets when deployed)
- OpenCV for sampling frames from a real video (offline preprocessing only)
- pytest for tests
- Keep requirements light: NO torch / transformers in the deployed app.

## Architecture
simulator/ingest -> telemetry+frame fusion (by timestamp) -> detection (structured events)
-> entity memory (tracks same object across frames) -> rule engine (alerts) + frame index
-> agent (LLM with tools) -> Streamlit dashboard

## Folder layout
app.py                      Streamlit entry point
src/models.py               dataclasses: Telemetry, Frame, Detection, Event, Alert, Entity
src/simulator.py            generates a 24h scenario of telemetry + frame descriptions
src/ingest.py               fuses telemetry and frames by timestamp
src/detection.py            frame text -> structured detections (rule parser + LLM fallback)
src/memory.py               entity tracker (re-identification, counts, dwell time)
src/rules.py + rules.yaml   alert rule engine, severity LOW/MEDIUM/HIGH/CRITICAL
src/index.py                SQLite + vector index, query by time / object / free text
src/llm.py                  provider wrapper with MOCK mode (works with no API key)
src/agent.py                Q&A agent with tools, video summary, recommendations
src/query.py                plain-language questions -> index queries, used without an LLM
src/explain.py              explains HIGH and CRITICAL alerts
src/prompts.py              every LLM prompt
src/charts.py               dashboard charts
src/pipeline.py             runs everything, plus a command line
scripts/caption_video.py    real video -> sampled frames -> VLM captions -> JSON
data/                       generated scenarios, captions JSON, sqlite db
tests/                      pytest
docs/                       architecture diagram, process notes

## Rules for you (Claude)
- Work phase by phase. Before writing code for a phase, show me a short plan and wait for OK.
- Keep functions small, typed, with docstrings. No over-engineering.
- Everything must run with NO API key (MOCK mode) so tests and the demo never break.
- After each phase: run the tests, show me the output, and list what I should verify by hand.
- Log output format must match exactly:
  - Log:   "Blue Ford F150 spotted at garage, 12:00."
  - Alert: "Person loitering at main gate, 00:01."
- Never commit secrets. Use .env locally (gitignored) and st.secrets in deployment.
- Tell me when you make an assumption so I can note it in my report.
