# Architecture

## Current prototype

```mermaid
flowchart LR
    sim[Simulated day<br>246 frames] --> ingest
    vid[Real video] --> cap[Gemini vision captions<br>prepared offline] --> ingest
    tel[Drone telemetry] --> ingest
    ingest[Ingest<br>match by time] --> detect[Detection<br>word parser, LLM if unsure]
    detect --> memory[Entity memory<br>visits, dwell time]
    memory --> rules[Rule engine<br>decides alerts]
    rules --> explain[LLM explains<br>HIGH and CRITICAL alerts]
    explain --> index[(Index<br>SQLite + search)]
    index --> agent[Agent<br>LLM with 5 tools]
    index --> ui[Streamlit dashboard]
    agent --> ui
```

| Step | File | What it does |
|---|---|---|
| Ingest | `src/ingest.py` | Matches each frame to the closest telemetry reading and streams frames in order |
| Detection | `src/detection.py` | Turns a description into objects with attributes. Asks the LLM only when unsure |
| Entity memory | `src/memory.py` | Recognizes an object seen before, and counts visits and time parked |
| Rule engine | `src/rules.py`, `src/rules.yaml` | Raises alerts from seven rules and suppresses repeats |
| Explanation | `src/explain.py` | Explains serious alerts using the object's history |
| Index | `src/index.py`, `src/tfidf.py` | Stores everything, and searches by time, object or free text |
| Agent | `src/agent.py` | Answers questions by calling tools, and checks the frame IDs it cites |
| Dashboard | `app.py`, `src/charts.py` | Shows all of the above |

If Gemini is unavailable, every step that uses it falls back to rules, templates or word matching.

## Production scale: many drones and many properties

```mermaid
flowchart LR
    subgraph site[Each property]
        d1[Drone 1] --> edge1[Edge detector<br>small YOLO model]
        d2[Drone N] --> edge2[Edge detector<br>small YOLO model]
    end
    edge1 -- telemetry and active frames --> bus[[MQTT to Kafka<br>one topic per drone]]
    edge2 -- telemetry and active frames --> bus
    bus --> proc[Stream processors<br>detection, memory, rules]
    proc -- unclear or important frames --> vlm[Vision language model]
    vlm --> proc
    proc --> db[(PostgreSQL + pgvector<br>separated by customer)]
    proc --> img[(Image storage)]
    proc --> alert[Alert service<br>repeats, escalation, delivery]
    alert --> guard[Guard phone, text, webhook]
    db --> api[Agent and query API]
    api --> dash[Customer dashboards]
```

- **Edge detector:** a small model on the drone or dock drops empty frames. Only frames with a person,
  vehicle or other change are sent on, which removes most of the vision model cost.
- **One topic per drone:** keeps each drone's frames in order and lets work be spread across machines.
- **Stream processors:** the current pipeline steps, with entity memory moved from Python to shared
  storage so that any worker can continue any drone's stream.
- **Separated by customer:** every row carries a customer ID, and database rules stop one customer from
  reading another's data.
- **Alert service:** removes repeats across drones, and escalates if nobody responds.
