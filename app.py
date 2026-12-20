"""Streamlit dashboard for the Drone Security Analyst Agent. Run: streamlit run app.py"""

from __future__ import annotations

import json
from datetime import datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agent import AgentAnswer, SecurityAgent, clock
from src.charts import (
    KIND_COLORS, SEVERITY_COLORS, SEVERITY_ICONS, day_charts, kind_of, property_map, visit_chart,
    zone_name,
)
from src.ingest import load_scenario
from src.llm import LLMClient
from src.memory import describe
from src.models import ZONES, Alert, Event, Frame
from src.pipeline import RunResult, run
from src.rules import SEVERITY_ORDER

ROOT = Path(__file__).parent
SOURCES = {
    "Simulated day": ROOT / "data/scenario_day1.json",
    "Real video": ROOT / "data/video_captions.json",
}
SPEEDS = {"Slow": 2.0, "Normal": 1.0, "Fast": 0.4}  # seconds per frame
EXAMPLES = {
    "Simulated day": [
        "What happened after midnight?", "How many times did the blue truck come?",
        "Show all critical alerts", "Was anyone near the fence?", "What should I do today?",
    ],
    "Real video": [
        "What objects were in the video?", "Was there a bicycle?", "How many people were seen?",
        "Were there any alerts?", "Summarize the video in one sentence",
    ],
}
ARCHITECTURE = """
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.4;
  node [shape=box, style="rounded,filled", fillcolor="#191919", color="#474747",
        fontcolor="#efefef", fontname="sans-serif", fontsize=12, margin="0.16,0.1"];
  edge [color="#9c9c9c", fontcolor="#9c9c9c", fontname="sans-serif", fontsize=10];
  sim [label="Simulated day\\n246 frames"]; video [label="Real video\\nGemini vision captions"];
  tel [label="Drone telemetry"];
  fuse [label="Ingest\\nmatch by time"]; detect [label="Detection\\nparser, LLM if unsure"];
  memory [label="Entity memory\\nvisits, dwell time"];
  rules [label="Rule engine\\ndecides alerts", color="#f18a59"];
  explain [label="LLM explains\\nserious alerts", color="#338ced"];
  index [label="Index\\nSQLite + search"]; agent [label="Agent\\nLLM with 5 tools", color="#338ced"];
  ui [label="Dashboard"];
  sim -> fuse; video -> fuse; tel -> fuse; fuse -> detect -> memory -> rules -> explain -> index;
  index -> agent -> ui; index -> ui;
}
"""


def api_key() -> str | None:
    """Read the Gemini key from Streamlit secrets, if there is one."""
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except FileNotFoundError:
        return None


@st.cache_resource
def client(live: bool) -> LLMClient:
    """One shared LLM client per mode."""
    return LLMClient(api_key(), mock=not live)


# cache_resource rather than cache_data: the result holds an open SQLite connection.
@st.cache_resource(max_entries=8, show_spinner="Analyzing the footage. With Gemini this can take up to a minute...")
def process(source: str, live: bool, run_number: int) -> RunResult:
    """Run the whole pipeline once and share the result between visitors."""
    return run(load_scenario(SOURCES[source]), client(live))


@st.cache_data(max_entries=8, show_spinner="Writing the summary...")
def summarize(source: str, live: bool, run_number: int) -> tuple[AgentAnswer, AgentAnswer]:
    """The one-sentence summary and the daily brief."""
    agent = SecurityAgent(process(source, live, run_number).index, client(live))
    return agent.summary(), agent.daily_brief()


def severity_label(severity: str) -> str:
    """Severity with an icon, so color is never the only signal."""
    return f"{SEVERITY_ICONS[severity]} {severity}"


def frame_table(frames: list[Frame], scores: list[float] | None = None) -> None:
    """Show frames as a table."""
    rows = pd.DataFrame({
        "Frame": [f.frame_id for f in frames],
        "Time": [clock(f.timestamp) for f in frames],
        "Zone": [zone_name(f.zone) for f in frames],
        "Description": [f.description for f in frames],
    })
    if scores is not None:
        rows.insert(0, "Match", scores)
    st.caption(f"{len(frames)} frame{'' if len(frames) == 1 else 's'}")
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "Match": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f", width="small"),
        "Description": st.column_config.TextColumn(width="large"),
    })


def event_table(events: list[Event]) -> None:
    """Show log lines as a table."""
    st.caption(f"{len(events)} event{'' if len(events) == 1 else 's'}")
    st.dataframe(pd.DataFrame({
        "Time": [clock(e.timestamp) for e in events],
        "Log": [e.log_line for e in events],
        "Zone": [zone_name(e.zone) for e in events],
        "Object": [e.object_type.capitalize() for e in events],
        "Frame": [e.frame_id for e in events],
        "Entity": [e.entity_id for e in events],
    }), hide_index=True, width="stretch",
        column_config={"Log": st.column_config.TextColumn(width="large")})


def alert_card(alert: Alert, compact: bool = False) -> None:
    """Show one alert with what to do, why, and the evidence."""
    with st.container(border=True):
        st.markdown(f"**{severity_label(alert.severity)}**  \n{alert.message}")
        st.markdown(f"**Action:** {alert.recommendation}")
        if compact:
            return
        if alert.explanation:
            writer = "Gemini" if alert.explanation_source == "gemini" else "Built from the object's history"
            st.markdown(f"**Why it matters:** {alert.explanation}")
            st.caption(f"Explanation: {writer}")
        st.caption(f"Rule {alert.rule_id} · Evidence: {', '.join(alert.frame_ids)}")


# ---- page sections ----

def sidebar() -> tuple[str, bool]:
    """Draw the controls. Returns the data source and whether Gemini is on."""
    with st.sidebar:
        st.title("🛡️ Drone Security Analyst")
        st.caption("Watches a property through a docked drone, logs activity and raises alerts.")
        source = st.radio("Data source", list(SOURCES), key="source",
                          help="Simulated day: 24 hours of patrols. Real video: 53 seconds of real footage.")
        has_key = not client(True).is_mock
        live = st.toggle("Use Gemini", value=has_key, disabled=not has_key,
                         help="Off: everything runs on rules and templates, with no AI calls.")
        if st.button("▶ Run agent", type="primary", width="stretch",
                     help="Process the footage again and replay it from the start."):
            st.session_state.run_number += 1
            st.session_state.update(position=0, playing=True)
        st.select_slider("Playback speed", list(SPEEDS), value="Normal", key="speed")
        st.divider()
        if not live:
            st.info("**Mock mode.** No AI calls. Alerts are identical in both modes.", icon="⚪")
        elif client(True).last_error:
            st.warning("**Gemini is not responding.** Rules and templates are filling in.", icon="🟡")
        else:
            st.success("**Live Gemini** is connected.", icon="🟢")
    return source, live


def header(source: str, result: RunResult, summary: AgentAnswer) -> None:
    """Draw the summary sentence and headline numbers."""
    st.title("Simulated property, 24 hours" if source == "Simulated day" else "Real video, parking area")
    st.markdown(f"##### {summary.text}")
    counts = result.alerts_by_severity()
    breakdown = " · ".join(f"{SEVERITY_ICONS[name]} {n} {name.lower()}" for name, n in counts.items() if n)
    kinds = [kind_of(entity.object_type) for entity in result.entities]
    columns = st.columns(5)
    columns[0].metric("Frames processed", result.frames_processed, border=True)
    columns[1].metric("Events logged", len(result.events), border=True)
    columns[2].metric("Alerts", len(result.alerts), border=True)
    columns[3].metric("People", kinds.count("Person"), border=True)
    columns[4].metric("Vehicles", kinds.count("Vehicle"), border=True)
    st.caption(f"Alerts by severity: {breakdown}" if breakdown else "No rule was broken, so there are no alerts.")


def live_feed(result: RunResult) -> None:
    """Replay the frames. While playing, only this part of the page refreshes."""
    interval = SPEEDS[st.session_state.speed] if st.session_state.playing else None
    st.fragment(_player, run_every=interval)(result)


def _player(result: RunResult) -> None:
    """Draw the player controls and the current frame."""
    state = st.session_state
    play, skip, _ = st.columns([1, 2, 4], vertical_alignment="center")
    if play.button("⏸ Pause" if state.playing else "▶ Play", width="stretch"):
        state.playing = not state.playing
        st.rerun()
    only_active = skip.toggle("Skip uneventful frames", value=True, key="skip")

    frames = result.index.frames_between()
    if only_active:
        active = {e.frame_id for e in result.events} | {f for a in result.alerts for f in a.frame_ids}
        frames = [frame for frame in frames if frame.frame_id in active]
    last = len(frames) - 1
    if state.playing:
        state.position += 1
        if state.position >= last:
            state.playing = False
            state.position = last
            st.rerun()
    state.position = min(state.position, last)
    st.slider("Frame", 0, last, key="position", label_visibility="collapsed")
    frame = frames[state.position]
    _frame_view(result, frame)


def _frame_view(result: RunResult, frame: Frame) -> None:
    """Show one frame with its telemetry and detections, and the alerts raised so far."""
    main, side = st.columns([3, 2], gap="large")
    with main:
        st.markdown(f"##### {clock(frame.timestamp)} · {zone_name(frame.zone)} · {frame.frame_id}")
        if frame.thumbnail and (ROOT / frame.thumbnail).exists():
            st.image(str(ROOT / frame.thumbnail), width="stretch")
        with st.container(border=True):
            st.caption("What the camera sees" + ("" if frame.thumbnail else " (simulated frame)"))
            st.markdown(f"##### {frame.description}")
            if frame.risk_hint:
                st.caption(f"Vision model's hint: {frame.risk_hint}")
        reading = result.index.telemetry_for(frame.frame_id)
        if reading:
            cells = st.columns(3)
            cells[0].metric("Battery", f"{reading.battery_pct:.0f}%")
            cells[1].metric("Altitude", f"{reading.altitude_m:.0f} m")
            cells[2].metric("Wind", f"{reading.wind_speed_mps:.1f} m/s")
        lines = [event.log_line for event in result.events if event.frame_id == frame.frame_id]
        st.caption("Logged from this frame")
        st.code("\n".join(lines) or "Nothing to log.", language=None, wrap_lines=True)
    with side:
        raised = [alert for alert in result.alerts if alert.timestamp <= frame.timestamp]
        st.markdown(f"##### Alerts so far: {len(raised)}")
        for alert in raised[::-1][:4]:
            if alert.timestamp == frame.timestamp:
                st.markdown(":red[**New alert**]")
            alert_card(alert, compact=True)
        if not raised:
            st.caption("No alerts yet. They appear here as they fire." if result.alerts
                       else "Nothing in this footage breaks a rule.")


def alerts_tab(result: RunResult, brief: AgentAnswer) -> None:
    """Alert table, details and the end-of-day brief."""
    if not result.alerts:
        st.success("No alerts. Nothing in this footage broke a security or safety rule.")
    else:
        present = [s for s in SEVERITY_ORDER if any(a.severity == s for a in result.alerts)]
        chosen = st.pills("Severity", present, selection_mode="multi", default=present,
                          format_func=severity_label)
        alerts = [alert for alert in result.alerts if alert.severity in chosen]
        table = pd.DataFrame({
            "Severity": [severity_label(a.severity) for a in alerts],
            "Time": [clock(a.timestamp) for a in alerts],
            "Alert": [a.message for a in alerts],
            "Recommended action": [a.recommendation for a in alerts],
        })
        styled = table.style.map(_severity_style, subset=["Severity"])
        st.dataframe(styled, hide_index=True, width="stretch", column_config={
            "Alert": st.column_config.TextColumn(width="large"),
            "Recommended action": st.column_config.TextColumn(width="large")})
        st.markdown("##### Details and evidence")
        columns = st.columns(2)
        for number, alert in enumerate(alerts):
            with columns[number % 2]:
                alert_card(alert)
    with st.expander("End-of-day security brief", expanded=not result.alerts, icon="📋"):
        st.markdown(brief.text)
        st.caption("Written by " + ("Gemini from the recorded facts" if brief.source == "gemini" else "template"))


def _severity_style(label: str) -> str:
    """Color the text of a severity cell."""
    return f"color: {SEVERITY_COLORS[label.split()[-1]]}; font-weight: 600"


def event_log_tab(result: RunResult) -> None:
    """The event log with filters."""
    kinds_column, zones_column, time_column = st.columns(3)
    kinds = kinds_column.multiselect("Objects", list(KIND_COLORS), default=["Person", "Vehicle"],
                                     help="'Other' covers animals such as cats and birds.")
    zones = zones_column.multiselect("Zones", ZONES, format_func=zone_name, placeholder="All zones")
    first, last = time_column.slider("Time", time(0, 0), time(23, 59), (time(0, 0), time(23, 59)),
                                     format="HH:mm")
    event_table([
        event for event in result.events
        if kind_of(event.object_type) in kinds
        and (not zones or event.zone in zones)
        and first <= event.timestamp.time().replace(second=0) <= last
    ])


def frame_index_tab(result: RunResult) -> None:
    """Search the index in three ways."""
    index = result.index
    mode = st.segmented_control("Search by", ["Object", "Time", "Free text"], default="Object")
    if mode == "Time":
        day = index.frames_between()[0].timestamp.date()
        start_column, end_column = st.columns(2)
        stamps = [frame.timestamp for frame in index.frames_between()]
        start = start_column.time_input("From", stamps[0].time().replace(second=0), step=60)
        end = end_column.time_input("To", stamps[-1].time().replace(second=0), step=60)
        frame_table(index.frames_between(
            datetime.combine(day, start), datetime.combine(day, end.replace(second=59))))
    elif mode == "Free text":
        text = st.text_input("Describe what you are looking for", "anything suspicious near the gate")
        hits = index.semantic_search(text) if text else []
        st.caption(f"Search method: {index.search_mode}")
        frame_table([hit.frame for hit in hits], [hit.score for hit in hits])
    elif mode == "Object":
        name = st.text_input("Object", "truck" if result.alerts else "car",
                             help="Try: truck, pickup, F150, white sedan, vehicle, people, cat")
        event_table(index.events_by_object(name) if name else [])
        st.caption("'pickup' and 'F150' count as trucks, and 'vehicle' finds every vehicle type.")


def entities_tab(result: RunResult) -> None:
    """Every tracked object with its visits."""
    st.caption("The agent recognizes an object it has seen before, so a returning vehicle counts as one "
               "vehicle with several visits.")
    kinds = st.pills("Show", list(KIND_COLORS), selection_mode="multi", default=["Person", "Vehicle"])
    chart = visit_chart(result.index, kinds)
    if chart is None:
        st.info("Nothing to show for this selection.")
        return
    st.altair_chart(chart, width="stretch", theme=None)
    shown = [entity for entity in result.entities if kind_of(entity.object_type) in kinds]
    st.dataframe(pd.DataFrame({
        "ID": [e.entity_id for e in shown],
        "Object": [describe(e.object_type, e.attributes) for e in shown],
        "Visits": [e.visit_count for e in shown],
        "First seen": [clock(e.first_seen) for e in shown],
        "Last seen": [clock(e.last_seen) for e in shown],
        "Zones": [", ".join(zone_name(zone) for zone in e.zones_visited) for e in shown],
        "Known vehicle": [e.is_known for e in shown],
    }), hide_index=True, width="stretch")


def ask_tab(source: str, live: bool, run_number: int, result: RunResult) -> None:
    """Chat with the agent."""
    key = (source, live, run_number)
    if st.session_state.get("chat_key") != key:
        st.session_state.update(
            chat_key=key, agent=SecurityAgent(result.index, client(live)), chat=[])
    st.caption("Ask in plain language. Follow-up questions such as \"did it come back?\" work too. "
               "Answers cite the frames they come from.")
    asked = None
    with st.container(horizontal=True):
        for example in EXAMPLES[source]:
            if st.button(example):
                asked = example
    history = st.container()
    asked = st.chat_input("Ask about this footage") or asked
    if asked:
        with st.spinner("Checking the records..."):
            st.session_state.chat.append((asked, st.session_state.agent.ask(asked)))
    for question, answer in st.session_state.chat:
        history.chat_message("user").markdown(question)
        with history.chat_message("assistant"):
            st.markdown(answer.text)
            writer = "Gemini" if answer.source == "gemini" else "Rules, without AI"
            steps = f" · Looked up: {', '.join(answer.tools_used)}" if answer.tools_used else ""
            st.caption(f"Answered by: {writer}{steps}")


def map_tab(result: RunResult) -> None:
    """The day on a timeline and the property on a map."""
    for chart in day_charts(result.index):
        st.altair_chart(chart, width="stretch", theme=None)
    readings = result.index.telemetry_between()
    if len({reading.zone for reading in readings}) < 2:
        st.caption("The camera stayed over one zone, so there is no flight path to map.")
        return
    st.markdown("##### Property map")
    first, last = st.slider("Hours shown", 0, 24, (0, 24))
    readings = [reading for reading in readings if first <= reading.timestamp.hour < last]
    if not readings:
        st.info("The drone was in its dock during these hours.")
        return
    st.altair_chart(property_map(result.index, readings), width="stretch", theme=None)
    st.caption("Circle size shows how many frames were taken over each zone, and thin lines show the "
               "drone's path. The property is fictional, so this is a plan view rather than a street map.")


def about_tab() -> None:
    """How it works, how it would scale, and credits."""
    st.markdown("##### How it works")
    st.graphviz_chart(ARCHITECTURE, width="stretch")
    left, right = st.columns(2, gap="large")
    left.markdown("""
**Rules decide, the AI explains.** Fixed rules raise every alert, so the same footage always gives the
same alerts, and they still fire when the AI is unavailable. Gemini reads unusual frames, explains
serious alerts and answers questions.

**It remembers.** Each object is compared with everything seen that day, so the agent can tell a first
visit from a second one and measure how long a car has been parked.

**Answers are checked.** The agent must look facts up with tools, and any frame ID that the tools did
not return is removed from its answer.
""")
    right.markdown("""
**How it would scale to many drones**
- Each drone publishes telemetry and frames to its own message topic.
- A small detector on the drone or dock drops empty frames, so only a few reach the costly vision model.
- Separate workers handle detection, memory and rules, and are added as drones are added.
- PostgreSQL with vector search replaces SQLite, with each customer's data kept apart.
- An alert service handles repeats, escalation and delivery by phone or text.
""")
    st.markdown("##### Known limits")
    st.markdown("""
- The simulated day uses text descriptions in place of images. The real video uses Gemini's captions of
  real frames, prepared in advance, with made-up telemetry.
- Objects are recognized by their description, not by face or license plate, so two look-alikes can be
  counted as one.
""")
    source = json.loads(SOURCES["Real video"].read_text(encoding="utf-8"))["source"]
    st.caption(f"Video: [{source['title']}]({source['url']}), {source['license']}. Frames were sampled and resized.")


def main() -> None:
    """Draw the page."""
    st.set_page_config("Drone Security Analyst", "🛡️", layout="wide")
    for name, value in {"run_number": 0, "position": 0, "playing": False}.items():
        st.session_state.setdefault(name, value)
    source, live = sidebar()
    if st.session_state.get("shown_source") != source:
        st.session_state.update(shown_source=source, position=0, playing=False)
    run_number = st.session_state.run_number
    result = process(source, live, run_number)
    summary, brief = summarize(source, live, run_number)
    header(source, result, summary)

    tabs = st.tabs(["Live feed", "Alerts", "Event log", "Frame index", "Entities", "Ask the agent",
                    "Map and timeline", "About"])
    with tabs[0]:
        live_feed(result)
    with tabs[1]:
        alerts_tab(result, brief)
    with tabs[2]:
        event_log_tab(result)
    with tabs[3]:
        frame_index_tab(result)
    with tabs[4]:
        entities_tab(result)
    with tabs[5]:
        ask_tab(source, live, run_number, result)
    with tabs[6]:
        map_tab(result)
    with tabs[7]:
        about_tab()


main()
