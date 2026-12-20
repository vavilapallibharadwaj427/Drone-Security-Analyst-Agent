"""The question-answering agent: an LLM that calls tools, with a rule-based backup.

Both paths read the same index, and both cite frame IDs and times.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from src.index import FrameIndex, resolve_objects
from src.ingest import Scenario
from src.llm import LLMClient
from src.memory import describe, ordinal
from src.models import ZONES, Alert, Entity, Event, Frame
from src.prompts import AGENT_SYSTEM, DAILY_BRIEF, SUMMARY
from src.query import run_query
from src.rules import SEVERITY_ORDER

MAX_STEPS = 6
MAX_ROWS = 40  # rows a tool returns to the LLM
MAX_BULLETS = 8
REMEMBERED_TURNS = 4

_FRAME_ID = re.compile(r"\bF\d{4}\b")
_PRONOUN = re.compile(r"\b(?:it|its|they|them|he|she|him|her|that one|this one)\b", re.IGNORECASE)
_SUMMARY_WORDS = re.compile(r"\bsummar\w*|\boverview\b|\bone sentence\b", re.IGNORECASE)
_BRIEF_WORDS = re.compile(r"\bbrief\w*|\breport\b|\brecommend\w*|\bshould i do\b", re.IGNORECASE)
_LIST_WORDS = re.compile(
    r"\b(?:what|which|list|all)\b.*\b(?:objects?|things|see|seen|entities)\b", re.IGNORECASE)
_COUNT_WORDS = re.compile(r"\bhow (?:many|often)\b|\bnumber of\b|\bcount\b", re.IGNORECASE)

_TIME = {"type": "string", "description": "Time of day as HH:MM, 24-hour. Optional."}
_ZONE = {"type": "string", "enum": list(ZONES), "description": "Optional."}


def _tool(name: str, description: str, required: list[str] | None = None, **properties: Any) -> dict:
    """Describe one tool in the format the LLM expects."""
    schema = {"type": "object", "properties": properties, "required": required or []}
    return {"name": name, "description": description, "parameters_json_schema": schema}


TOOLS = [
    _tool("query_frames", "List every frame in a period, including uneventful ones.",
          start=_TIME, end=_TIME),
    _tool("query_events", "List sightings of people, vehicles and animals, with visit counts per "
          "object. Leave object_name out to get everything that was seen.",
          object_name={"type": "string", "description": "e.g. 'truck', 'blue car', 'people'"},
          start=_TIME, end=_TIME, zone=_ZONE),
    _tool("get_alerts", "List alerts raised by the security and safety rules, with the "
          "recommended action.",
          severity={"type": "string", "enum": list(SEVERITY_ORDER)}, start=_TIME, end=_TIME),
    _tool("entity_history", "Full history of one tracked object, using an entity_id that "
          "another tool returned.", ["entity_id"], entity_id={"type": "string"}),
    _tool("semantic_search", "Find frames by meaning, for anything the other tools cannot "
          "express.", ["text"], text={"type": "string"}),
]


@dataclass
class AgentAnswer:
    """An answer with its evidence and how it was produced."""

    text: str
    frame_ids: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    source: str = "rules"  # "gemini" or "rules"


class SecurityAgent:
    """Answers questions about one processed scenario and remembers the conversation."""

    def __init__(self, index: FrameIndex, llm: LLMClient | None = None) -> None:
        self._index = index
        self._llm = llm
        self._frames = {frame.frame_id: frame for frame in index.frames_between()}
        self._turns: list[tuple[str, str]] = []
        self._last_object = ""

    # ---- questions ----

    def ask(self, question: str) -> AgentAnswer:
        """Answer a question with the LLM if possible, otherwise with rules."""
        resolved = self._resolve_follow_up(question)
        answer = self._ask_llm(question) or self._ask_rules(resolved)
        self._turns.append((question, answer.text))
        return answer

    def _resolve_follow_up(self, question: str) -> str:
        """Replace 'it' or 'they' with the object discussed last."""
        if resolve_objects(question):
            self._last_object = question
            return question
        if self._last_object and _PRONOUN.search(question):
            names = " and ".join(self._object_words(self._last_object))
            return _PRONOUN.sub(names, question, count=1)
        return question

    def _object_words(self, text: str) -> list[str]:
        """Name the objects mentioned in a text, e.g. 'blue truck'."""
        words = []
        for query in resolve_objects(text):
            attributes = dict(query.attributes)
            kind = next(iter(query.types)) if len(query.types) == 1 else "vehicle"
            words.append(describe(kind, attributes))
        return words

    def _ask_llm(self, question: str) -> AgentAnswer | None:
        """Let the LLM call tools until it answers. Returns None if it cannot."""
        if self._llm is None or self._llm.is_mock or not self._frames:
            return None
        messages: list[dict[str, Any]] = []
        for asked, answered in self._turns[-REMEMBERED_TURNS:]:
            messages += [{"user": asked}, {"model": answered}]
        messages.append({"user": question})
        used: list[str] = []
        seen: list[str] = []
        for _ in range(MAX_STEPS):
            step = self._llm.tool_step(messages, TOOLS, self._system_prompt())
            if step is None:
                return None
            if not step.calls:
                return self._checked_answer(step.text, used, seen) if used else None
            results = []
            for name, arguments in step.calls:
                result = self.call_tool(name, arguments)
                used.append(f"{name}({', '.join(f'{k}={v}' for k, v in arguments.items())})")
                seen += _FRAME_ID.findall(str(result))
                results.append((name, result))
            messages += [{"step": step}, {"results": results}]
        return None

    def _checked_answer(self, text: str, used: list[str], seen: list[str]) -> AgentAnswer:
        """Remove frame IDs the tools never returned, and make sure evidence is shown."""
        text = _FRAME_ID.sub(lambda m: m.group() if m.group() in seen else "unverified frame", text)
        cited = list(dict.fromkeys(_FRAME_ID.findall(text)))
        if not cited and seen:
            cited = list(dict.fromkeys(seen))[:5]
            text += f"\n\nFrames checked: {', '.join(cited)}"
        return AgentAnswer(text, cited, used, "gemini")

    def _system_prompt(self) -> str:
        """Fill in the agent's instructions."""
        frames = list(self._frames.values())
        first, last = frames[0].timestamp, frames[-1].timestamp
        return AGENT_SYSTEM.format(
            date=f"{first:%d %B %Y}",
            coverage=f"{len(frames)} frames from {clock(first)} to {clock(last)}",
            zones=", ".join(ZONES),
        )

    # ---- tools ----

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run one tool. Bad input gives an error message the LLM can react to."""
        tools: dict[str, Callable[..., dict[str, Any]]] = {
            "query_frames": self._query_frames,
            "query_events": self._query_events,
            "get_alerts": self._get_alerts,
            "entity_history": self._entity_history,
            "semantic_search": self._semantic_search,
        }
        if name not in tools:
            return {"error": f"Unknown tool {name}"}
        try:
            return tools[name](**arguments)
        except (TypeError, ValueError) as error:
            return {"error": str(error)}

    def _query_frames(self, start: str = "", end: str = "") -> dict[str, Any]:
        frames = self._index.frames_between(*self._period(start, end))
        return _limited("frames", [_frame_row(frame) for frame in frames])

    def _query_events(
        self, object_name: str = "", start: str = "", end: str = "", zone: str | None = None
    ) -> dict[str, Any]:
        period = self._period(start, end)
        if object_name:
            events = self._index.events_by_object(object_name, *period, zone or None)
        else:
            events = [e for e in self._index.events_between(*period) if not zone or e.zone == zone]
        return {
            "objects": [_entity_row(entity) for entity in self._entities_in(events)],
            **_limited("events", [_event_row(event) for event in events]),
        }

    def _get_alerts(self, severity: str | None = None, start: str = "", end: str = "") -> dict[str, Any]:
        alerts = self._index.alerts(severity.upper() if severity else None, *self._period(start, end))
        return _limited("alerts", [_alert_row(alert) for alert in alerts])

    def _entity_history(self, entity_id: str) -> dict[str, Any]:
        found = self._index.entity_history(entity_id)
        if found is None:
            return {"error": f"No entity {entity_id}"}
        entity, events = found
        return {**_entity_row(entity), **_limited("events", [_event_row(event) for event in events])}

    def _semantic_search(self, text: str) -> dict[str, Any]:
        hits = self._index.semantic_search(text, k=10)
        return _limited("frames", [_frame_row(hit.frame) for hit in hits])

    def _period(self, start: str, end: str) -> tuple[datetime | None, datetime | None]:
        """Turn HH:MM texts into datetimes. The end minute is included in full."""
        day = next(iter(self._frames.values())).timestamp.date()

        def parse(text: str) -> datetime | None:
            return datetime.combine(day, datetime.strptime(text[:5], "%H:%M").time()) if text else None

        last = parse(end)
        return parse(start), last + timedelta(seconds=59) if last else None

    def _entities_in(self, events: list[Event]) -> list[Entity]:
        """The distinct objects behind some events."""
        wanted = {event.entity_id for event in events}
        return [entity for entity in self._index.entities() if entity.entity_id in wanted]

    # ---- rule-based answers ----

    def _ask_rules(self, question: str) -> AgentAnswer:
        """Answer without an LLM by matching the question to a query and a template."""
        if not self._frames:
            return AgentAnswer("No frames have been processed yet.")
        if _SUMMARY_WORDS.search(question):
            return AgentAnswer(self._summary_template(), tools_used=["get_alerts", "query_events"])
        if _BRIEF_WORDS.search(question):
            return self._cited(self._brief_template(), ["get_alerts", "query_events"])
        if _LIST_WORDS.search(question) and not resolve_objects(question):
            return self._list_objects()

        result = run_query(self._index, question)
        if result.kind == "events":
            return self._answer_events(result.events, bool(_COUNT_WORDS.search(question)))
        if result.kind == "alerts":
            return self._answer_alerts(result.alerts, result.explanation)
        if result.kind == "frames":
            return self._answer_period(result.frames)
        if not result.hits:
            return AgentAnswer("Nothing recorded matches that question.", tools_used=["semantic_search"])
        lines = [f"- {hit.frame.description} {cite(hit.frame)}" for hit in result.hits]
        return self._cited("These frames match best:\n" + _bullets(lines), ["semantic_search"])

    def _list_objects(self) -> AgentAnswer:
        """Name everything that was seen."""
        entities = self._index.entities()
        if not entities:
            return AgentAnswer("No people, vehicles or animals were seen.", tools_used=["query_events"])
        people_and_vehicles = [e for e in entities if e.object_type != "animal"]
        lines = [f"- {self._entity_line(entity)}" for entity in people_and_vehicles]
        animals = Counter(
            describe(e.object_type, e.attributes) for e in entities if e.object_type == "animal")
        if animals:
            names = ", ".join(f"{name.lower()} ({count})" for name, count in animals.items())
            lines.append(f"- Animals: {names}")
        return self._cited("These objects were seen:\n" + "\n".join(lines), ["query_events"])

    def _answer_events(self, events: list[Event], counting: bool) -> AgentAnswer:
        """Answer a question about particular objects."""
        if not events:
            return AgentAnswer("No matching sightings were recorded.", tools_used=["query_events"])
        entities = self._entities_in(events)
        if counting:
            visits = len({(event.entity_id, event.visit_number) for event in events})
            text = (f"{_plural(visits, 'visit')} by {_plural(len(entities), 'matching object')}:\n"
                    + _bullets([f"- {self._entity_line(entity, events)}" for entity in entities]))
        else:
            lines = [f"- {event.log_line} {cite(self._frames[event.frame_id])}" for event in events]
            text = f"Yes, {_plural(len(events), 'sighting')}:\n" + _bullets(lines)
        return self._cited(text, ["query_events"])

    def _answer_alerts(self, alerts: list[Alert], title: str) -> AgentAnswer:
        """List alerts with what to do about them."""
        if not alerts:
            return AgentAnswer("No alerts match that question.", tools_used=["get_alerts"])
        lines = [f"- **{a.severity}**: {a.message} {a.recommendation} ({', '.join(a.frame_ids)})"
                 for a in alerts]
        return self._cited(f"{title}: {len(alerts)}.\n" + _bullets(lines), ["get_alerts"])

    def _answer_period(self, frames: list[Frame]) -> AgentAnswer:
        """Say what mattered during a period, rather than listing empty frames."""
        if not frames:
            return AgentAnswer("The drone recorded no frames in that period.", tools_used=["query_frames"])
        ids = {frame.frame_id for frame in frames}
        events = [event for event in self._index.events_between() if event.frame_id in ids]
        alerts = [alert for alert in self._index.alerts() if ids & set(alert.frame_ids)]
        text = (f"{_plural(len(frames), 'frame')} from {clock(frames[0].timestamp)} to "
                f"{clock(frames[-1].timestamp)}, with {_plural(len(alerts), 'alert')}.")
        lines = [f"- **{a.severity} alert**: {a.message} ({', '.join(a.frame_ids)})" for a in alerts]
        lines += [f"- {self._entity_line(entity, events)}" for entity in self._entities_in(events)
                  if entity.object_type != "animal"]
        text += "\n" + _bullets(lines) if lines else " Nothing else of note was seen."
        return self._cited(text, ["query_frames", "query_events", "get_alerts"])

    def _entity_line(self, entity: Entity, events: list[Event] | None = None) -> str:
        """Describe one object and cite the first frame of each visit."""
        events = events if events is not None else self._index.events_between()
        arrivals: dict[int, Frame] = {}
        for event in events:
            if event.entity_id == entity.entity_id:
                arrivals.setdefault(event.visit_number, self._frames[event.frame_id])
        known = " (known vehicle)" if entity.is_known else ""
        cites = ", ".join(cite(frame) for frame in arrivals.values())
        return f"{describe(entity.object_type, entity.attributes)}{known}: {_plural(len(arrivals), 'visit')} {cites}"

    def _cited(self, text: str, tools: list[str]) -> AgentAnswer:
        """Wrap a template answer with the frames it mentions."""
        return AgentAnswer(text, list(dict.fromkeys(_FRAME_ID.findall(text))), tools)

    # ---- summary and brief ----

    def summary(self) -> AgentAnswer:
        """One sentence about the whole recording."""
        if not self._frames:
            return AgentAnswer("No frames have been processed yet.")
        answer = self._llm.generate_text(SUMMARY.format(facts=self._facts())) if self._llm else None
        if answer:
            return AgentAnswer(" ".join(answer.split()), source="gemini")
        return AgentAnswer(self._summary_template())

    def daily_brief(self) -> AgentAnswer:
        """A short end-of-day brief with recommendations."""
        if not self._frames:
            return AgentAnswer("No frames have been processed yet.")
        answer = self._llm.generate_text(DAILY_BRIEF.format(facts=self._facts())) if self._llm else None
        if answer:
            return self._checked_answer(answer.strip(), ["get_alerts", "query_events"], list(self._frames))
        return self._cited(self._brief_template(), ["get_alerts", "query_events"])

    def _facts(self) -> str:
        """Everything the LLM may use when writing a summary or brief."""
        facts = [self._summary_template()]
        facts += [f"Alert, {a.severity}, frames {', '.join(a.frame_ids)}: {a.message} "
                  f"Action: {a.recommendation}" for a in self._alerts_by_severity()]
        facts += [f"Seen: {self._entity_line(entity)}" for entity in self._index.entities()
                  if entity.object_type != "animal"]
        return "\n".join(f"- {fact}" for fact in facts)

    def _summary_template(self) -> str:
        """The one-sentence summary without an LLM."""
        frames = list(self._frames.values())
        entities = self._index.entities()
        people = sum(e.object_type == "person" for e in entities)
        vehicles = sum(e.entity_id.startswith("V") for e in entities)
        text = (f"Between {clock(frames[0].timestamp)} and {clock(frames[-1].timestamp)} the drone saw "
                f"{_plural(people, 'person', 'people')} and {_plural(vehicles, 'vehicle')} in "
                f"{_plural(len(frames), 'frame')}")
        alerts = self._alerts_by_severity()
        if not alerts:
            return f"{text}, and nothing broke a security or safety rule."
        top = alerts[0]
        return (f"{text} and raised {_plural(len(alerts), 'alert')}, the most serious being "
                f"{top.severity}: {top.message}")

    def _brief_template(self) -> str:
        """The end-of-day brief without an LLM."""
        alerts = self._alerts_by_severity()
        visitors = [e for e in self._index.entities() if e.entity_id.startswith("V") and not e.is_known]
        lines = ["**Overview**", "", self._summary_template(), "", "**What needs attention**", ""]
        lines += [f"- **{a.severity}**: {a.message} ({', '.join(a.frame_ids)})" for a in alerts]
        lines += [] if alerts else ["- No alerts."]
        repeat = [e for e in visitors if e.visit_count > 1]
        lines += [f"- {describe(e.object_type, e.attributes)} is not on the known list and made "
                  f"its {ordinal(e.visit_count)} visit." for e in repeat]
        lines += ["", "**Recommended actions**", ""]
        actions = list(dict.fromkeys(alert.recommendation for alert in alerts))
        lines += [f"{number}. {action}" for number, action in enumerate(actions, start=1)]
        lines += [] if actions else ["No action needed."]
        return "\n".join(lines)

    def _alerts_by_severity(self) -> list[Alert]:
        """Alerts with the most severe first."""
        return sorted(self._index.alerts(), key=lambda a: (SEVERITY_ORDER.index(a.severity), a.timestamp))


def clock(moment: datetime) -> str:
    """Show HH:MM, adding seconds when they matter (real video)."""
    return f"{moment:%H:%M:%S}" if moment.second else f"{moment:%H:%M}"


def cite(frame: Frame) -> str:
    """Cite a frame, e.g. '(F0084, 08:15)'."""
    return f"({frame.frame_id}, {clock(frame.timestamp)})"


def _plural(count: int, one: str, many: str = "") -> str:
    """'1 alert' or '2 alerts'."""
    return f"{count} {one if count == 1 else many or one + 's'}"


def _bullets(lines: list[str]) -> str:
    """Join bullet lines, shortening long lists."""
    extra = len(lines) - MAX_BULLETS
    return "\n".join(lines[:MAX_BULLETS] + ([f"- and {extra} more"] if extra > 0 else []))


def _limited(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the first rows and the true total."""
    return {"total": len(rows), name: rows[:MAX_ROWS]}


def _frame_row(frame: Frame) -> dict[str, Any]:
    return {"frame_id": frame.frame_id, "time": clock(frame.timestamp), "zone": frame.zone,
            "description": frame.description}


def _event_row(event: Event) -> dict[str, Any]:
    return {"frame_id": event.frame_id, "time": clock(event.timestamp), "entity_id": event.entity_id,
            "action": event.action, "visit_number": event.visit_number, "log": event.log_line}


def _entity_row(entity: Entity) -> dict[str, Any]:
    return {"entity_id": entity.entity_id, "name": describe(entity.object_type, entity.attributes),
            "type": entity.object_type, "visits": entity.visit_count,
            "first_seen": clock(entity.first_seen), "last_seen": clock(entity.last_seen),
            "known_vehicle": entity.is_known}


def _alert_row(alert: Alert) -> dict[str, Any]:
    return {"time": clock(alert.timestamp), "severity": alert.severity, "message": alert.message,
            "recommendation": alert.recommendation, "frame_ids": alert.frame_ids,
            "entity_id": alert.entity_id}
