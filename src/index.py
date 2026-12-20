"""Store every frame and make it searchable by time, object or free text.

SQLite holds the structured data. Free-text search uses Gemini embeddings, or TF-IDF word
matching when no LLM is available.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from src.detection import GENERIC_VEHICLES, VEHICLE_TYPES, parse_description
from src.ingest import FusedFrame
from src.llm import LLMClient
from src.models import Alert, Detection, Entity, Event, Frame, Telemetry, from_dict, to_dict
from src.tfidf import TfidfSearch

T = TypeVar("T")
EMBED_BATCH = 100
MIN_RELATIVE_SCORE = 0.4  # word matches much weaker than the best one are dropped

_SCHEMA = """
DROP TABLE IF EXISTS frames; DROP TABLE IF EXISTS telemetry; DROP TABLE IF EXISTS detections;
DROP TABLE IF EXISTS events; DROP TABLE IF EXISTS alerts; DROP TABLE IF EXISTS entities;
CREATE TABLE telemetry (
    telemetry_id INTEGER PRIMARY KEY, timestamp TEXT, drone_id TEXT, lat REAL, lon REAL,
    altitude_m REAL, battery_pct REAL, zone TEXT, wind_speed_mps REAL);
CREATE TABLE frames (
    frame_id TEXT PRIMARY KEY, timestamp TEXT, description TEXT, zone TEXT, source TEXT,
    thumbnail TEXT, objects TEXT, risk_hint TEXT, telemetry_id INTEGER REFERENCES telemetry);
CREATE TABLE entities (
    entity_id TEXT PRIMARY KEY, object_type TEXT, attributes TEXT, first_seen TEXT,
    last_seen TEXT, visit_count INTEGER, zones_visited TEXT, dwell_minutes REAL,
    consecutive_frames INTEGER, is_known INTEGER);
CREATE TABLE detections (
    frame_id TEXT REFERENCES frames, timestamp TEXT, zone TEXT, object_type TEXT,
    attributes TEXT, action TEXT, confidence REAL);
CREATE TABLE events (
    event_id TEXT PRIMARY KEY, timestamp TEXT, frame_id TEXT REFERENCES frames, zone TEXT,
    object_type TEXT, entity_id TEXT REFERENCES entities, log_line TEXT, action TEXT,
    visit_number INTEGER);
CREATE TABLE alerts (
    alert_id INTEGER PRIMARY KEY, severity TEXT, rule_id TEXT, message TEXT, timestamp TEXT,
    frame_ids TEXT, recommendation TEXT, entity_id TEXT, explanation TEXT,
    explanation_source TEXT);
CREATE INDEX frames_time ON frames(timestamp);
CREATE INDEX telemetry_time ON telemetry(timestamp);
CREATE INDEX detections_time ON detections(timestamp);
CREATE INDEX detections_object ON detections(object_type);
CREATE INDEX events_time ON events(timestamp);
CREATE INDEX events_object ON events(object_type);
CREATE INDEX events_entity ON events(entity_id);
CREATE INDEX alerts_time ON alerts(timestamp);
CREATE INDEX entities_object ON entities(object_type);
"""
_JSON_COLUMNS = frozenset({"attributes", "zones_visited", "frame_ids", "objects"})
_PERSON_WORDS = re.compile(r"\b(?:anyone|anybody|intruders?|visitors?)\b", re.IGNORECASE)
_ANIMAL_WORDS = re.compile(r"\b(?:animals?|pets?)\b", re.IGNORECASE)
_DRONE_RULES = frozenset({"R5", "R6"})


@dataclass(frozen=True)
class ObjectQuery:
    """What to look for: acceptable object types and attributes that must match."""

    types: frozenset[str]
    attributes: tuple[tuple[str, str], ...] = ()


@dataclass
class SearchHit:
    """One free-text search result. A higher score is a better match."""

    frame: Frame
    score: float


class FrameIndex:
    """The searchable record of one run."""

    def __init__(self, path: Path | str = ":memory:", llm: LLMClient | None = None) -> None:
        """Create an empty index, replacing any earlier run stored at this path."""
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Streamlit may use the index from another thread than the one that built it.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        self._llm = llm
        self._frames: list[Frame] = []
        self._words: TfidfSearch | None = None
        self._embeddings: np.ndarray | None = None

    @property
    def search_mode(self) -> str:
        """Which free-text search is active: 'embeddings' or 'word matching'."""
        return "embeddings" if self._embeddings is not None else "word matching"

    # ---- writing ----

    def add_telemetry(self, readings: Iterable[Telemetry]) -> None:
        """Store drone readings. Call before adding frames so they can be linked."""
        for reading in readings:
            self._insert("telemetry", to_dict(reading))

    def add_frame(
        self,
        fused: FusedFrame,
        detections: list[Detection],
        events: list[Event],
        alerts: list[Alert],
    ) -> None:
        """Store one processed frame and everything it produced."""
        row = to_dict(fused.frame)
        if fused.telemetry:
            found = self._db.execute(
                "SELECT telemetry_id FROM telemetry WHERE timestamp = ? AND drone_id = ?",
                (fused.telemetry.timestamp.isoformat(), fused.telemetry.drone_id),
            ).fetchone()
            row["telemetry_id"] = found["telemetry_id"] if found else None
        self._insert("frames", row)
        for table, items in (("detections", detections), ("events", events), ("alerts", alerts)):
            for item in items:
                self._insert(table, to_dict(item))

    def finish(self, entities: list[Entity]) -> None:
        """Store the final state of every entity, then build free-text search."""
        for entity in entities:
            self._insert("entities", to_dict(entity))
        # A vague "car" may have turned out to be a truck in a later frame.
        self._db.execute(
            "UPDATE events SET object_type = (SELECT object_type FROM entities "
            "WHERE entities.entity_id = events.entity_id)"
        )
        self._db.commit()
        self._build_search()

    # ---- structured queries ----

    def frames_between(self, start: datetime | None = None, end: datetime | None = None) -> list[Frame]:
        """Frames from start to end, both included."""
        return self._select(Frame, "frames", start, end)

    def events_between(self, start: datetime | None = None, end: datetime | None = None) -> list[Event]:
        """Every event from start to end, both included."""
        return self._select(Event, "events", start, end)

    def telemetry_between(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> list[Telemetry]:
        """Drone readings from start to end, both included."""
        return self._select(Telemetry, "telemetry", start, end)

    def telemetry_for(self, frame_id: str) -> Telemetry | None:
        """The drone reading matched to a frame."""
        row = self._db.execute(
            "SELECT t.* FROM telemetry t JOIN frames f USING (telemetry_id) WHERE f.frame_id = ?",
            (frame_id,),
        ).fetchone()
        return _to_model(Telemetry, row) if row else None

    def events_by_object(
        self,
        name: str,
        start: datetime | None = None,
        end: datetime | None = None,
        zone: str | None = None,
    ) -> list[Event]:
        """Events for an object such as 'truck', 'F150', 'blue car' or 'people'."""
        queries = resolve_objects(name) or [ObjectQuery(frozenset({name.strip().lower()}))]
        attributes = {
            row["entity_id"]: json.loads(row["attributes"])
            for row in self._db.execute("SELECT entity_id, attributes FROM entities")
        }
        found: dict[str, Event] = {}
        for query in queries:
            marks = ", ".join("?" * len(query.types))
            for event in self._select(
                Event, "events", start, end, zone, f"object_type IN ({marks})", sorted(query.types)
            ):
                if set(query.attributes) <= set(attributes[event.entity_id].items()):
                    found[event.event_id] = event
        return [found[event_id] for event_id in sorted(found)]

    def alerts(
        self,
        severity: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        zone: str | None = None,
    ) -> list[Alert]:
        """Alerts, optionally of one severity, time range or zone."""
        where = "severity = ?" if severity else ""
        found = self._select(Alert, "alerts", start, end, None, where, [severity] if severity else [])
        if zone is None:
            return found
        zones = {row["frame_id"]: row["zone"] for row in self._db.execute("SELECT frame_id, zone FROM frames")}
        return [alert for alert in found if zone in {zones[f] for f in alert.frame_ids}]

    def entities(self) -> list[Entity]:
        """Every tracked entity, in order of first sighting."""
        rows = self._db.execute("SELECT * FROM entities ORDER BY first_seen, entity_id")
        return [_to_model(Entity, row) for row in rows]

    def entity_history(self, entity_id: str) -> tuple[Entity, list[Event]] | None:
        """One entity with all its events, or None if the ID is unknown."""
        row = self._db.execute(
            "SELECT * FROM entities WHERE entity_id = ?", (entity_id,)
        ).fetchone()
        if row is None:
            return None
        events = self._select(Event, "events", where="entity_id = ?", values=[entity_id])
        return _to_model(Entity, row), events

    # ---- free-text search ----

    def semantic_search(
        self, text: str, k: int = 10, start: datetime | None = None, end: datetime | None = None
    ) -> list[SearchHit]:
        """The k frames that best match a free-text question, best first."""
        if not self._frames:
            return []
        scores, floor = self._embedding_scores(text), None
        if scores is None:
            scores = self._words.scores(text)
            floor = MIN_RELATIVE_SCORE
        hits = [
            SearchHit(frame, float(score))
            for frame, score in zip(self._frames, scores)
            if (start is None or frame.timestamp >= start) and (end is None or frame.timestamp <= end)
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.frame.timestamp))
        if floor is not None and hits:
            limit = hits[0].score * floor
            hits = [hit for hit in hits if hit.score > 0 and hit.score >= limit]
        return hits[:k]

    def _build_search(self) -> None:
        """Prepare word matching, and embeddings if an LLM is available."""
        self._frames = self.frames_between()
        if not self._frames:
            return
        texts = self._search_texts()
        self._words = TfidfSearch(texts)
        self._embeddings = self._embed_all(texts)

    def _search_texts(self) -> list[str]:
        """The text indexed for each frame: its description plus any alert it supports."""
        notes: dict[str, list[str]] = {}
        for alert in self.alerts():
            label = "drone safety alert" if alert.rule_id in _DRONE_RULES else "suspicious, security alert"
            for frame_id in alert.frame_ids:
                notes.setdefault(frame_id, []).append(f"{label}: {alert.message}")
        return [" ".join([frame.description, *notes.get(frame.frame_id, [])]) for frame in self._frames]

    def _embed_all(self, texts: list[str]) -> np.ndarray | None:
        """Embed each distinct text once. Returns None if any batch fails."""
        if self._llm is None or self._llm.is_mock:
            return None
        unique = list(dict.fromkeys(texts))
        vectors: list[list[float]] = []
        for first in range(0, len(unique), EMBED_BATCH):
            batch = self._llm.embed(unique[first:first + EMBED_BATCH])
            if batch is None:
                return None
            vectors += batch
        position = {text: number for number, text in enumerate(unique)}
        matrix = np.array(vectors)[[position[text] for text in texts]]
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def _embedding_scores(self, text: str) -> np.ndarray | None:
        """Similarity of the question to every frame, or None to use word matching."""
        if self._embeddings is None or self._llm is None:
            return None
        answer = self._llm.embed([text])
        if answer is None:
            return None
        vector = np.array(answer[0])
        return self._embeddings @ (vector / np.linalg.norm(vector))

    # ---- helpers ----

    def _insert(self, table: str, row: dict[str, Any]) -> None:
        """Insert one row, storing lists and dicts as JSON. Table names are never user input."""
        values = [json.dumps(v) if isinstance(v, (list, dict)) else v for v in row.values()]
        marks = ", ".join("?" * len(row))
        self._db.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})", values)

    def _select(
        self,
        cls: type[T],
        table: str,
        start: datetime | None = None,
        end: datetime | None = None,
        zone: str | None = None,
        where: str = "",
        values: list[Any] | None = None,
    ) -> list[T]:
        """Read rows as models, ordered by time, with optional filters."""
        filters = [
            ("timestamp >= ?", start.isoformat() if start else None),
            ("timestamp <= ?", end.isoformat() if end else None),
            ("zone = ?", zone),
        ]
        conditions = [text for text, value in filters if value is not None]
        parameters = [value for _, value in filters if value is not None]
        if where:
            conditions.append(where)
            parameters += values or []
        clause = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        rows = self._db.execute(f"SELECT * FROM {table}{clause} ORDER BY timestamp, rowid", parameters)
        return [_to_model(cls, row) for row in rows]


def resolve_objects(text: str) -> list[ObjectQuery]:
    """Find the objects a question asks about, using the same parser as detection.

    'pickup' and 'F150' are trucks, and 'vehicle' means any vehicle.
    """
    parsed, _ = parse_description(Frame("query", datetime.min, text, ""))
    found: list[ObjectQuery] = []
    for item in parsed:
        types = {item.object_type}
        if item.object_type == "vehicle":
            types = set(VEHICLE_TYPES)
        elif item.object_type == "car":
            types = {"sedan", "suv"} | GENERIC_VEHICLES
        wanted = tuple(pair for pair in item.attributes.items() if pair != ("role", "intruder"))
        found.append(ObjectQuery(frozenset(types), wanted))
    asked = {kind for query in found for kind in query.types}
    if _PERSON_WORDS.search(text) and "person" not in asked:
        found.append(ObjectQuery(frozenset({"person"})))
    if _ANIMAL_WORDS.search(text) and "animal" not in asked:
        found.append(ObjectQuery(frozenset({"animal"})))
    return found


def _to_model(cls: type[T], row: sqlite3.Row) -> T:
    """Turn a database row back into a model."""
    data = {key: json.loads(row[key]) if key in _JSON_COLUMNS and row[key] else row[key] for key in row.keys()}
    if "is_known" in data:
        data["is_known"] = bool(data["is_known"])
    return from_dict(cls, data)
