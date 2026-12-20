"""Data models shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from typing import Any, Literal, TypeVar

Severity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
FrameSource = Literal["simulated", "video"]

ZONES: tuple[str, ...] = (
    "main_gate",
    "garage",
    "driveway",
    "backyard",
    "perimeter_fence",
    "parking",
)

T = TypeVar("T")
_DATETIME_FIELDS = {"timestamp", "first_seen", "last_seen"}


@dataclass
class Telemetry:
    """One reading from the drone. Timestamps are property-local time."""

    timestamp: datetime
    drone_id: str
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float
    zone: str
    wind_speed_mps: float = 0.0


@dataclass
class Frame:
    """One video frame, represented by a text description of what is visible.

    Frames from a real video also carry a thumbnail path, the objects the vision model saw
    and its hint about what to check. `objects` is None when only text is available.
    """

    frame_id: str
    timestamp: datetime
    description: str
    zone: str
    source: FrameSource = "simulated"
    thumbnail: str = ""
    objects: list[dict[str, Any]] | None = None
    risk_hint: str = ""


@dataclass
class Detection:
    """One object recognized in one frame."""

    frame_id: str
    timestamp: datetime
    zone: str
    object_type: str
    attributes: dict[str, str] = field(default_factory=dict)
    action: str = ""
    confidence: float = 1.0


@dataclass
class Event:
    """A logged detection, linked to the entity it belongs to."""

    event_id: str
    timestamp: datetime
    frame_id: str
    zone: str
    object_type: str
    entity_id: str
    log_line: str
    action: str = ""
    visit_number: int = 1


@dataclass
class Alert:
    """A rule that fired, with the frames that prove it."""

    severity: Severity
    rule_id: str
    message: str
    timestamp: datetime
    frame_ids: list[str]
    recommendation: str
    entity_id: str | None = None
    explanation: str = ""
    explanation_source: str = ""  # "gemini" or "template"


@dataclass
class Entity:
    """The same real-world object followed across frames.

    `dwell_minutes` is the time spent in the current zone during the current visit.
    `consecutive_frames` counts the frames in a row that show the object, up to its last sighting.
    """

    entity_id: str
    object_type: str
    attributes: dict[str, str]
    first_seen: datetime
    last_seen: datetime
    visit_count: int = 1
    zones_visited: list[str] = field(default_factory=list)
    dwell_minutes: float = 0.0
    consecutive_frames: int = 1
    is_known: bool = False


def to_dict(obj: Any) -> dict[str, Any]:
    """Convert a model instance to a JSON-ready dict (datetimes become ISO strings)."""
    return {
        key: value.isoformat() if isinstance(value, datetime) else value
        for key, value in asdict(obj).items()
    }


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Build a model instance from a dict made by `to_dict`, ignoring unknown keys."""
    names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    return cls(
        **{
            key: datetime.fromisoformat(value) if key in _DATETIME_FIELDS else value
            for key, value in data.items()
            if key in names
        }
    )
