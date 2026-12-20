"""Answer plain-language questions by choosing the right index query. No LLM needed."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

from src.index import FrameIndex, SearchHit, resolve_objects
from src.models import Alert, Event, Frame

TimeRange = tuple[datetime | None, datetime | None]

_ZONES: tuple[tuple[str, str], ...] = (
    (r"gate", "main_gate"),
    (r"garage", "garage"),
    (r"driveway", "driveway"),
    (r"back\s?yard", "backyard"),
    (r"perimeter|fence", "perimeter_fence"),
    (r"parking", "parking"),
)
# Named parts of the day. Night is split because it crosses midnight.
_DAY_PARTS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (r"after midnight|early morning", (("00:00", "05:00"),)),
    (r"(?:at|over|last|during the) ?night|overnight|tonight", (("00:00", "05:00"), ("22:00", "23:59"))),
    (r"morning", (("05:00", "12:00"),)),
    (r"afternoon", (("12:00", "17:00"),)),
    (r"evening", (("17:00", "22:00"),)),
)
_CLOCK = r"(\d{1,2}(?::\d{2})?\s*(?:am|pm)?|noon|midnight)"
_ALERT_WORDS = re.compile(r"\balerts?\b|\bwarnings?\b|\balarms?\b", re.IGNORECASE)
_SEVERITY = re.compile(r"\b(critical|high|medium|low)\b", re.IGNORECASE)
_VAGUE_WORDS = re.compile(r"\b(?:suspicious|unusual|strange|odd|wrong|danger\w*)\b", re.IGNORECASE)
# If only these words remain after removing the time, the question is just about a period.
_FILLER = re.compile(
    r"\b(?:what|happened|happen|show|list|me|all|the|any|every|frames?|events?|activity|"
    r"everything|anything|was|were|did|is|there|from|at|in|on|today|day|give|please)\b",
    re.IGNORECASE,
)


@dataclass
class QueryResult:
    """The answer to one question. Only the list that matches `kind` is filled."""

    kind: str  # "events", "alerts", "frames" or "search"
    explanation: str
    events: list[Event] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    frames: list[Frame] = field(default_factory=list)
    hits: list[SearchHit] = field(default_factory=list)


def run_query(index: FrameIndex, text: str, k: int = 10) -> QueryResult:
    """Pick a query: alerts, then objects, then a time range, then free-text search."""
    ranges, rest = find_time_ranges(text, _first_day(index))
    when = _describe_ranges(ranges)
    zone = find_zone(rest)
    where = f" at {zone.replace('_', ' ')}" if zone else ""

    if _ALERT_WORDS.search(rest):
        match = _SEVERITY.search(rest)
        severity = match.group(1).upper() if match else None
        alerts = [a for start, end in ranges for a in index.alerts(severity, start, end, zone)]
        return QueryResult("alerts", f"{severity or 'All'} alerts{where}{when}", alerts=alerts)

    vague = _VAGUE_WORDS.search(rest)
    if not vague and resolve_objects(rest):
        events = [e for start, end in ranges for e in index.events_by_object(rest, start, end, zone)]
        return QueryResult("events", f"Matching object events{where}{when}", events=events)

    if when and not re.sub(r"[\W_]+", "", _FILLER.sub("", rest)):
        frames = [f for start, end in ranges for f in index.frames_between(start, end)]
        return QueryResult("frames", f"Frames{when}", frames=frames)

    hits = [h for start, end in ranges for h in index.semantic_search(text, k, start, end)]
    hits.sort(key=lambda hit: -hit.score)
    return QueryResult("search", f"Best matches{when}, using {index.search_mode}", hits=hits[:k])


def find_zone(text: str) -> str | None:
    """The first zone mentioned in the text."""
    return next((zone for pattern, zone in _ZONES if re.search(rf"\b(?:{pattern})\b", text, re.I)), None)


def find_time_ranges(text: str, day: datetime) -> tuple[list[TimeRange], str]:
    """Read the period a question asks about. Returns it and the text without it."""
    for pattern, parts in _DAY_PARTS:
        if match := re.search(rf"\b(?:{pattern})\b", text, re.IGNORECASE):
            ranges: list[TimeRange] = [(_on(day, start), _on(day, end)) for start, end in parts]
            return ranges, _without(text, match)

    two_times = rf"\b(?:between|from)\s+{_CLOCK}\s+(?:and|to|until)\s+{_CLOCK}\b"
    if match := re.search(two_times, text, re.IGNORECASE):
        start, end = _clock(match.group(1)), _clock(match.group(2))
        if start and end:
            return _ordered_ranges(day, start, end), _without(text, match)

    if match := re.search(rf"\b(after|since|before|until|at|around)\s+{_CLOCK}\b", text, re.IGNORECASE):
        moment = _clock(match.group(2))
        if moment:
            point = datetime.combine(day.date(), moment)
            word = match.group(1).lower()
            if word in ("after", "since"):
                return [(point, None)], _without(text, match)
            if word in ("before", "until"):
                return [(None, point)], _without(text, match)
            margin = timedelta(minutes=5)
            return [(point - margin, point + margin)], _without(text, match)
    return [(None, None)], text


def _ordered_ranges(day: datetime, start: time, end: time) -> list[TimeRange]:
    """One range, or two if the period crosses midnight."""
    first, last = datetime.combine(day.date(), start), datetime.combine(day.date(), end)
    return [(first, last)] if first <= last else [(None, last), (first, None)]


def _clock(text: str) -> time | None:
    """Read '8', '08:15', '5pm', 'noon' or 'midnight'. Returns None if it is not a time."""
    text = text.lower().replace(" ", "")
    if text in ("noon", "midnight"):
        return time(12 if text == "noon" else 0)
    match = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(am|pm)?", text)
    if not match:
        return None
    hour, minute = int(match[1]), int(match[2] or 0)
    if match[3]:
        hour = hour % 12 + (12 if match[3] == "pm" else 0)
    return time(hour, minute) if hour < 24 and minute < 60 else None


def _on(day: datetime, clock: str) -> datetime:
    """Combine a date with 'HH:MM'."""
    return datetime.combine(day.date(), time.fromisoformat(clock))


def _without(text: str, match: re.Match[str]) -> str:
    """Remove the matched part of the text."""
    return f"{text[:match.start()]} {text[match.end():]}"


def _first_day(index: FrameIndex) -> datetime:
    """The date of the first frame, used for times without a date."""
    frames = index.frames_between()
    return frames[0].timestamp if frames else datetime.min


def _describe_ranges(ranges: list[TimeRange]) -> str:
    """Say which period was searched, or nothing for the whole day."""
    parts = []
    for start, end in ranges:
        if start and end:
            parts.append(f"{start:%H:%M} to {end:%H:%M}")
        elif start or end:
            parts.append(f"after {start:%H:%M}" if start else f"before {end:%H:%M}")
    return f" ({' and '.join(parts)})" if parts else ""
