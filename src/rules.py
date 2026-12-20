"""Decide when to alert, using the rules in rules.yaml.

Rules are deterministic: the same input always gives the same alerts. The LLM never decides
whether to alert; it only explains alerts afterwards (see explain.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Literal

import yaml

from src.detection import VEHICLE_TYPES
from src.ingest import FusedFrame
from src.memory import describe, ordinal
from src.models import Alert, Entity, Event, Severity, Telemetry

RULES_PATH = Path(__file__).with_name("rules.yaml")
SEVERITY_ORDER: tuple[Severity, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW")


@dataclass
class Rule:
    """One alert rule. Conditions left at their default are not checked."""

    id: str
    description: str
    category: Literal["security", "safety"]
    severity: Severity
    subject: Literal["person", "vehicle", "drone"]
    message: str
    recommendation: str
    zones: list[str] = field(default_factory=list)
    time: list[str] = field(default_factory=list)
    min_consecutive_frames: int = 0
    min_dwell_minutes: float = 0
    min_visits: int = 0
    unknown_only: bool = False
    any_of: dict[str, float] = field(default_factory=dict)
    superseded_by: str = ""
    once_per_visit: bool = False


def load_rules(path: Path = RULES_PATH) -> tuple[list[Rule], timedelta]:
    """Read the rules, most severe first, and the alert cooldown.

    A misspelled field raises an error instead of being silently ignored.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    rules = [Rule(**item) for item in data["rules"]]
    rules.sort(key=lambda rule: SEVERITY_ORDER.index(rule.severity))
    return rules, timedelta(minutes=data["cooldown_minutes"])


class RuleEngine:
    """Checks each frame against the rules and suppresses repeated alerts."""

    def __init__(self, rules: list[Rule] | None = None, cooldown: timedelta | None = None) -> None:
        default_rules, default_cooldown = load_rules()
        self.rules = default_rules if rules is None else rules
        self.cooldown = default_cooldown if cooldown is None else cooldown
        self._history: dict[str, list[Event]] = {}
        self._last_alert: dict[tuple[str, str], datetime] = {}
        self._alerted_visits: set[tuple[str, str, int]] = set()

    def history(self, entity_id: str) -> list[Event]:
        """Every event so far for one entity."""
        return self._history.get(entity_id, [])

    def check(self, fused: FusedFrame, sightings: list[tuple[Event, Entity]]) -> list[Alert]:
        """Return the new alerts for one frame."""
        alerts: list[Alert] = []
        for event, entity in sightings:
            self._history.setdefault(entity.entity_id, []).append(event)
            for rule in self.rules:
                if self._entity_matches(rule, event, entity) and self._allow(
                    rule, entity.entity_id, event.timestamp, entity.visit_count
                ):
                    alerts.append(self._entity_alert(rule, event, entity))
        if fused.telemetry:
            for rule in self.rules:
                if _drone_matches(rule, fused.telemetry) and self._allow(
                    rule, fused.telemetry.drone_id, fused.frame.timestamp, 0
                ):
                    alerts.append(_drone_alert(rule, fused))
        return alerts

    def _entity_matches(self, rule: Rule, event: Event, entity: Entity) -> bool:
        """Check every condition of a person or vehicle rule."""
        is_subject = (
            entity.object_type == "person" if rule.subject == "person"
            else rule.subject == "vehicle" and entity.object_type in VEHICLE_TYPES
        )
        return (
            is_subject
            and (not rule.zones or event.zone in rule.zones)
            and in_window(event.timestamp.time(), rule.time)
            and not (rule.unknown_only and entity.is_known)
            and entity.visit_count >= rule.min_visits
            and (not rule.min_dwell_minutes or entity.dwell_minutes > rule.min_dwell_minutes)
            and len(self._streak(entity)) >= rule.min_consecutive_frames
        )

    def _streak(self, entity: Entity) -> list[Event]:
        """The latest consecutive sightings of an entity that are all in one zone."""
        recent = self.history(entity.entity_id)[-entity.consecutive_frames:]
        streak: list[Event] = []
        for event in reversed(recent):
            if event.zone != recent[-1].zone:
                break
            streak.insert(0, event)
        return streak

    def _allow(self, rule: Rule, subject_id: str, now: datetime, visit: int) -> bool:
        """Apply the cooldown. Records the alert when it is allowed."""
        if rule.superseded_by and self._is_cooling((rule.superseded_by, subject_id), now):
            return False
        if rule.once_per_visit:
            if (rule.id, subject_id, visit) in self._alerted_visits:
                return False
            self._alerted_visits.add((rule.id, subject_id, visit))
        elif self._is_cooling((rule.id, subject_id), now):
            return False
        self._last_alert[(rule.id, subject_id)] = now
        return True

    def _is_cooling(self, key: tuple[str, str], now: datetime) -> bool:
        """True if this rule alerted about this subject within the cooldown."""
        last = self._last_alert.get(key)
        return last is not None and now - last < self.cooldown

    def _entity_alert(self, rule: Rule, event: Event, entity: Entity) -> Alert:
        """Fill in the templates for a person or vehicle alert."""
        values = {
            "name": describe(entity.object_type, entity.attributes),
            "zone": event.zone.replace("_", " "),
            "time": f"{event.timestamp:%H:%M}",
            "start": f"{self._streak(entity)[0].timestamp:%H:%M}",
            "visit": ordinal(entity.visit_count),
            "dwell": f"{entity.dwell_minutes:.0f}",
        }
        return Alert(
            severity=rule.severity,
            rule_id=rule.id,
            message=rule.message.format(**values),
            timestamp=event.timestamp,
            frame_ids=self._evidence(rule, event, entity),
            recommendation=rule.recommendation.format(**values),
            entity_id=entity.entity_id,
        )

    def _evidence(self, rule: Rule, event: Event, entity: Entity) -> list[str]:
        """Pick the frames that prove the rule's condition."""
        history = self.history(entity.entity_id)
        if rule.min_visits:
            first_of_visit: dict[int, str] = {}
            for past in history:
                first_of_visit.setdefault(past.visit_number, past.frame_id)
            return list(first_of_visit.values())
        if rule.min_dwell_minutes:
            since = event.timestamp - timedelta(minutes=entity.dwell_minutes)
            return [past.frame_id for past in history if past.timestamp >= since]
        if rule.min_consecutive_frames:
            return [past.frame_id for past in self._streak(entity)]
        return [event.frame_id]


def in_window(moment: time, window: list[str]) -> bool:
    """True if a time falls in [start, end), where the window may cross midnight."""
    if not window:
        return True
    start, end = (time.fromisoformat(value) for value in window)
    if start <= end:
        return start <= moment < end
    return moment >= start or moment < end


def _drone_matches(rule: Rule, reading: Telemetry) -> bool:
    """True if a drone rule has any of its limits broken."""
    if rule.subject != "drone":
        return False
    broken = {
        "battery_below": lambda limit: reading.battery_pct < limit,
        "wind_above": lambda limit: reading.wind_speed_mps > limit,
        "altitude_above": lambda limit: reading.altitude_m > limit,
    }
    return any(broken[name](limit) for name, limit in rule.any_of.items())


def _drone_alert(rule: Rule, fused: FusedFrame) -> Alert:
    """Fill in the templates for a drone safety alert."""
    reading, frame = fused.telemetry, fused.frame
    values = {
        "zone": frame.zone.replace("_", " "),
        "time": f"{frame.timestamp:%H:%M}",
        "battery": f"{reading.battery_pct:.1f}",
        "wind": f"{reading.wind_speed_mps:.1f}",
        "altitude": f"{reading.altitude_m:.0f}",
    }
    return Alert(
        severity=rule.severity,
        rule_id=rule.id,
        message=rule.message.format(**values),
        timestamp=frame.timestamp,
        frame_ids=[frame.frame_id],
        recommendation=rule.recommendation.format(**values),
    )
