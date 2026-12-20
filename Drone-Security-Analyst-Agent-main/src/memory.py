"""Remember objects across frames, so a second visit is recognized as one.

How re-identification works: a new detection is compared with every remembered object. It is
the same object if nothing contradicts (type, color, make, model, clothing...) and it was
seen recently. A vehicle can also be matched hours later if it shares an identifying
attribute. The candidate sharing the most attributes wins.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from src.detection import GENERIC_VEHICLES, VEHICLE_TYPES
from src.models import Detection, Entity, Event, Frame

VEHICLE_GAP = timedelta(minutes=60)  # unseen longer than this: a new visit
PERSON_GAP = timedelta(minutes=10)  # unseen longer than this: treated as a new person
DWELL_NOTE_MINUTES = 15

_VEHICLE_KEYS = ("color", "make", "model")
_OTHER_KEYS = ("clothing", "carrying", "species")
_VAGUE_GARMENTS = frozenset({"top", "clothing", "clothes"})
_STATIONARY = frozenset({"parked", "stopped"})
_DISPLAY = {"f150": "F150", "bmw": "BMW", "suv": "SUV"}


@dataclass
class _Track:
    """An entity plus the bookkeeping needed to follow it."""

    entity: Entity
    zone: str
    zone_since: datetime
    last_frame: int
    last_action: str


class EntityTracker:
    """Follows objects across the whole day."""

    def __init__(
        self,
        known_vehicles: list[dict[str, str]] | None = None,
        vehicle_gap: timedelta = VEHICLE_GAP,
        person_gap: timedelta = PERSON_GAP,
    ) -> None:
        self._known = known_vehicles or []
        self._vehicle_gap = vehicle_gap
        self._person_gap = person_gap
        self._tracks: dict[str, _Track] = {}
        self._zone_last_viewed: dict[str, datetime] = {}
        self._frame_number = 0
        self._event_number = 0

    @property
    def entities(self) -> list[Entity]:
        """Every object remembered so far, in order of first sighting."""
        return [track.entity for track in self._tracks.values()]

    def get(self, entity_id: str) -> Entity:
        """Look up one entity by ID."""
        return self._tracks[entity_id].entity

    def observe(self, frame: Frame, detections: list[Detection]) -> list[Event]:
        """Update memory with one frame and return its events.

        Call this for every frame, including empty ones: seeing an empty zone is what shows
        that a parked vehicle has gone.
        """
        self._frame_number += 1
        events: list[Event] = []
        used: set[str] = set()
        for detection in detections:
            track = self._match(detection, used)
            if track is None:
                track = self._create(detection)
            else:
                self._update(track, detection)
            used.add(track.entity.entity_id)
            events.append(self._event(track.entity, detection))
        self._zone_last_viewed[frame.zone] = frame.timestamp
        return events

    def _match(self, detection: Detection, used: set[str]) -> _Track | None:
        """Find the remembered object that best fits, skipping ones already in this frame."""
        is_vehicle = detection.object_type in VEHICLE_TYPES
        gap = self._gap(detection)
        candidates = []
        for entity_id, track in self._tracks.items():
            shared = shared_attributes(track.entity, detection)
            if entity_id in used or shared is None:
                continue
            recent = detection.timestamp - track.entity.last_seen <= gap
            if recent or (is_vehicle and shared > 0):
                candidates.append((shared, track.entity.last_seen, entity_id))
        return self._tracks[max(candidates)[2]] if candidates else None

    def _create(self, detection: Detection) -> _Track:
        """Start remembering a new object."""
        kind = detection.object_type
        prefix = "V" if kind in VEHICLE_TYPES else "P" if kind == "person" else "X"
        entity = Entity(
            entity_id=f"{prefix}{len(self._tracks) + 1:03d}",
            object_type=kind,
            attributes=dict(detection.attributes),
            first_seen=detection.timestamp,
            last_seen=detection.timestamp,
            zones_visited=[detection.zone],
        )
        entity.is_known = self._is_known(entity)
        track = _Track(
            entity, detection.zone, detection.timestamp, self._frame_number, detection.action
        )
        self._tracks[entity.entity_id] = track
        return track

    def _update(self, track: _Track, detection: Detection) -> None:
        """Record another sighting of a remembered object."""
        entity = track.entity
        new_visit = self._is_new_visit(track, detection)
        if new_visit:
            entity.visit_count += 1
        viewed = self._zone_last_viewed.get(detection.zone)
        was_away = viewed is not None and viewed > entity.last_seen
        if new_visit or was_away or detection.zone != track.zone:
            track.zone, track.zone_since = detection.zone, detection.timestamp
        if detection.zone not in entity.zones_visited:
            entity.zones_visited.append(detection.zone)
        in_a_row = track.last_frame == self._frame_number - 1
        entity.consecutive_frames = entity.consecutive_frames + 1 if in_a_row else 1
        entity.dwell_minutes = (detection.timestamp - track.zone_since).total_seconds() / 60
        entity.last_seen = detection.timestamp
        entity.attributes = {**detection.attributes, **entity.attributes}
        if entity.object_type in GENERIC_VEHICLES and detection.object_type in VEHICLE_TYPES:
            entity.object_type = detection.object_type
        entity.is_known = self._is_known(entity)
        track.last_frame, track.last_action = self._frame_number, detection.action

    def _is_new_visit(self, track: _Track, detection: Detection) -> bool:
        """Decide whether the object went away and came back.

        A parked vehicle is assumed to still be there until its zone is viewed without it.
        Otherwise a car parked all night would gain a visit whenever the drone looked elsewhere.
        """
        if detection.timestamp - track.entity.last_seen <= self._gap(detection):
            return False
        viewed = self._zone_last_viewed.get(track.zone)
        seen_gone = viewed is not None and viewed > track.entity.last_seen
        return seen_gone or track.last_action not in _STATIONARY

    def _gap(self, detection: Detection) -> timedelta:
        """How long this kind of object may go unseen."""
        return self._vehicle_gap if detection.object_type in VEHICLE_TYPES else self._person_gap

    def _is_known(self, entity: Entity) -> bool:
        """True if color, make and model all match a registered vehicle."""
        return entity.object_type in VEHICLE_TYPES and any(
            all(entity.attributes.get(key) == known.get(key) for key in _VEHICLE_KEYS)
            for known in self._known
        )

    def _event(self, entity: Entity, detection: Detection) -> Event:
        """Build the log entry for one sighting."""
        self._event_number += 1
        return Event(
            event_id=f"E{self._event_number:04d}",
            timestamp=detection.timestamp,
            frame_id=detection.frame_id,
            zone=detection.zone,
            object_type=entity.object_type,
            entity_id=entity.entity_id,
            log_line=log_line(entity, detection),
            action=detection.action,
            visit_number=entity.visit_count,
        )


def shared_attributes(entity: Entity, detection: Detection) -> int | None:
    """Count matching attributes, or return None if the two cannot be the same object."""
    types = {entity.object_type, detection.object_type}
    both_vehicles = types <= VEHICLE_TYPES
    if len(types) > 1 and not (both_vehicles and types & GENERIC_VEHICLES):
        return None
    shared = 0
    for key in _VEHICLE_KEYS if both_vehicles else _OTHER_KEYS:
        ours, theirs = entity.attributes.get(key), detection.attributes.get(key)
        if ours and theirs and not _compatible(key, ours, theirs):
            return None
        shared += bool(ours and theirs)
    return shared


def _compatible(key: str, first: str, second: str) -> bool:
    """True if two descriptions could mean the same thing.

    Vision models word the same view differently, so 'light blue' fits 'blue' and 'dark top'
    fits 'dark jacket'. 'Red jacket' and 'dark jacket' do not fit.
    """
    if first == second:
        return True
    if key == "color":
        return _base_color(first.split()) == _base_color(second.split())
    if key == "clothing":
        *first_color, first_garment = first.split()
        *second_color, second_garment = second.split()
        same_garment = first_garment == second_garment or bool(
            {first_garment, second_garment} & _VAGUE_GARMENTS)
        return same_garment and _base_color(first_color) == _base_color(second_color)
    return False


def _base_color(words: list[str]) -> str:
    """Drop 'light' or 'dark' when a real color follows, and treat black as dark."""
    color = words[-1] if words else ""
    return "dark" if color == "black" else color


def describe(object_type: str, attributes: dict[str, str]) -> str:
    """Name an object for people, e.g. 'Blue Ford F150' or 'Person in dark hoodie'."""
    if object_type == "person":
        text = attributes.get("role", "person")
        if "clothing" in attributes:
            text += f" in {attributes['clothing']}"
        if "carrying" in attributes:
            text += f" with {attributes['carrying']}"
    elif object_type in VEHICLE_TYPES:
        words = [attributes.get("color", "")]
        words += [_proper(attributes[key]) for key in ("make", "model") if key in attributes]
        if "model" not in attributes:
            words += [attributes.get("kind", ""), _DISPLAY.get(object_type, object_type)]
        text = " ".join(word for word in words if word)
    else:
        text = attributes.get("species", object_type)
    return text[:1].upper() + text[1:]


def log_line(entity: Entity, detection: Detection) -> str:
    """Write the log line, adding what memory knows in brackets."""
    name = describe(entity.object_type, entity.attributes)
    place = detection.zone.replace("_", " ")
    line = f"{name} spotted at {place}, {detection.timestamp:%H:%M}."
    notes = []
    if entity.is_known:
        notes.append("known vehicle")
    if entity.visit_count > 1:
        notes.append(f"{ordinal(entity.visit_count)} visit today")
    if entity.dwell_minutes >= DWELL_NOTE_MINUTES and not entity.is_known:
        notes.append(f"here for {entity.dwell_minutes:.0f} min")
    return f"{line} ({', '.join(notes)})" if notes else line


def ordinal(number: int) -> str:
    """Turn 2 into '2nd'."""
    if 10 <= number % 100 <= 20:
        return f"{number}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def _proper(word: str) -> str:
    """Capitalise a make or model the way people write it."""
    return _DISPLAY.get(word, word.title())
