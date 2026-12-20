"""Load a scenario and fuse each frame with the telemetry closest to it in time."""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from src.models import Frame, Telemetry, from_dict

MAX_TELEMETRY_GAP = timedelta(minutes=2)


@dataclass
class Scenario:
    """Everything the pipeline is allowed to see. Ground truth is left out on purpose."""

    frames: list[Frame]
    telemetry: list[Telemetry]
    known_vehicles: list[dict[str, str]] = field(default_factory=list)


@dataclass
class FusedFrame:
    """A frame together with the drone's state when it was taken."""

    frame: Frame
    telemetry: Telemetry | None


def parse_scenario(data: dict) -> Scenario:
    """Build a Scenario from its JSON form, sorted by time."""
    return Scenario(
        frames=sorted((from_dict(Frame, f) for f in data["frames"]), key=lambda f: f.timestamp),
        telemetry=sorted(
            (from_dict(Telemetry, t) for t in data.get("telemetry", [])), key=lambda t: t.timestamp
        ),
        known_vehicles=data.get("property", {}).get("known_vehicles", []),
    )


def load_scenario(path: Path) -> Scenario:
    """Read a scenario file."""
    return parse_scenario(json.loads(Path(path).read_text(encoding="utf-8")))


def stream(scenario: Scenario) -> Iterator[FusedFrame]:
    """Yield frames one at a time, in order, as if they were arriving live.

    A frame with no reading within MAX_TELEMETRY_GAP gets no telemetry rather than a
    misleading old one.
    """
    times = [reading.timestamp for reading in scenario.telemetry]
    for frame in scenario.frames:
        position = bisect_left(times, frame.timestamp)
        nearby = scenario.telemetry[max(position - 1, 0):position + 1]
        closest = min(nearby, key=lambda t: abs(t.timestamp - frame.timestamp), default=None)
        if closest and abs(closest.timestamp - frame.timestamp) > MAX_TELEMETRY_GAP:
            closest = None
        yield FusedFrame(frame, closest)
