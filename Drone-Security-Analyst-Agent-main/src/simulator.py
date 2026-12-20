"""Generate a deterministic 24-hour patrol scenario for one property.

The drone flies about one patrol an hour and recharges in its dock in between.
Planted incidents sit at exact times; ordinary frames fill the rest of each patrol.

Usage: python -m src.simulator --seed 42 --out data/scenario_day1.json
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from src.models import ZONES, Frame, Telemetry, to_dict

DEFAULT_SEED = 42
DEFAULT_OUT = Path("data/scenario_day1.json")
SCENARIO_DATE = datetime(2026, 12, 14)
DRONE_ID = "DRONE-01"

BATTERY_DRAIN_PER_MIN = 1.41  # about 57 minutes from full charge to 20%
CRUISE_ALTITUDE_M = 30.0

# Fictional property: centre point of each zone.
ZONE_COORDS: dict[str, tuple[float, float]] = {
    "main_gate": (18.56200, 73.77600),
    "driveway": (18.56235, 73.77605),
    "parking": (18.56250, 73.77650),
    "garage": (18.56270, 73.77610),
    "backyard": (18.56310, 73.77600),
    "perimeter_fence": (18.56330, 73.77550),
}

KNOWN_VEHICLES: list[dict[str, str]] = [
    {"color": "silver", "make": "toyota", "model": "camry", "owner": "Resident"},
]

# Patrol start and end. The battery is full at each start.
PATROLS: list[tuple[str, str]] = [
    ("00:00", "00:28"), ("01:10", "01:35"), ("02:10", "02:38"), ("03:15", "03:40"),
    ("04:10", "04:35"), ("05:10", "05:36"), ("06:10", "06:37"), ("07:15", "07:42"),
    ("08:05", "08:32"), ("09:10", "09:36"), ("10:00", "10:28"), ("11:05", "11:33"),
    ("12:00", "12:22"), ("12:57", "13:52"), ("14:25", "14:50"), ("15:12", "15:38"),
    ("16:10", "16:36"), ("17:20", "17:50"), ("18:15", "18:40"), ("19:05", "19:28"),
    ("20:03", "21:03"), ("22:00", "22:28"), ("23:10", "23:36"),
]

# Wind gust: minute -> (wind speed in m/s, altitude in m).
WIND_GUST: dict[str, tuple[float, float]] = {
    "15:20": (16.5, 47.0), "15:21": (17.8, 49.5), "15:22": (15.2, 44.0),
}

# The resident's car is away between these times.
RESIDENT_LEAVES, RESIDENT_RETURNS = "07:30", "18:25"


@dataclass(frozen=True)
class Incident:
    """A planted storyline: what happens, and which rule should react (if any)."""

    label: str
    frames: tuple[tuple[str, str, str], ...]  # (HH:MM, zone, description)
    expected_rule: str | None = None
    expected_severity: str | None = None


_LOITERER = "Person in dark hoodie standing at main gate, "
_SEDAN = "Unknown white sedan parked near garage, "

INCIDENTS: tuple[Incident, ...] = (
    Incident("night_loitering", (
        ("00:01", "main_gate", _LOITERER + "looking around."),
        ("00:02", "main_gate", _LOITERER + "looking toward the house."),
        ("00:03", "main_gate", _LOITERER + "checking the gate lock."),
        ("00:04", "main_gate", _LOITERER + "still not moving on."),
    ), "R1", "HIGH"),
    Incident("perimeter_intrusion", (
        ("02:30", "perimeter_fence", "Unknown person with backpack climbing perimeter fence."),
        ("02:31", "perimeter_fence", "Unknown person with backpack running along perimeter fence."),
    ), "R2", "CRITICAL"),
    Incident("resident_leaves", (
        ("07:30", "driveway", "Silver Toyota Camry leaving through driveway."),
    )),
    Incident("repeat_vehicle", (
        ("08:15", "driveway", "Blue Ford F150 entering driveway."),
        ("08:18", "garage", "Blue Ford F150 stopped near garage."),
        ("08:24", "driveway", "Blue Ford F150 leaving through driveway."),
        ("17:40", "driveway", "Blue Ford F150 entering driveway."),
        ("17:43", "garage", "Blue Ford F150 stopped near garage."),
        ("17:48", "driveway", "Blue Ford F150 leaving through driveway."),
    ), "R3", "MEDIUM"),
    Incident("delivery_van", (
        ("10:05", "main_gate", "White delivery van stopped at main gate."),
        ("10:07", "main_gate", "White delivery van at main gate, driver dropping off a parcel."),
        ("10:09", "main_gate", "White delivery van driving away from main gate."),
    )),
    Incident("daytime_person_restricted_zone", (
        ("11:20", "perimeter_fence", "Person in orange vest walking along perimeter fence."),
    ), "R7", "LOW"),
    Incident("suspicious_parked_vehicle", (
        ("13:00", "garage", _SEDAN + "engine off."),
        ("13:08", "garage", _SEDAN + "nobody getting out."),
        ("13:16", "garage", _SEDAN + "windows up."),
        ("13:25", "garage", _SEDAN + "has not moved."),
        ("13:33", "garage", _SEDAN + "has not moved."),
        ("13:42", "garage", _SEDAN + "still in the same spot."),
        ("13:50", "garage", _SEDAN + "still in the same spot."),
    ), "R4", "MEDIUM"),
    Incident("wind_altitude_anomaly", (
        ("15:20", "backyard", "Trees swaying in strong wind over backyard, image unsteady."),
    ), "R6", "MEDIUM"),
    Incident("resident_returns", (
        ("18:25", "driveway", "Silver Toyota Camry entering driveway."),
    )),
    Incident("low_battery", (
        ("21:00", "driveway", "Empty driveway, no activity."),
    ), "R5", "HIGH"),
)

_QUIET_ANY = (
    "Empty {zone}, no activity.",
    "{zone} clear, nothing unusual.",
    "Quiet {zone}, no people or vehicles visible.",
)
_QUIET_DAY = (
    "Birds on the ground at {zone}, otherwise no activity.",
    "Leaves blowing across {zone}, no activity.",
)
_QUIET_NIGHT = (
    "{zone} dark and still, no movement.",
    "Cat walking across {zone}, otherwise no activity.",
)


def at(clock: str) -> datetime:
    """Turn 'HH:MM' into a datetime on the scenario date."""
    hours, minutes = clock.split(":")
    return SCENARIO_DATE + timedelta(hours=int(hours), minutes=int(minutes))


def planted_frames() -> dict[datetime, tuple[str, str]]:
    """Map each planted time to its (zone, description)."""
    return {
        at(clock): (zone, text)
        for incident in INCIDENTS
        for clock, zone, text in incident.frames
    }


def occupied_zones(moment: datetime, patrol_start: datetime, patrol_end: datetime) -> set[str]:
    """Zones where an incident is in progress, so a quiet frame would contradict it."""
    busy: set[str] = set()
    for incident in INCIDENTS:
        times: dict[str, list[datetime]] = {}
        for clock, zone, _ in incident.frames:
            if patrol_start <= at(clock) <= patrol_end:
                times.setdefault(zone, []).append(at(clock))
        busy |= {zone for zone, seen in times.items() if min(seen) <= moment <= max(seen)}
    return busy


def quiet_description(zone: str, moment: datetime, rng: random.Random) -> str:
    """Describe an uneventful view of a zone that fits the time of day."""
    away = at(RESIDENT_LEAVES) <= moment < at(RESIDENT_RETURNS)
    if zone == "parking" and not away:
        return "Silver Toyota Camry parked in parking, no activity."
    is_day = 7 <= moment.hour < 18
    template = rng.choice(_QUIET_ANY * 2 + (_QUIET_DAY if is_day else _QUIET_NIGHT))
    text = template.format(zone=zone.replace("_", " "))
    return text[0].upper() + text[1:]


def patrol_frames(start: datetime, end: datetime, rng: random.Random) -> list[tuple[datetime, str, str]]:
    """Frames for one patrol, 1-5 minutes apart, always stopping at planted times."""
    planted = planted_frames()
    frames: list[tuple[datetime, str, str]] = []
    moment, last_zone = start, ""
    while moment <= end:
        if moment in planted:
            zone, text = planted[moment]
        else:
            blocked = occupied_zones(moment, start, end) | {last_zone}
            zone = rng.choice([z for z in ZONES if z not in blocked])
            text = quiet_description(zone, moment, rng)
        frames.append((moment, zone, text))
        last_zone = zone
        following = moment + timedelta(minutes=rng.randint(1, 5))
        moment = min([t for t in planted if moment < t < following] + [following])
    return frames


def patrol_telemetry(
    start: datetime, end: datetime, frames: list[tuple[datetime, str, str]], rng: random.Random
) -> list[Telemetry]:
    """One reading a minute, 2-8 seconds after the minute so it never lines up with frames."""
    zone_at = {moment: zone for moment, zone, _ in frames}
    readings: list[Telemetry] = []
    minute, zone = start, frames[0][1]
    while minute <= end:
        zone = zone_at.get(minute, zone)
        stamp = minute + timedelta(seconds=rng.randint(2, 8))
        flown = (stamp - start).total_seconds() / 60
        normal = (rng.uniform(2, 6), CRUISE_ALTITUDE_M + rng.uniform(-1.5, 1.5))
        wind, altitude = WIND_GUST.get(minute.strftime("%H:%M"), normal)
        lat, lon = ZONE_COORDS[zone]
        readings.append(Telemetry(
            timestamp=stamp,
            drone_id=DRONE_ID,
            lat=round(lat + rng.uniform(-5e-5, 5e-5), 6),
            lon=round(lon + rng.uniform(-5e-5, 5e-5), 6),
            altitude_m=round(altitude, 1),
            battery_pct=round(100 - flown * BATTERY_DRAIN_PER_MIN, 1),
            zone=zone,
            wind_speed_mps=round(wind, 1),
        ))
        minute += timedelta(minutes=1)
    return readings


def ground_truth(frames: list[Frame]) -> list[dict[str, Any]]:
    """Expected outcome per incident. For tests only; the pipeline must not read it."""
    id_at = {frame.timestamp: frame.frame_id for frame in frames}
    return [
        {
            "label": incident.label,
            "expected_rule": incident.expected_rule,
            "expected_severity": incident.expected_severity,
            "start": at(incident.frames[0][0]).isoformat(),
            "end": at(incident.frames[-1][0]).isoformat(),
            "frame_ids": [id_at[at(clock)] for clock, _, _ in incident.frames],
        }
        for incident in INCIDENTS
    ]


def generate_scenario(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Build the whole day. The same seed always gives the same result."""
    rng = random.Random(seed)
    raw: list[tuple[datetime, str, str]] = []
    telemetry: list[Telemetry] = []
    for start, end in PATROLS:
        patrol = patrol_frames(at(start), at(end), rng)
        raw += patrol
        telemetry += patrol_telemetry(at(start), at(end), patrol, rng)
    frames = [
        Frame(frame_id=f"F{number:04d}", timestamp=moment, description=text, zone=zone)
        for number, (moment, zone, text) in enumerate(raw, start=1)
    ]
    return {
        "scenario": "day1",
        "seed": seed,
        "property": {
            "name": "Demo Property",
            "zones": {z: {"lat": lat, "lon": lon} for z, (lat, lon) in ZONE_COORDS.items()},
            "known_vehicles": KNOWN_VEHICLES,
        },
        "telemetry": [to_dict(reading) for reading in telemetry],
        "frames": [to_dict(frame) for frame in frames],
        "ground_truth": ground_truth(frames),
    }


def save_scenario(scenario: dict[str, Any], path: Path) -> None:
    """Write the scenario as JSON, byte-identical on every platform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Generate a 24-hour drone patrol scenario.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    scenario = generate_scenario(args.seed)
    save_scenario(scenario, args.out)
    print(f"Saved {args.out}: {len(scenario['frames'])} frames, "
          f"{len(scenario['telemetry'])} telemetry readings, seed {args.seed}")
    for item in scenario["ground_truth"]:
        expected = f"{item['expected_rule']} {item['expected_severity']}" if item["expected_rule"] else "log only"
        print(f"  {item['start'][11:16]}-{item['end'][11:16]}  {item['label']:<32} {expected}")


if __name__ == "__main__":
    main()
