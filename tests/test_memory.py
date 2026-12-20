"""Checks re-identification, visit counting and log lines."""

from datetime import datetime, timedelta

import pytest

from src.detection import parse_description
from src.ingest import parse_scenario
from src.memory import EntityTracker, _compatible, ordinal
from src.models import Frame
from src.pipeline import run
from src.simulator import KNOWN_VEHICLES, generate_scenario


def play(*steps, tracker=None):
    """Feed (HH:MM, zone, description) steps to a tracker. Returns (tracker, events)."""
    tracker = tracker or EntityTracker(KNOWN_VEHICLES)
    events = []
    for number, (clock, zone, text) in enumerate(steps):
        stamp = datetime.fromisoformat(f"2026-12-14T{clock}:00")
        frame = Frame(f"F{number}", stamp, text, zone)
        events += tracker.observe(frame, parse_description(frame)[0])
    return tracker, events


@pytest.fixture(params=[1, 42, 99], scope="module")
def day(request):
    return run(parse_scenario(generate_scenario(request.param)))


def test_f150_log_lines_are_exact(day):
    lines = [e.log_line for e in day.events]
    assert "Blue Ford F150 spotted at driveway, 08:15." in lines
    assert "Blue Ford F150 spotted at driveway, 17:40. (2nd visit today)" in lines


def test_f150_is_one_entity_with_two_visits(day):
    trucks = [e for e in day.entities if e.object_type == "truck"]
    assert len(trucks) == 1
    assert trucks[0].visit_count == 2
    assert trucks[0].zones_visited == ["driveway", "garage"]


def test_each_person_in_the_day_is_a_separate_entity(day):
    # Loiterer, intruder, delivery driver, person in orange vest.
    assert len([e for e in day.entities if e.object_type == "person"]) == 4


def test_parked_sedan_is_one_visit_with_full_dwell(day):
    sedan = next(e for e in day.entities
                 if e.object_type == "sedan" and e.attributes["color"] == "white")
    assert (sedan.visit_count, sedan.dwell_minutes, sedan.is_known) == (1, 50, False)


def test_resident_car_is_known_and_overnight_parking_is_one_visit(day):
    camry = next(e for e in day.entities if e.attributes.get("model") == "camry")
    assert camry.is_known
    assert camry.visit_count == 2  # home overnight, then back at 18:25


def test_consecutive_frames_count_and_reset():
    person = "Person in dark hoodie standing at main gate."
    tracker, _ = play(("00:01", "main_gate", person), ("00:02", "main_gate", person),
                      ("00:03", "main_gate", person))
    assert tracker.entities[0].consecutive_frames == 3
    tracker, _ = play(("00:01", "main_gate", person), ("00:02", "garage", "Empty garage."),
                      ("00:03", "main_gate", person))
    assert tracker.entities[0].consecutive_frames == 1


def test_parked_car_counts_as_gone_once_its_zone_is_seen_empty():
    car = "White sedan parked near garage."
    tracker, _ = play(("09:00", "garage", car), ("11:00", "garage", car))
    assert tracker.entities[0].visit_count == 1
    tracker, _ = play(("09:00", "garage", car), ("10:00", "garage", "Empty garage."),
                      ("11:00", "garage", car))
    assert tracker.entities[0].visit_count == 2


def test_visit_gap_is_configurable():
    steps = (("09:00", "driveway", "Red car leaving."), ("09:20", "driveway", "Red car entering."))
    assert play(*steps)[0].entities[0].visit_count == 1
    short = EntityTracker(vehicle_gap=timedelta(minutes=10))
    assert play(*steps, tracker=short)[0].entities[0].visit_count == 2


def test_different_vehicles_are_not_merged():
    tracker, _ = play(("09:00", "driveway", "White sedan entering."),
                      ("09:01", "driveway", "White van entering."),
                      ("09:02", "driveway", "Black sedan entering."))
    assert len(tracker.entities) == 3


def test_two_matching_objects_in_one_frame_are_two_entities():
    tracker, _ = play(("09:00", "driveway", "White sedan parked next to white sedan."))
    assert len(tracker.entities) == 2


def test_vague_description_joins_the_detailed_one():
    tracker, events = play(("09:00", "driveway", "Blue car entering."),
                           ("09:02", "garage", "Blue Ford F150 stopped."))
    assert len(tracker.entities) == 1
    assert events[-1].log_line == "Blue Ford F150 spotted at garage, 09:02."


@pytest.mark.parametrize("key, first, second, expected", [
    ("color", "light blue", "blue", True), ("color", "blue", "white", False),
    ("clothing", "dark top", "dark jacket", True), ("clothing", "gray top", "light gray top", True),
    ("clothing", "red jacket", "dark jacket", False), ("clothing", "dark hoodie", "dark jacket", False),
    ("make", "ford", "toyota", False),
])
def test_different_wording_of_the_same_thing_is_compatible(key, first, second, expected):
    assert _compatible(key, first, second) is expected


def test_ordinals():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 21, 22)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "21st", "22nd"]
