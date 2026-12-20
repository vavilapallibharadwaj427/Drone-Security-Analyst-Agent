"""End-to-end checks of what the assignment asks for. All run without an API key."""

import random
from datetime import datetime, timedelta

import pytest

from src.ingest import Scenario, parse_scenario
from src.models import ZONES, Frame, Telemetry
from src.pipeline import run
from src.simulator import at, generate_scenario


@pytest.fixture(scope="module")
def day():
    return run(parse_scenario(generate_scenario(42)))


def make(*steps) -> Scenario:
    """Build a scenario from (HH:MM, zone, description) steps."""
    frames = [Frame(f"F{n:04d}", at(clock), text, zone) for n, (clock, zone, text) in enumerate(steps, 1)]
    return Scenario(frames, [])


def alerts_for(result, rule_id):
    return [alert for alert in result.alerts if alert.rule_id == rule_id]


def test_truck_logged_correctly(day):
    lines = [event.log_line for event in day.events]
    assert "Blue Ford F150 spotted at driveway, 08:15." in lines
    assert "Blue Ford F150 spotted at driveway, 17:40. (2nd visit today)" in lines


def test_repeat_vehicle_alert(day):
    repeat = alerts_for(day, "R3")
    assert [alert.timestamp for alert in repeat] == [at("17:40")]


def test_midnight_loitering_alert(day):
    alert, = alerts_for(day, "R1")
    assert alert.severity == "HIGH"
    assert alert.message == "Person loitering at main gate, 00:01."
    assert at("00:01") <= alert.timestamp <= at("00:04")


def test_no_alert_for_daytime_delivery(day):
    van = next(entity for entity in day.entities if entity.object_type == "van")
    driver = next(entity for entity in day.entities if entity.attributes.get("role") == "driver")
    assert any(event.entity_id == van.entity_id for event in day.events)
    assert not {van.entity_id, driver.entity_id} & {alert.entity_id for alert in day.alerts}


def test_perimeter_intrusion_critical(day):
    alert, = alerts_for(day, "R2")
    assert (alert.severity, alert.timestamp) == ("CRITICAL", at("02:30"))


def test_low_battery_safety_alert(day):
    alert, = alerts_for(day, "R5")
    assert (alert.severity, alert.timestamp) == ("HIGH", at("21:00"))
    assert "Return drone to dock" in alert.recommendation


def test_alert_dedup():
    person = "Person in dark hoodie standing at main gate."
    result = run(make(*[(f"00:0{minute}", "main_gate", person) for minute in range(1, 7)]))
    assert len(result.events) == 6
    assert len(result.alerts) == 1


def test_query_by_time(day):
    frames = day.index.frames_between(at("02:30"), at("02:31"))
    assert [frame.timestamp for frame in frames] == [at("02:30"), at("02:31")]


def test_query_by_object(day):
    events = day.index.events_by_object("truck")
    assert len(events) == 6
    assert {event.object_type for event in events} == {"truck"}


def test_semantic_search_returns_gate_events(day):
    hits = day.index.semantic_search("anything suspicious near the gate")
    assert hits and hits[0].frame.zone == "main_gate"
    assert "Person" in hits[0].frame.description


def random_scenario(seed: int) -> Scenario:
    """Random objects, places, times and readings, including odd text and missing telemetry."""
    rng = random.Random(seed)
    things = ["Person", "Two people", "Red truck", "White sedan", "Vehicle", "Dog", "Blue Ford F150",
              "Person in red jacket with bag", "Something strange", "", "???", "No people", "人 near gate"]
    actions = ["parked", "walking", "entering", "standing", "and a black van leaving", ""]
    moment, frames, telemetry = datetime(2026, 12, 14), [], []
    for number in range(1, 151):
        moment += timedelta(minutes=rng.randint(1, 20))
        zone = rng.choice(ZONES)
        frames.append(Frame(f"F{number:04d}", moment, f"{rng.choice(things)} {rng.choice(actions)}".strip(), zone))
        if rng.random() < 0.8:
            telemetry.append(Telemetry(
                moment + timedelta(seconds=rng.randint(0, 50)), "DRONE-01", 0.0, 0.0,
                rng.uniform(0, 80), rng.uniform(0, 100), zone, rng.uniform(0, 25)))
    return Scenario(frames, telemetry)


@pytest.mark.parametrize("seed", range(10))
def test_random_input_never_crashes_and_alerts_cite_real_frames(seed):
    scenario = random_scenario(seed)
    result = run(scenario)
    real = {frame.frame_id for frame in scenario.frames}
    assert result.frames_processed == 150
    assert result.alerts
    for alert in result.alerts:
        assert alert.frame_ids and set(alert.frame_ids) <= real
        assert alert.message and alert.recommendation


def test_two_simultaneous_critical_events_are_both_raised():
    result = run(make(("02:30", "backyard",
                       "Person in red jacket climbing over wall, person in dark hoodie running.")))
    assert [alert.severity for alert in result.alerts] == ["CRITICAL", "CRITICAL"]
    assert len({alert.entity_id for alert in result.alerts}) == 2


def test_security_and_safety_emergencies_at_the_same_time():
    scenario = make(("02:30", "perimeter_fence", "Person climbing fence."))
    scenario.telemetry = [Telemetry(at("02:30"), "DRONE-01", 0.0, 0.0, 30.0, 9.0, "perimeter_fence", 3.0)]
    assert {alert.rule_id for alert in run(scenario).alerts} == {"R2", "R5"}
