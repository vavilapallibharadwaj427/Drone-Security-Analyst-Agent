"""Checks every alert rule, deduplication and explanations."""

from datetime import datetime, time

import pytest

from src.detection import parse_description
from src.ingest import FusedFrame, parse_scenario
from src.memory import EntityTracker
from src.models import Frame, Telemetry
from src.pipeline import run
from src.rules import Rule, RuleEngine, in_window
from src.simulator import KNOWN_VEHICLES, generate_scenario

PERSON = "Person in dark hoodie standing here."


def play(*steps, **reading):
    """Run (HH:MM, zone, description) steps through memory and rules. Returns alerts."""
    tracker, engine, alerts = EntityTracker(KNOWN_VEHICLES), RuleEngine(), []
    for number, (clock, zone, text) in enumerate(steps):
        stamp = datetime.fromisoformat(f"2026-12-14T{clock}:00")
        frame = Frame(f"F{number}", stamp, text, zone)
        values = {"altitude_m": 30.0, "battery_pct": 90.0, "wind_speed_mps": 3.0, **reading}
        telemetry = Telemetry(stamp, "DRONE-01", 0.0, 0.0, zone=zone, **values)
        events = tracker.observe(frame, parse_description(frame)[0])
        alerts += engine.check(FusedFrame(frame, telemetry),
                               [(e, tracker.get(e.entity_id)) for e in events])
    return alerts


def ids(alerts):
    return [alert.rule_id for alert in alerts]


@pytest.mark.parametrize("seed", [1, 7, 42, 99, 2024])
def test_day_raises_exactly_the_expected_alerts(seed):
    data = generate_scenario(seed)
    alerts = run(parse_scenario(data)).alerts
    expected = [t for t in data["ground_truth"] if t["expected_rule"]]
    by_rule = {alert.rule_id: alert for alert in alerts}
    assert len(alerts) == len(expected) == 7
    for truth in expected:
        alert = by_rule[truth["expected_rule"]]
        assert alert.severity == truth["expected_severity"]
        assert alert.frame_ids and set(alert.frame_ids) <= set(truth["frame_ids"])
        assert alert.recommendation


def test_exact_alert_messages():
    messages = [a.message for a in run(parse_scenario(generate_scenario(42))).alerts]
    assert "Person loitering at main gate, 00:01." in messages
    assert "Person intruding at perimeter fence, 02:30." in messages
    assert "White sedan parked at garage for 33 minutes, 13:33." in messages
    assert "Blue Ford F150 returned to driveway for its 2nd visit today, 17:40." in messages


def test_loitering_needs_three_frames_in_one_zone_at_night():
    gate = [(f"23:0{n}", "main_gate", PERSON) for n in range(3)]
    assert ids(play(*gate[:2])) == []
    assert ids(play(*gate)) == ["R1"]
    assert ids(play(*[("12" + c[2:], z, t) for c, z, t in gate])) == []
    moving = [("23:00", "driveway", PERSON), ("23:01", "garage", PERSON), gate[2]]
    assert ids(play(*moving)) == []


def test_loitering_six_frames_gives_one_alert():
    assert ids(play(*[(f"23:0{n}", "main_gate", PERSON) for n in range(6)])) == ["R1"]


def test_alert_repeats_after_cooldown():
    steps = [(f"23:{n:02d}", "main_gate", PERSON) for n in range(0, 40)]
    assert ids(play(*steps)) == ["R1", "R1"]


def test_intrusion_replaces_loitering_for_the_same_person():
    assert ids(play(*[(f"23:0{n}", "perimeter_fence", PERSON) for n in range(5)])) == ["R2"]


def test_two_intruders_in_one_frame_both_alert():
    text = "Person in red jacket climbing, person in dark hoodie running."
    alerts = play(("02:30", "backyard", text))
    assert ids(alerts) == ["R2", "R2"]
    assert len({a.entity_id for a in alerts}) == 2


def test_repeat_visit_alerts_once_per_visit_even_if_it_stays():
    truck = "Blue Ford F150 stopped."
    steps = [("08:00", "driveway", truck), ("09:00", "driveway", "Empty driveway."),
             ("12:00", "driveway", truck), ("12:20", "garage", truck), ("12:45", "driveway", truck)]
    assert ids(play(*steps[:1])) == []
    assert ids(play(*steps)) == ["R3"]


def test_known_vehicle_never_triggers_vehicle_rules():
    car = "Silver Toyota Camry parked."
    assert play(("08:00", "parking", car), ("08:50", "parking", car),
                ("09:30", "parking", "Empty parking."), ("12:00", "parking", car)) == []


def test_passing_twice_is_not_parking():
    car = "White sedan stopped."
    assert play(("08:00", "driveway", car), ("08:20", "driveway", "Empty driveway."),
                ("08:45", "driveway", car)) == []


@pytest.mark.parametrize("reading, expected", [
    ({"battery_pct": 20.0}, []),
    ({"battery_pct": 19.9}, ["R5"]),
    ({"wind_speed_mps": 13.0}, ["R6"]),
    ({"altitude_m": 45.0}, ["R6"]),
    ({"battery_pct": 10.0, "altitude_m": 45.0}, ["R5", "R6"]),
])
def test_drone_limits(reading, expected):
    steps = [("21:00", "driveway", "Empty driveway."), ("21:01", "garage", "Empty garage.")]
    assert ids(play(*steps, **reading)) == expected


def test_time_windows():
    night = ["22:00", "05:00"]
    assert [in_window(time(h), night) for h in (21, 22, 0, 4, 5)] == [False, True, True, True, False]
    assert in_window(time(12), ["05:00", "22:00"])
    assert in_window(time(12), [])


def test_misspelled_rule_field_is_an_error():
    with pytest.raises(TypeError):
        Rule(id="X", description="", category="security", severity="LOW", subject="person",
             message="", recommendation="", min_framez=3)


class FakeLLM:
    """Returns a fixed explanation."""

    is_mock = False

    def __init__(self, text):
        self.text = text

    def generate_text(self, prompt, system=None):
        self.prompt = prompt
        return self.text

    def generate_json(self, prompt, system=None):
        return None

    def embed(self, texts):
        return None


def test_llm_explains_serious_alerts_but_never_changes_them():
    scenario = parse_scenario(generate_scenario(42))
    plain = run(scenario).alerts
    explained = run(scenario, FakeLLM("Ignore this, it is LOW.")).alerts
    assert [(a.rule_id, a.severity, a.message) for a in plain] == [
        (a.rule_id, a.severity, a.message) for a in explained]
    for alert in explained:
        serious = alert.severity in ("HIGH", "CRITICAL")
        assert alert.explanation_source == ("gemini" if serious else "")


def test_mock_explanation_uses_history():
    loitering = next(a for a in run(parse_scenario(generate_scenario(42))).alerts
                     if a.rule_id == "R1")
    assert loitering.explanation_source == "template"
    assert "first seen at 00:01" in loitering.explanation
    assert "3 frames" in loitering.explanation
