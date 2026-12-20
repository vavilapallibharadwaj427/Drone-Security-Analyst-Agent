"""Checks that the scenario is deterministic and contains every planted incident."""

from datetime import datetime, timedelta

import pytest

from src.models import Frame, Telemetry, from_dict, to_dict
from src.simulator import PATROLS, at, generate_scenario, save_scenario

SEEDS = [1, 7, 42, 99, 2024]


@pytest.fixture(params=SEEDS)
def scenario(request):
    return generate_scenario(request.param)


def frames_of(scenario) -> list[Frame]:
    return [from_dict(Frame, f) for f in scenario["frames"]]


def telemetry_of(scenario) -> list[Telemetry]:
    return [from_dict(Telemetry, t) for t in scenario["telemetry"]]


def test_same_seed_gives_identical_file(tmp_path):
    save_scenario(generate_scenario(42), tmp_path / "a.json")
    save_scenario(generate_scenario(42), tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert generate_scenario(42)["frames"] != generate_scenario(43)["frames"]


def test_models_survive_json_round_trip(scenario):
    assert [to_dict(f) for f in frames_of(scenario)] == scenario["frames"]
    assert [to_dict(t) for t in telemetry_of(scenario)] == scenario["telemetry"]


def test_frames_are_ordered_and_1_to_5_minutes_apart_in_each_patrol(scenario):
    frames = frames_of(scenario)
    assert len({f.frame_id for f in frames}) == len(frames)
    for start, end in PATROLS:
        times = [f.timestamp for f in frames if at(start) <= f.timestamp <= at(end)]
        gaps = [b - a for a, b in zip(times, times[1:])]
        assert all(timedelta(minutes=1) <= gap <= timedelta(minutes=5) for gap in gaps)


def test_loitering_frames_are_consecutive(scenario):
    frames = frames_of(scenario)
    index = next(i for i, f in enumerate(frames) if f.timestamp == at("00:01"))
    assert all("Person" in f.description and f.zone == "main_gate" for f in frames[index:index + 4])


def test_f150_enters_at_exact_times(scenario):
    entries = [f.timestamp for f in frames_of(scenario) if "F150 entering" in f.description]
    assert entries == [at("08:15"), at("17:40")]


def test_garage_is_never_reported_clear_while_sedan_is_parked(scenario):
    seen = [f for f in frames_of(scenario)
            if f.zone == "garage" and at("13:00") <= f.timestamp <= at("13:50")]
    assert all("white sedan" in f.description for f in seen)
    assert seen[-1].timestamp - seen[0].timestamp >= timedelta(minutes=45)


def test_battery_first_drops_below_20_at_21_00(scenario):
    low = [t.timestamp for t in telemetry_of(scenario) if t.battery_pct < 20]
    assert low[0].replace(second=0) == at("21:00")
    assert all(t.hour == 21 for t in low)


def test_wind_and_altitude_anomaly_only_at_15_20(scenario):
    odd = [t.timestamp.replace(second=0) for t in telemetry_of(scenario)
           if t.wind_speed_mps > 12 or t.altitude_m > 40]
    assert odd == [at("15:20"), at("15:21"), at("15:22")]


def test_ground_truth_points_to_real_frames(scenario):
    time_of = {f["frame_id"]: f["timestamp"] for f in scenario["frames"]}
    for item in scenario["ground_truth"]:
        assert time_of[item["frame_ids"][0]] == item["start"]
        assert time_of[item["frame_ids"][-1]] == item["end"]
        assert datetime.fromisoformat(item["start"]) <= datetime.fromisoformat(item["end"])
