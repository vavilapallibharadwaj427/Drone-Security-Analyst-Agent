"""Checks that frames and telemetry are fused correctly and arrive in order."""

from datetime import timedelta

from src.ingest import parse_scenario, stream
from src.simulator import generate_scenario


def test_each_frame_gets_the_closest_telemetry():
    scenario = parse_scenario(generate_scenario(42))
    fused = list(stream(scenario))
    assert len(fused) == len(scenario.frames)
    for item in fused:
        best = min(abs(t.timestamp - item.frame.timestamp) for t in scenario.telemetry)
        assert abs(item.telemetry.timestamp - item.frame.timestamp) == best
        assert item.telemetry.zone == item.frame.zone


def test_frames_stream_in_time_order_even_if_the_file_is_shuffled():
    data = generate_scenario(42)
    data["frames"].reverse()
    data["telemetry"].reverse()
    times = [item.frame.timestamp for item in stream(parse_scenario(data))]
    assert times == sorted(times)


def test_frame_without_nearby_telemetry_gets_none():
    scenario = parse_scenario(generate_scenario(42))
    scenario.frames[0].timestamp -= timedelta(hours=1)
    assert next(stream(scenario)).telemetry is None
    scenario.telemetry = []
    assert all(item.telemetry is None for item in stream(scenario))


def test_ground_truth_never_reaches_the_pipeline():
    assert not hasattr(parse_scenario(generate_scenario(42)), "ground_truth")
