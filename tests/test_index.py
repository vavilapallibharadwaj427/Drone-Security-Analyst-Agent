"""Checks the index and plain-language queries."""

import sqlite3
from datetime import datetime

import pytest

from src.index import FrameIndex
from src.ingest import parse_scenario, stream
from src.pipeline import run
from src.query import find_time_ranges, run_query
from src.simulator import at, generate_scenario


@pytest.fixture(scope="module")
def scenario():
    return parse_scenario(generate_scenario(42))


@pytest.fixture(scope="module")
def result(scenario):
    return run(scenario)


@pytest.fixture(scope="module")
def index(result):
    return result.index


def clocks(items):
    return [f"{item.timestamp:%H:%M}" for item in items]


F150_TIMES = ["08:15", "08:18", "08:24", "17:40", "17:43", "17:48"]


def test_everything_is_stored_and_read_back_unchanged(scenario, result, index):
    assert index.frames_between() == scenario.frames
    assert index.alerts() == result.alerts
    assert index.entities() == result.entities
    for fused in stream(scenario):
        assert index.telemetry_for(fused.frame.frame_id) == fused.telemetry


def test_frames_between_includes_both_ends(index):
    assert clocks(index.frames_between(at("00:01"), at("00:04"))) == ["00:01", "00:02", "00:03", "00:04"]


@pytest.mark.parametrize("name", ["truck", "trucks", "pickup", "F150", "blue truck", "Ford F-150"])
def test_truck_synonyms_find_the_f150(index, name):
    assert clocks(index.events_by_object(name)) == F150_TIMES


def test_object_groups_and_attributes(index):
    kinds = {event.object_type for event in index.events_by_object("vehicle")}
    assert kinds == {"truck", "van", "sedan"}
    assert {event.object_type for event in index.events_by_object("cars")} == {"sedan"}
    assert index.events_by_object("red truck") == []
    assert index.events_by_object("helicopter") == []
    assert len(index.events_by_object("white sedan")) == 7


def test_alert_filters(index):
    assert [a.rule_id for a in index.alerts("CRITICAL")] == ["R2"]
    assert [a.rule_id for a in index.alerts(start=at("12:00"), end=at("16:00"))] == ["R4", "R6"]
    assert [a.rule_id for a in index.alerts(zone="main_gate")] == ["R1"]


def test_entity_history(index):
    truck_id = index.events_by_object("F150")[0].entity_id
    entity, events = index.entity_history(truck_id)
    assert entity.visit_count == 2
    assert clocks(events) == F150_TIMES
    assert index.entity_history("V999") is None


def test_semantic_search_puts_loitering_first(index):
    hits = index.semantic_search("anything suspicious near the gate", k=5)
    assert sorted(clocks([hit.frame for hit in hits[:3]])) == ["00:01", "00:02", "00:03"]
    assert index.search_mode == "word matching"
    assert index.semantic_search("zebra") == []


def test_semantic_search_respects_time(index):
    hits = index.semantic_search("suspicious", start=at("12:00"))
    assert hits and all(hit.frame.timestamp >= at("12:00") for hit in hits)


@pytest.mark.parametrize("question, kind, expected", [
    ("show all truck events", "events", F150_TIMES),
    ("show truck events after 5pm", "events", F150_TIMES[3:]),
    ("was anyone at the gate at night?", "events", ["00:01", "00:02", "00:03", "00:04"]),
    ("critical alerts", "alerts", ["02:30"]),
    ("alerts between 12:00 and 16:00", "alerts", ["13:33", "15:20"]),
    ("what happened between 00:01 and 00:03?", "frames", ["00:01", "00:02", "00:03"]),
])
def test_plain_questions(index, question, kind, expected):
    answer = run_query(index, question)
    assert answer.kind == kind
    assert clocks(answer.events + answer.alerts + answer.frames) == expected


def test_vague_question_uses_free_text_search(index):
    answer = run_query(index, "anything suspicious after midnight?")
    assert answer.kind == "search"
    assert "00:01" in clocks([hit.frame for hit in answer.hits])
    assert all(hit.frame.timestamp <= at("05:00") for hit in answer.hits)


@pytest.mark.parametrize("question, expected", [
    ("after midnight", [("00:00", "05:00")]),
    ("between 10pm and 2am", [(None, "02:00"), ("22:00", None)]),
    ("before noon", [(None, "12:00")]),
    ("around 08:15", [("08:10", "08:20")]),
    ("at 99:99", [(None, None)]),
    ("trucks", [(None, None)]),
])
def test_time_phrases(question, expected):
    ranges, _ = find_time_ranges(question, datetime(2026, 12, 14))
    assert [tuple(t and f"{t:%H:%M}" for t in pair) for pair in ranges] == expected


@pytest.mark.parametrize("question", ["", "???", "'; DROP TABLE frames; --", "at", "between and"])
def test_odd_questions_never_crash(index, question):
    run_query(index, question)
    assert index.frames_between()


def test_empty_index_answers_nothing():
    index = FrameIndex()
    index.finish([])
    assert run_query(index, "show all truck events").events == []
    assert run_query(index, "anything suspicious").hits == []


def test_database_file_is_replaced_by_each_run(tmp_path, scenario):
    path = tmp_path / "sub" / "day.db"
    for _ in range(2):
        run(scenario, db_path=path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM frames").fetchone()[0] == len(scenario.frames)


class FakeEmbedder:
    """Embeds text as [mentions a sedan, anything else], and can be switched off."""

    is_mock, working, texts = False, True, 0

    def generate_json(self, prompt, system=None):
        return None

    def generate_text(self, prompt, system=None):
        return None

    def embed(self, texts):
        self.texts += len(texts)
        return [[float("sedan" in t), 1.0] for t in texts] if self.working else None


def test_embeddings_are_used_when_available_with_word_matching_as_backup(scenario):
    llm = FakeEmbedder()
    index = run(scenario, llm).index
    assert index.search_mode == "embeddings"
    assert llm.texts < len(scenario.frames)  # repeated descriptions are embedded once
    assert "sedan" in index.semantic_search("sedan", k=1)[0].frame.description
    llm.working = False
    assert "hoodie" in index.semantic_search("hoodie", k=1)[0].frame.description
