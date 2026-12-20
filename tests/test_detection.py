"""Checks the rule parser, the LLM fallback and mock mode."""

import time
from datetime import datetime

import pytest

from src.detection import detect, parse_description
from src.llm import LLMClient, run_with_deadline
from src.models import Frame

F150 = {"color": "blue", "make": "ford", "model": "f150"}


def frame(text: str) -> Frame:
    return Frame("F1", datetime(2026, 12, 14, 12, 0), text, "driveway")


def parse(text: str):
    return [(d.object_type, d.attributes, d.action) for d in parse_description(frame(text))[0]]


class FakeLLM:
    """Stands in for Gemini and counts calls."""

    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def generate_json(self, prompt, system=None):
        self.calls += 1
        return self.answer


@pytest.mark.parametrize("text, expected", [
    ("Blue Ford F150 entering driveway.", [("truck", F150, "entering")]),
    ("Blue Ford F-150 pickup truck parked.", [("truck", F150, "parked")]),
    ("Silver Toyota Camry leaving through driveway.",
     [("sedan", {"color": "silver", "make": "toyota", "model": "camry"}, "leaving")]),
    ("Unknown white sedan parked near garage, has not moved.",
     [("sedan", {"color": "white"}, "parked")]),
    ("White delivery van at main gate, driver dropping off a parcel.",
     [("van", {"color": "white", "kind": "delivery"}, ""),
      ("person", {"role": "driver"}, "delivering")]),
    ("Person in dark hoodie standing at main gate, looking around.",
     [("person", {"clothing": "dark hoodie"}, "standing")]),
    ("Unknown person with backpack climbing perimeter fence.",
     [("person", {"carrying": "backpack"}, "climbing")]),
    ("Person in orange vest walking along perimeter fence.",
     [("person", {"clothing": "orange vest"}, "walking")]),
    ("Two people walking on driveway.", [("person", {}, "walking")] * 2),
    ("Cat walking across garage, otherwise no activity.",
     [("animal", {"species": "cat"}, "walking")]),
])
def test_parser_reads_objects(text, expected):
    assert parse(text) == expected


@pytest.mark.parametrize("text", [
    "Empty driveway, no activity.",
    "Quiet parking, no people or vehicles visible.",
    "Main gate dark and still, no movement.",
    "Leaves blowing across perimeter fence, no activity.",
])
def test_quiet_frames_detect_nothing_and_skip_the_llm(text):
    llm = FakeLLM([{"object_type": "person"}])
    assert detect(frame(text), llm) == []
    assert llm.calls == 0


def test_llm_is_asked_only_when_parser_is_unsure():
    llm = FakeLLM([{"object_type": "Person", "attributes": {"clothing": "Cloak"}, "confidence": 2}])
    detect(frame("Blue Ford F150 entering driveway."), llm)
    assert llm.calls == 0
    found = detect(frame("Shadowy figure crouching by the wall."), llm)
    assert llm.calls == 1
    assert (found[0].object_type, found[0].attributes, found[0].confidence) == (
        "person", {"clothing": "cloak"}, 1.0)


@pytest.mark.parametrize("answer", [None, {}, "text", [1, {"object_type": None}],
                                    [{"object_type": "tree"}]])
def test_bad_or_irrelevant_llm_answers_are_dropped(answer):
    assert detect(frame("Shadowy figure by the wall."), FakeLLM(answer)) == []


def test_plain_text_attributes_from_the_vision_model_are_understood():
    view = frame("A white car and a cyclist.")
    view.objects = [{"object_type": "car", "attributes": "White"},
                    {"object_type": "person", "attributes": "dark grey top"}, {"object_type": "dog"}]
    assert [(d.object_type, d.attributes) for d in detect(view)] == [
        ("car", {"color": "white"}), ("person", {"clothing": "dark gray top"})]


@pytest.mark.parametrize("key", ["", " "])
def test_mock_mode_without_key(monkeypatch, key):
    monkeypatch.setenv("GEMINI_API_KEY", key)
    llm = LLMClient()
    assert llm.is_mock
    assert llm.generate_text("hi") is None
    assert llm.generate_json("hi") is None
    assert llm.embed(["hi"]) is None
    assert detect(frame("Shadowy figure by the wall."), llm) == []


def test_failed_live_call_falls_back():
    class Broken:
        @property
        def models(self):
            raise ConnectionError("offline")

    llm = LLMClient()
    llm._client = Broken()
    assert llm.generate_text("hi") is None
    assert llm.embed(["hi"]) is None
    assert "offline" in llm.last_error


def test_slow_call_is_cut_off():
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        run_with_deadline(lambda: time.sleep(5), 0.1)
    assert time.monotonic() - started < 2


def test_live_calls_pause_after_repeated_failures():
    calls = []

    def fail(client):
        calls.append(client)
        raise ConnectionError("offline")

    llm = LLMClient()
    llm._client = object()
    for _ in range(5):
        assert llm._call(fail) is None
    assert len(calls) == 2
    llm._paused_until = 0.0
    assert llm._call(lambda client: "ok") == "ok"
    assert llm.last_error is None
