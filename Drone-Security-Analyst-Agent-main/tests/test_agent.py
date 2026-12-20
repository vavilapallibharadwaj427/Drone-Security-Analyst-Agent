"""Checks the question-answering agent with and without an LLM, and the real video data."""

import json
import re
from pathlib import Path

import pytest

from src.agent import TOOLS, SecurityAgent
from src.index import FrameIndex
from src.ingest import load_scenario, parse_scenario
from src.llm import ToolStep
from src.pipeline import run
from src.simulator import generate_scenario

VIDEO = Path("data/video_captions.json")


@pytest.fixture(scope="module")
def index():
    return run(parse_scenario(generate_scenario(42))).index


@pytest.fixture(scope="module")
def video():
    return run(load_scenario(VIDEO))


@pytest.fixture
def agent(index):
    return SecurityAgent(index)


def test_counts_visits_and_cites_frames(agent):
    answer = agent.ask("How many times did the blue truck come?")
    assert answer.text.startswith("2 visits")
    assert "08:15" in answer.text and "17:40" in answer.text
    assert len(answer.frame_ids) == 2


def test_after_midnight_reports_alerts_first(agent):
    answer = agent.ask("What happened after midnight?")
    assert "Person loitering at main gate, 00:01." in answer.text
    assert "Person intruding at perimeter fence, 02:30." in answer.text
    assert "F150" not in answer.text


def test_follow_up_uses_the_previous_object(agent):
    agent.ask("Did the blue truck come today?")
    answer = agent.ask("Did it come in the evening?")
    assert "17:40" in answer.text and "08:15" not in answer.text


def test_lists_objects(agent):
    text = agent.ask("What objects were in the video?").text
    for name in ("Blue Ford F150", "White sedan", "Person in dark hoodie", "Silver Toyota Camry"):
        assert name in text


def test_summary_is_one_sentence(agent):
    text = agent.summary().text
    assert "7 alerts" in text and "CRITICAL" in text
    assert len(re.findall(r"[.!?](?:\s|$)", text)) == 1


def test_brief_orders_alerts_and_recommends(agent):
    text = agent.daily_brief().text
    assert text.index("CRITICAL") < text.index("**HIGH**") < text.index("**LOW**")
    assert "Return drone to dock" in text


@pytest.mark.parametrize("question", ["", "asdf", "did it come back?", "how many zebras?", "alerts at 99:99"])
def test_odd_questions_get_an_answer(agent, question):
    assert agent.ask(question).text


def test_empty_index():
    empty = FrameIndex()
    empty.finish([])
    agent = SecurityAgent(empty)
    assert "No frames" in agent.ask("what happened?").text
    assert "No frames" in agent.summary().text


def test_every_tool_works_and_returns_json(agent):
    inputs = {"query_frames": {"start": "00:01", "end": "00:04"}, "query_events": {"object_name": "truck"},
              "get_alerts": {"severity": "high"}, "entity_history": {"entity_id": "V001"},
              "semantic_search": {"text": "suspicious"}}
    assert set(inputs) == {tool["name"] for tool in TOOLS}
    for name, arguments in inputs.items():
        result = agent.call_tool(name, arguments)
        assert "error" not in result and json.dumps(result)
    assert agent.call_tool("query_frames", inputs["query_frames"])["total"] == 4


@pytest.mark.parametrize("name, arguments", [
    ("nope", {}), ("query_frames", {"start": "soon"}), ("query_frames", {"wrong": 1}),
    ("entity_history", {"entity_id": "V999"}),
])
def test_bad_tool_calls_return_an_error(agent, name, arguments):
    assert "error" in agent.call_tool(name, arguments)


class ScriptedLLM:
    """Plays back a fixed list of model turns."""

    is_mock = False

    def __init__(self, *steps):
        self.steps, self.messages = list(steps), []

    def tool_step(self, messages, tools, system):
        self.messages = messages
        return self.steps.pop(0) if self.steps else None


def test_llm_loop_calls_tools_and_removes_invented_frames(index):
    frame = index.events_by_object("F150")[0].frame_id
    llm = ScriptedLLM(ToolStep([("query_events", {"object_name": "truck"})]),
                      ToolStep(text=f"Twice ({frame}, 08:15) and (F9999, 09:00)."))
    answer = SecurityAgent(index, llm).ask("Trucks?")
    assert answer.source == "gemini"
    assert answer.frame_ids == [frame]
    assert "F9999" not in answer.text
    assert answer.tools_used == ["query_events(object_name=truck)"]


@pytest.mark.parametrize("steps", [
    [],  # the LLM is down
    [ToolStep(text="I already know the answer.")],  # no tool was used
    [ToolStep([("query_events", {})])] * 10,  # never stops calling tools
])
def test_rules_take_over_when_the_llm_misbehaves(index, steps):
    answer = SecurityAgent(index, ScriptedLLM(*steps)).ask("How many times did the blue truck come?")
    assert answer.source == "rules"
    assert answer.text.startswith("2 visits")


def test_real_video_runs_through_the_same_pipeline(video):
    data = json.loads(VIDEO.read_text(encoding="utf-8"))
    assert video.frames_processed == len(data["frames"]) > 20
    kinds = {entity.object_type for entity in video.entities}
    assert "person" in kinds and "bicycle" in kinds and kinds & {"car", "suv", "sedan"}
    assert all(Path(frame.thumbnail).exists() for frame in video.index.frames_between())
    assert video.alerts == []  # ordinary daytime activity


def test_video_questions(video):
    agent = SecurityAgent(video.index)
    text = agent.ask("What objects were in the video?").text
    assert "bicycle" in text.lower() and "Person" in text
    assert "nothing broke" in agent.summary().text
