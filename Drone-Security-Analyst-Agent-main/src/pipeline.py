"""Run a scenario through the whole pipeline, then print the results or answer a question.

Usage:
    python -m src.pipeline --mock
    python -m src.pipeline --mock --query "show all truck events"
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from src.detection import detect
from src.explain import add_explanation
from src.index import FrameIndex
from src.ingest import Scenario, load_scenario, stream
from src.llm import LLMClient
from src.memory import EntityTracker, describe
from src.models import Alert, Entity, Event
from src.query import QueryResult, run_query
from src.rules import SEVERITY_ORDER, RuleEngine

DEFAULT_SCENARIO = Path("data/scenario_day1.json")
DEFAULT_DB = Path("data/security.db")


@dataclass
class RunResult:
    """What one run produced."""

    index: FrameIndex
    frames_processed: int = 0
    events: list[Event] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)

    def alerts_by_severity(self) -> dict[str, int]:
        """Number of alerts at each severity, most severe first."""
        counts = Counter(alert.severity for alert in self.alerts)
        return {severity: counts[severity] for severity in SEVERITY_ORDER}


def run(scenario: Scenario, llm: LLMClient | None = None, db_path: Path | str = ":memory:") -> RunResult:
    """Stream every frame through detection, memory, rules and the index."""
    tracker = EntityTracker(scenario.known_vehicles)
    engine = RuleEngine()
    result = RunResult(FrameIndex(db_path, llm))
    result.index.add_telemetry(scenario.telemetry)
    for fused in stream(scenario):
        detections = detect(fused.frame, llm)
        events = tracker.observe(fused.frame, detections)
        alerts = engine.check(fused, [(event, tracker.get(event.entity_id)) for event in events])
        for alert in alerts:
            entity = tracker.get(alert.entity_id) if alert.entity_id else None
            history = engine.history(alert.entity_id) if alert.entity_id else []
            add_explanation(alert, fused, entity, history, llm)
        result.index.add_frame(fused, detections, events, alerts)
        result.events += events
        result.alerts += alerts
        result.frames_processed += 1
    result.entities = tracker.entities
    result.index.finish(result.entities)
    return result


def print_alert(alert: Alert) -> None:
    """Print one alert with its action, explanation and evidence."""
    print(f"{alert.message}  [{alert.severity}, {alert.rule_id}]")
    print(f"    Action: {alert.recommendation}")
    if alert.explanation:
        print(f"    Why ({alert.explanation_source}): {alert.explanation}")
    print(f"    Frames: {', '.join(alert.frame_ids)}")


def print_result(result: RunResult) -> None:
    """Print the log, the alerts and the tracked entities."""
    print("EVENT LOG")
    for event in result.events:
        print(event.log_line)
    print("\nALERTS")
    for alert in result.alerts:
        print_alert(alert)
    print("\nENTITIES")
    for entity in result.entities:
        name = describe(entity.object_type, entity.attributes)
        print(f"{entity.entity_id}  {name:<24} {entity.first_seen:%H:%M}-{entity.last_seen:%H:%M}"
              f"  visits: {entity.visit_count}")


def print_summary(result: RunResult, mode: str) -> None:
    """Print the totals for the run."""
    severities = ", ".join(f"{n} {name}" for name, n in result.alerts_by_severity().items() if n)
    print(f"\n{result.frames_processed} frames, {len(result.events)} events, "
          f"{len(result.alerts)} alerts ({severities or 'none'}), "
          f"{len(result.entities)} entities ({mode} mode)")


def print_answer(answer: QueryResult) -> None:
    """Print the results of one question."""
    print(answer.explanation)
    for event in answer.events:
        print(f"  {event.frame_id}  {event.log_line}")
    for alert in answer.alerts:
        print_alert(alert)
    for frame in answer.frames:
        print(f"  {frame.frame_id}  {frame.timestamp:%H:%M}  {frame.description}")
    for hit in answer.hits:
        print(f"  {hit.frame.frame_id}  {hit.frame.timestamp:%H:%M}  {hit.score:.2f}  {hit.frame.description}")
    total = len(answer.events + answer.alerts + answer.frames + answer.hits)
    print(f"{total} result{'' if total == 1 else 's'}")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Run a patrol scenario through the agent.")
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="where to save the index")
    parser.add_argument("--query", help='for example "show all truck events"')
    parser.add_argument("--mock", action="store_true", help="run without Gemini")
    args = parser.parse_args()

    llm = LLMClient(mock=args.mock)
    result = run(load_scenario(args.scenario), llm, args.db)
    if args.query:
        print_answer(run_query(result.index, args.query))
    else:
        print_result(result)
        print_summary(result, "mock" if llm.is_mock else "live")


if __name__ == "__main__":
    main()
