"""Second opinion: explain serious alerts using what memory knows about the subject.

The explanation never changes the alert. Without an LLM, the facts themselves are used.
"""

from __future__ import annotations

from src.ingest import FusedFrame
from src.llm import LLMClient
from src.memory import describe, ordinal
from src.models import Alert, Entity, Event
from src.prompts import EXPLAIN_ALERT

EXPLAINED_SEVERITIES = frozenset({"HIGH", "CRITICAL"})


def add_explanation(
    alert: Alert,
    fused: FusedFrame,
    entity: Entity | None,
    history: list[Event],
    llm: LLMClient | None = None,
) -> None:
    """Fill in the explanation of a HIGH or CRITICAL alert, and where it came from."""
    if alert.severity not in EXPLAINED_SEVERITIES:
        return
    facts = entity_facts(entity, history) if entity else drone_facts(fused)
    answer = llm.generate_text(EXPLAIN_ALERT.format(
        message=alert.message,
        severity=alert.severity,
        facts="\n".join(f"- {fact}" for fact in facts),
    )) if llm else None
    alert.explanation = answer.strip() if answer else " ".join(facts)
    alert.explanation_source = "gemini" if answer else "template"


def entity_facts(entity: Entity, history: list[Event]) -> list[str]:
    """State what memory knows about a person or vehicle."""
    latest = history[-1]
    name = describe(entity.object_type, entity.attributes)
    place = latest.zone.replace("_", " ")
    count = len(history)
    facts = [
        f"{name} was first seen at {entity.first_seen:%H:%M} and has appeared in "
        f"{count} frame{'s' if count > 1 else ''}."
    ]
    if latest.action:
        facts.append(f"The latest frame shows them {latest.action} at {place}.")
    if entity.dwell_minutes >= 1:
        minutes = round(entity.dwell_minutes)
        facts.append(f"They have been at {place} for {minutes} minute{'s' if minutes > 1 else ''}.")
    if entity.visit_count > 1:
        facts.append(f"This is the {ordinal(entity.visit_count)} visit today.")
    elif count == 1:
        facts.append("There are no earlier sightings that match today.")
    return facts


def drone_facts(fused: FusedFrame) -> list[str]:
    """State the drone's condition when the alert fired."""
    reading = fused.telemetry
    if reading is None:
        return ["No drone readings were available."]
    return [
        f"{reading.drone_id} was over {reading.zone.replace('_', ' ')} with "
        f"{reading.battery_pct:.1f}% battery.",
        f"Altitude was {reading.altitude_m:.0f} m and wind was {reading.wind_speed_mps:.1f} m/s.",
    ]
