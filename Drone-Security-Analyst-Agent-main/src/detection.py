"""Turn a frame description into structured detections.

A fast rule parser handles common wording. The LLM is asked only when the parser is unsure.
"""

from __future__ import annotations

import re
from typing import Any

from src.llm import LLMClient
from src.models import ZONES, Detection, Frame
from src.prompts import EXTRACT_OBJECTS

MIN_CONFIDENCE = 0.6

COLORS = ("white|black|blue|red|silver|gray|grey|green|yellow|orange|brown|beige|gold|"
          "maroon|purple|pink|navy|dark|light")
MAKES = ("ford|toyota|honda|bmw|audi|tesla|chevrolet|chevy|nissan|hyundai|kia|mahindra|"
         "tata|maruti|suzuki|volkswagen|mercedes|jeep|volvo")
# Model pattern -> (stored name, make, vehicle type)
MODELS: dict[str, tuple[str, str, str]] = {
    r"f-?\s?150": ("f150", "ford", "truck"),
    r"camry": ("camry", "toyota", "sedan"),
    r"corolla": ("corolla", "toyota", "sedan"),
    r"civic": ("civic", "honda", "sedan"),
    r"transit": ("transit", "ford", "van"),
    r"silverado": ("silverado", "chevrolet", "truck"),
}
VEHICLE_WORDS = {
    "pickup truck": "truck", "pickup": "truck", "truck": "truck", "lorry": "truck",
    "van": "van", "sedan": "sedan", "suv": "suv", "hatchback": "car", "car": "car",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "scooter": "motorcycle",
    "bicycle": "bicycle", "bike": "bicycle", "vehicle": "vehicle",
}
VEHICLE_TYPES = frozenset(VEHICLE_WORDS.values())
GENERIC_VEHICLES = frozenset({"car", "vehicle"})
# The LLM may only report these. Without a list it logs scenery such as trees.
ALLOWED_TYPES = VEHICLE_TYPES | {
    "person", "animal", "bag", "package", "ladder", "drone", "fire", "smoke",
}

_SHADE_COLOR = rf"(?:(?:dark|light)\s+)?(?:{COLORS})"
_VEHICLE = re.compile(
    rf"\b(?:(?P<color>{_SHADE_COLOR})\s+)?"
    r"(?:(?P<kind1>delivery|cargo|parked)\s+)?"
    rf"(?:(?P<make>{MAKES})\s+)?"
    r"(?:(?P<kind2>delivery|cargo)\s+)?"
    rf"(?:(?P<model>{'|'.join(MODELS)})(?:\s+(?:{'|'.join(VEHICLE_WORDS)}))?"
    rf"|(?P<type>{'|'.join(VEHICLE_WORDS)})s?)\b",
    re.IGNORECASE,
)
_PERSON = re.compile(
    r"\b(?:(?P<role>driver|guard|worker|gardener|pedestrian|intruder|technician)|"
    r"person|people|man|men|woman|women|someone|child|children|individual)s?\b"
    rf"(?:\s+(?:in|wearing)\s+(?:an?\s+)?(?P<clothing>(?:{_SHADE_COLOR}\s+)?"
    r"(?:hoodie|jacket|vest|shirt|coat|uniform|cap|hat|mask|clothing|clothes)))?"
    r"(?:\s+(?:with|carrying|holding)\s+(?:an?\s+)?"
    r"(?P<carrying>backpack|bag|box|parcel|package|ladder|tool|crowbar|flashlight))?",
    re.IGNORECASE,
)
_ANIMAL = re.compile(r"\b(?P<species>cat|dog|bird|fox|cow|monkey|deer)s?\b", re.IGNORECASE)

# "no people or vehicles visible" must not become a sighting.
_NEGATED = re.compile(r"\b(?:no|nobody|nothing|without|zero)\b[^,.;]*", re.IGNORECASE)

_ACTIONS: tuple[tuple[str, str], ...] = (
    (r"enter(?:s|ing|ed)?|arriv(?:es|ing|ed)", "entering"),
    (r"leav(?:es|ing)|driv(?:es|ing) away|exit(?:s|ing)", "leaving"),
    (r"parked", "parked"),
    (r"stopped|waiting", "stopped"),
    (r"climb(?:s|ing)", "climbing"),
    (r"run(?:s|ning)", "running"),
    (r"walk(?:s|ing)", "walking"),
    (r"stand(?:s|ing)|loiter(?:s|ing)|lingering", "standing"),
    (r"dropping off|deliver(?:s|ing)", "delivering"),
)
# Words that describe an uneventful view. Anything else left over makes the parser unsure.
_QUIET_WORDS = frozenset(
    "empty clear quiet dark still and at on in the a an across otherwise leaves blowing "
    "day night area".split()
) | {word for zone in ZONES for word in zone.split("_")}

_ATTRIBUTE_KEYS = frozenset({"color", "make", "model", "clothing", "carrying", "species"})
_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5}


def detect(frame: Frame, llm: LLMClient | None = None) -> list[Detection]:
    """Find the objects in one frame, asking the LLM only if the parser is unsure.

    Frames captioned by a vision model already list their objects, so those are used directly.
    """
    if frame.objects is not None:
        return _clean_llm_answer(frame.objects, frame)
    found, unsure = parse_description(frame)
    if unsure and llm is not None:
        answer = llm.generate_json(EXTRACT_OBJECTS.format(
            allowed=", ".join(sorted(ALLOWED_TYPES)), description=frame.description
        ))
        if isinstance(answer, list):
            return _clean_llm_answer(answer, frame)
    return found


def parse_description(frame: Frame) -> tuple[list[Detection], bool]:
    """Parse with rules only. Returns the detections and whether the parser is unsure."""
    text = _NEGATED.sub(" ", frame.description)
    matches = sorted(
        [(m, _vehicle) for m in _VEHICLE.finditer(text)]
        + [(m, _person) for m in _PERSON.finditer(text)]
        + [(m, _animal) for m in _ANIMAL.finditer(text)],
        key=lambda pair: pair[0].start(),
    )
    found: list[Detection] = []
    for number, (match, build) in enumerate(matches):
        object_type, attributes, confidence = build(match)
        end = matches[number + 1][0].start() if number + 1 < len(matches) else len(text)
        action = _find_action(match.group(0) + text[match.end():end])
        found += [
            Detection(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                zone=frame.zone,
                object_type=object_type,
                attributes=dict(attributes),
                action=action,
                confidence=confidence,
            )
            for _ in range(_count_before(text[:match.start()]))
        ]
    if found:
        return found, any(d.confidence < MIN_CONFIDENCE for d in found)
    leftover = set(re.findall(r"[a-z]+", text.lower())) - _QUIET_WORDS
    return [], bool(leftover)


def _count_before(text: str) -> int:
    """Read a number just before an object, so 'two people' gives two detections."""
    match = re.search(r"\b(two|three|four|five|[2-9])\s+$", text, re.IGNORECASE)
    if not match:
        return 1
    word = match.group(1).lower()
    return _NUMBERS.get(word) or int(word)


def _vehicle(match: re.Match[str]) -> tuple[str, dict[str, str], float]:
    """Read type, color, make and model from a vehicle match."""
    object_type = VEHICLE_WORDS.get((match["type"] or "").lower(), "")
    make, model = (match["make"] or "").lower(), ""
    if match["model"]:
        pattern = next(p for p in MODELS if re.fullmatch(p, match["model"], re.IGNORECASE))
        model, default_make, object_type = MODELS[pattern]
        make = make or default_make
    kind = (match["kind1"] or match["kind2"] or "").lower()
    attributes = {
        "color": _normal_color(match["color"]),
        "make": make,
        "model": model,
        "kind": "" if kind == "parked" else kind,
    }
    attributes = {key: value for key, value in attributes.items() if value}
    return object_type, attributes, 0.95 if model else 0.9 if attributes else 0.5


def _person(match: re.Match[str]) -> tuple[str, dict[str, str], float]:
    """Read clothing, carried items and role from a person match."""
    attributes = {key: value.lower() for key, value in match.groupdict().items() if value}
    return "person", attributes, 0.9


def _animal(match: re.Match[str]) -> tuple[str, dict[str, str], float]:
    """Read the species from an animal match."""
    return "animal", {"species": match["species"].lower()}, 0.9


def _normal_color(color: str | None) -> str:
    """Lower-case a color and use one spelling of gray."""
    return re.sub(r"\s+", " ", (color or "").lower()).replace("grey", "gray")


def _find_action(text: str) -> str:
    """Return the action mentioned earliest in the text, or an empty string."""
    hits = [
        (match.start(), name)
        for pattern, name in _ACTIONS
        if (match := re.search(rf"\b(?:{pattern})\b", text, re.IGNORECASE))
    ]
    return min(hits)[1] if hits else ""


def _clean_llm_answer(answer: list[Any], frame: Frame) -> list[Detection]:
    """Keep only well-formed items of an allowed type from the LLM's JSON."""
    cleaned: list[Detection] = []
    for item in answer:
        if not isinstance(item, dict) or not isinstance(item.get("object_type"), str):
            continue
        object_type = item["object_type"].strip().lower()
        if object_type not in ALLOWED_TYPES:
            continue
        attributes = _clean_attributes(item.get("attributes"), object_type)
        score = item.get("confidence")
        score = float(score) if isinstance(score, (int, float)) else MIN_CONFIDENCE
        cleaned.append(Detection(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            zone=frame.zone,
            object_type=object_type,
            attributes=attributes,
            action=str(item.get("action") or "").lower(),
            confidence=min(max(score, 0.0), 1.0),
        ))
    return cleaned


def _clean_attributes(raw: Any, object_type: str) -> dict[str, str]:
    """Keep known attributes. Models sometimes send plain text such as "white" instead."""
    if isinstance(raw, str):
        key = ("color" if object_type in VEHICLE_TYPES
               else "species" if object_type == "animal" else "clothing")
        raw = {key: raw}
    if not isinstance(raw, dict):
        return {}
    return {
        key: str(value).strip().lower().replace("grey", "gray")
        for key, value in raw.items() if key in _ATTRIBUTE_KEYS and value
    }
