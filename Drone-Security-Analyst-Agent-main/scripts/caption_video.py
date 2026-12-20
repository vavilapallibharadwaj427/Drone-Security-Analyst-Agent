"""Turn a real video into a scenario file the pipeline can read. Runs offline, not in the app.

It samples one frame every few seconds, asks Gemini to describe each one, and saves the
captions with thumbnails. Telemetry is synthetic because the source video has none.

Usage:
    python -m scripts.caption_video path/to/video.mp4 --every 2 --zone parking
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2

from src.detection import ALLOWED_TYPES
from src.llm import PAUSE_SECONDS, LLMClient
from src.models import ZONES, Frame, Telemetry, to_dict
from src.prompts import CAPTION_FRAME
from src.simulator import BATTERY_DRAIN_PER_MIN, CRUISE_ALTITUDE_M, DRONE_ID, ZONE_COORDS

OUT = Path("data/video_captions.json")
FRAMES_DIR = Path("data/video_frames")
THUMBNAIL_WIDTH = 640
ATTEMPTS = 3


def sample_frames(video: Path, every_seconds: float) -> Iterator[tuple[float, bytes]]:
    """Yield (seconds into the video, JPEG bytes) at a fixed interval."""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not fps:
        raise SystemExit(f"Cannot read video: {video}")
    step = max(1, round(fps * every_seconds))
    number = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if number % step == 0:
            height = round(image.shape[0] * THUMBNAIL_WIDTH / image.shape[1])
            small = cv2.resize(image, (THUMBNAIL_WIDTH, height), interpolation=cv2.INTER_AREA)
            yield number / fps, cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        number += 1
    capture.release()


def caption(llm: LLMClient, image: bytes) -> dict[str, Any]:
    """Describe one frame. Stops the script if Gemini keeps failing; captions are never made up."""
    prompt = CAPTION_FRAME.format(allowed=", ".join(sorted(ALLOWED_TYPES)), zones=", ".join(ZONES))
    for attempt in range(ATTEMPTS):
        answer = llm.generate_json(prompt, image=image)
        if isinstance(answer, dict) and answer.get("description"):
            return answer
        if attempt < ATTEMPTS - 1:
            print(f"  no answer ({llm.last_error}); waiting before another try")
            time.sleep(PAUSE_SECONDS)
    raise SystemExit("Gemini did not answer. Nothing was saved; please try again later.")


def synthetic_telemetry(stamp: datetime, start: datetime, zone: str) -> Telemetry:
    """Invent a steady hover over the zone, because the source video has no flight data."""
    lat, lon = ZONE_COORDS[zone]
    minutes = (stamp - start).total_seconds() / 60
    return Telemetry(
        timestamp=stamp, drone_id=DRONE_ID, lat=lat, lon=lon, altitude_m=CRUISE_ALTITUDE_M,
        battery_pct=round(90 - minutes * BATTERY_DRAIN_PER_MIN, 1), zone=zone, wind_speed_mps=3.0,
    )


def build_scenario(args: argparse.Namespace, llm: LLMClient) -> dict[str, Any]:
    """Caption every sampled frame and collect the result in the scenario format."""
    frames: list[Frame] = []
    telemetry: list[Telemetry] = []
    images: list[bytes] = []
    for number, (seconds, image) in enumerate(sample_frames(args.video, args.every), start=1):
        answer = caption(llm, image)
        zone = args.zone or answer.get("zone_guess")
        zone = zone if zone in ZONES else "parking"
        stamp = args.start + timedelta(seconds=round(seconds))
        objects = answer.get("objects")
        risk = str(answer.get("risk_hint") or "")
        frames.append(Frame(
            frame_id=f"F{number:04d}", timestamp=stamp, description=str(answer["description"]),
            zone=zone, source="video", thumbnail=f"{args.frames_dir.as_posix()}/F{number:04d}.jpg",
            objects=objects if isinstance(objects, list) else [],
            risk_hint="" if risk.lower() == "none" else risk,
        ))
        telemetry.append(synthetic_telemetry(stamp, args.start, zone))
        images.append(image)
        print(f"F{number:04d} {seconds:5.1f}s  {answer['description']}")
    args.frames_dir.mkdir(parents=True, exist_ok=True)
    for frame, image in zip(frames, images):
        Path(frame.thumbnail).write_bytes(image)
    return {
        "scenario": "video",
        "source": {"title": args.title or args.video.name, "url": args.url, "license": args.license,
                   "captioned_by": " / ".join(llm.models), "telemetry": "synthetic"},
        "property": {"known_vehicles": []},
        "telemetry": [to_dict(item) for item in telemetry],
        "frames": [to_dict(item) for item in frames],
    }


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Caption a real video with Gemini.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--every", type=float, default=2.0, help="seconds between sampled frames")
    parser.add_argument("--start", type=datetime.fromisoformat, default=datetime(2026, 12, 14, 14, 0))
    parser.add_argument("--zone", choices=ZONES, help="fixed zone; otherwise Gemini guesses")
    parser.add_argument("--title", default="")
    parser.add_argument("--url", default="")
    parser.add_argument("--license", default="")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--frames-dir", type=Path, default=FRAMES_DIR)
    args = parser.parse_args()

    llm = LLMClient()
    if llm.is_mock:
        raise SystemExit("Captioning needs GEMINI_API_KEY in .env or the environment.")
    scenario = build_scenario(args, llm)
    args.out.write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {len(scenario['frames'])} captions to {args.out}")


if __name__ == "__main__":
    main()
