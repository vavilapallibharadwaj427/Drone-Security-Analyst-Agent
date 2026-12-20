"""Gemini wrapper with a mock mode.

Every method returns None when there is no API key or a call fails. Callers treat None as
"use your own non-LLM fallback", so the agent keeps working either way.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Tried in order. The light models answered in 1-5 seconds when larger ones timed out.
DEFAULT_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
DEADLINE_SECONDS = 15.0
MAX_FAILURES = 2  # failures in a row before live calls are paused
PAUSE_SECONDS = 60.0


@dataclass
class ToolStep:
    """One model turn in a tool conversation: either tool calls or a final text."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    text: str = ""
    raw: Any = None  # the SDK message, sent back unchanged on the next turn


class LLMClient:
    """Thin client for text, JSON, images, tools and embeddings."""

    def __init__(self, api_key: str | None = None, mock: bool = False) -> None:
        """Use the given key, or GEMINI_API_KEY from the environment or .env file.

        With mock=True any key is ignored.
        """
        load_dotenv()
        key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        preferred = os.getenv("GEMINI_MODEL")
        models = [preferred, *DEFAULT_MODELS] if preferred else DEFAULT_MODELS
        self.models = tuple(dict.fromkeys(models))
        self.embed_model = os.getenv("GEMINI_EMBED_MODEL") or DEFAULT_EMBED_MODEL
        self.last_error: str | None = None
        self._failures = 0
        self._paused_until = 0.0
        self._client = self._connect(key) if key and not mock else None

    @property
    def is_mock(self) -> bool:
        """True when no live model is available."""
        return self._client is None

    def generate_text(self, prompt: str, system: str | None = None) -> str | None:
        """Return the model's text answer, or None."""
        return self._generate(prompt, {"system_instruction": system} if system else {})

    def generate_json(
        self, prompt: str, system: str | None = None, image: bytes | None = None
    ) -> Any | None:
        """Return the model's answer parsed as JSON, or None. The image must be a JPEG."""
        config: dict[str, Any] = {"response_mime_type": "application/json", "temperature": 0}
        if system:
            config["system_instruction"] = system
        contents: Any = prompt
        if image and not self.is_mock:
            from google.genai import types

            contents = [types.Part.from_bytes(data=image, mime_type="image/jpeg"), prompt]
        text = self._generate(contents, config)
        if text is None:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            self._record(error)
            return None

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        """Return one embedding per text, or None."""
        if not texts:
            return None
        return self._call(lambda client: [
            item.values
            for item in client.models.embed_content(
                model=self.embed_model, contents=texts
            ).embeddings
        ])

    def tool_step(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], system: str
    ) -> ToolStep | None:
        """Ask for the next step of a tool conversation, or None on failure.

        Each message is one of {"user": text}, {"model": text}, {"step": ToolStep} or
        {"results": [(tool name, result)]}.
        """
        if self.is_mock:
            return None
        from google.genai import types

        contents = [_to_content(message, types) for message in messages]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            tools=[types.Tool(function_declarations=tools)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        return self._try_models(lambda client, model: _to_step(
            client.models.generate_content(model=model, contents=contents, config=config)
        ))

    def _connect(self, key: str) -> Any | None:
        """Create the SDK client. Imported here so mock mode never needs the SDK."""
        try:
            from google import genai

            return genai.Client(
                api_key=key, http_options={"timeout": int(DEADLINE_SECONDS * 1000)}
            )
        except Exception as error:
            self._record(error)
            return None

    def _generate(self, contents: Any, config: dict[str, Any]) -> str | None:
        """Ask for text, returning None on any failure."""
        return self._try_models(lambda client, model: client.models.generate_content(
            model=model, contents=contents, config=config
        ).text or None)

    def _try_models(self, request: Callable[[Any, str], Any]) -> Any | None:
        """Try each model in turn until one answers."""
        for model in self.models:
            answer = self._call(lambda client: request(client, model))
            if answer is not None:
                return answer
        return None

    def _call(self, request: Callable[[Any], Any]) -> Any | None:
        """Run one request, pausing live calls for a while after repeated failures."""
        if self._client is None or time.monotonic() < self._paused_until:
            return None
        try:
            result = run_with_deadline(lambda: request(self._client), DEADLINE_SECONDS)
        except Exception as error:  # any SDK or network failure means "fall back"
            self._record(error)
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                self._failures = 0
                self._paused_until = time.monotonic() + PAUSE_SECONDS
            return None
        self._failures = 0
        self.last_error = None
        return result

    def _record(self, error: Exception) -> None:
        """Remember the last failure so the dashboard can show it."""
        self.last_error = f"{type(error).__name__}: {error}"
        logger.warning("LLM unavailable, using fallback: %s", type(error).__name__)


def run_with_deadline(work: Callable[[], Any], seconds: float) -> Any:
    """Run work, raising TimeoutError if it takes too long.

    The SDK's own timeout does not limit total time: a call was seen hanging for minutes.
    The abandoned thread is a daemon, so it cannot keep the program open.
    """
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["result"] = work()
        except Exception as error:
            outcome["error"] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"no answer within {seconds:.0f} seconds")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def _to_content(message: dict[str, Any], types: Any) -> Any:
    """Convert one of our plain messages to the SDK's format."""
    if "step" in message:
        return message["step"].raw
    if "results" in message:
        parts = [types.Part.from_function_response(name=name, response={"result": result})
                 for name, result in message["results"]]
        return types.Content(role="user", parts=parts)
    role = "user" if "user" in message else "model"
    return types.Content(role=role, parts=[types.Part(text=message[role])])


def _to_step(response: Any) -> ToolStep | None:
    """Read the tool calls or text from an SDK response. Returns None if it is empty."""
    content = response.candidates[0].content if response.candidates else None
    parts = (content.parts if content else None) or []
    calls = [(p.function_call.name, dict(p.function_call.args or {})) for p in parts if p.function_call]
    text = "".join(p.text for p in parts if p.text and not p.thought).strip()
    return ToolStep(calls, text, content) if calls or text else None


def check_connection() -> None:
    """Say whether Gemini answers and how fast. Never prints the key."""
    llm = LLMClient()
    if llm.is_mock:
        print("Mock mode: no GEMINI_API_KEY is set.")
        return
    checks = {
        f"text ({', then '.join(llm.models)})": lambda: llm.generate_text("Reply with the word: ok"),
        f"embeddings ({llm.embed_model})": lambda: llm.embed(["test"]),
    }
    for name, check in checks.items():
        started = time.monotonic()
        answered = check() is not None
        status = "working" if answered else f"failed ({llm.last_error})"
        print(f"{name}: {status}, {time.monotonic() - started:.1f} s")


if __name__ == "__main__":
    check_connection()
