"""Shared fixtures. Every test runs in mock mode, even if a real key is configured."""

import pytest


@pytest.fixture(autouse=True)
def mock_mode(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
