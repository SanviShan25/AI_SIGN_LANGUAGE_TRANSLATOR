"""Shared test setup: tests never need datasets, models, a webcam or the network."""

import pytest

API_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY")


@pytest.fixture(autouse=True)
def no_network_llm(monkeypatch):
    """Grammar always uses the offline rule-based fallback (a test can still override this)."""
    for k in API_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SIGN_LLM_PROVIDER", "none")
    monkeypatch.delenv("SIGN_OFFLINE", raising=False)
