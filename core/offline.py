"""Offline / privacy mode: one switch that keeps everything on this machine.

    SIGN_OFFLINE=1 streamlit run dashboard/app.py
    SIGN_OFFLINE=1 uvicorn api.server:app --port 8000
    python -m inference.sentence_detection --offline        # same as SIGN_OFFLINE=1

When on:
  * grammar: SIGN_LLM_PROVIDER is forced to "none" (rule-based), or "ollama" if you chose it and
    OLLAMA_URL points to this machine; cloud LLMs are never called, even with an API key set
  * speech: pyttsx3 only (on-device); the online gTTS fallback is disabled, so the dashboard and
    POST /speech return no audio
  * API: POST /translate/video is refused (send landmarks to /translate/landmarks instead)
  * dashboard: the live webcam uses no STUN server (WebRTC stays on this machine)
"""

from __future__ import annotations

import os
from urllib.parse import urlparse

ENV = "SIGN_OFFLINE"
LABEL = "OFFLINE MODE"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def is_offline() -> bool:
    return os.getenv(ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def enable_offline() -> None:
    """Turn offline mode on for this process (what --offline does)."""
    os.environ[ENV] = "1"


def is_local_url(url: str) -> bool:
    return (urlparse(url).hostname or "").lower() in LOCAL_HOSTS
