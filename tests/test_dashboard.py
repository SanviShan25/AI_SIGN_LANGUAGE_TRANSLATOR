"""Dashboard "Patient conversation" page, driven headless with Streamlit's AppTest.
No webcam (streamlit-webrtc is stubbed out), no network (speech is switched off), and it works
with or without a trained model (confirm prompts are injected as session state)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from core.config import InferenceConfig  # noqa: E402
from core.confirm import ConfirmSession  # noqa: E402

APP = str(ROOT / "dashboard" / "app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setitem(sys.modules, "streamlit_webrtc", None)   # -> ImportError: no live webcam
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    speak = next(t for t in at.toggle if t.label.startswith("Speak patient"))
    speak.set_value(False).run()                                  # never call online speech in tests
    return at


def texts(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def convo(at) -> list:
    return at.session_state["conversation"] if "conversation" in at.session_state else []


def submit(at, text):
    """Type into the reply form and press "Show to patient" (one run, as a form submits)."""
    at.text_input(key="reply_text").input(text)
    next(b for b in at.button if b.label == "Show to patient").click()
    at.run()


def test_page_has_big_patient_and_staff_cards(app):
    md = texts(app)
    # who is speaking is written out, not shown by colour only; live region for screen readers
    assert "Patient says" in md and "Staff says" in md and 'aria-live="polite"' in md
    assert "Waiting for the patient to sign" in md
    assert [b.label for b in app.button if b.key and b.key.startswith("quick_")] == [
        "Yes", "No", "Wait please", "Interpreter is coming", "Point to where it hurts"]
    assert any("Not for consent" in c.value for c in app.caption)


def test_quick_reply_and_typed_reply(app):
    app.button(key="quick_4").click().run()
    assert convo(app)[-1]["who"] == "staff" and convo(app)[-1]["text"] == "Point to where it hurts"
    assert "Point to where it hurts" in texts(app)
    submit(app, "The doctor will see you in 10 minutes")
    assert convo(app)[-1] == {**convo(app)[-1], "who": "staff", "text": "The doctor will see you in 10 minutes"}


def test_reply_is_html_escaped(app):
    submit(app, "<b>x</b>")
    md = texts(app)
    assert "&lt;b&gt;x&lt;/b&gt;" in md and "<b>x</b>" not in md


def test_yes_no_board(app):
    app.button(key="picto_yes").click().run()
    assert convo(app)[-1]["who"] == "patient" and convo(app)[-1]["text"] == "Yes"
    app.button(key="picto_no").click().run()
    assert convo(app)[-1]["text"] == "No"
    # buttons say YES / NO in words (and the icon is decorative)
    assert app.button(key="picto_yes").label == "✓ YES" and app.button(key="picto_no").label == "✗ NO"


def test_confirm_prompts_only_confirmed_words_reach_staff(app):
    session = ConfirmSession(0.65, InferenceConfig())
    session.offer([("pain", 0.95), ("doctor", 0.03), ("help", 0.01), ("_none", 0.01)])      # confirm
    session.offer([("doctor", 0.68), ("nurse", 0.20), ("help", 0.07), ("_none", 0.05)])     # did you mean
    session.offer([("water", 0.90), ("yes", 0.05), ("no", 0.03), ("_none", 0.02)])          # rejected below
    app.session_state["conv_upload"] = {"file": "test", "res": {"words": [], "segments": []},
                                        "session": session, "done": False}
    app.run()
    assert any("You signed" in m.value and "Correct?" in m.value for m in app.markdown)
    app.button(key="conv_u1_opt1").click().run()
    assert any("Did you mean" in m.value for m in app.markdown)
    app.button(key="conv_u2_opt2").click().run()                 # patient picks option 2: NURSE
    app.button(key="conv_u3_none").click().run()                 # "none of these": WATER dropped
    msg = convo(app)[-1]
    assert msg["who"] == "patient"
    assert [g.split(" ")[0] for g in msg["gloss"]] == ["PAIN", "NURSE"]
    assert "water" not in msg["text"].lower()


def test_clear_conversation(app):
    app.button(key="quick_0").click().run()
    assert convo(app)
    app.button(key="clear_conversation").click().run()
    assert convo(app) == [] and "Nothing yet." in texts(app)


def test_offline_mode_is_shown(monkeypatch):
    monkeypatch.setitem(sys.modules, "streamlit_webrtc", None)
    monkeypatch.setenv("SIGN_OFFLINE", "1")
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    assert any("Offline mode" in s.value for s in at.sidebar.success)
    assert any("nothing leaves this computer" in c.value for c in at.caption)
