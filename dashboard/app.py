"""Streamlit dashboard.

    streamlit run dashboard/app.py          # model dropdown: patient (default) / combined / benchmark
    SIGN_MODEL_PATH=models/x.pt streamlit run dashboard/app.py   # adds this checkpoint, selected first
    SIGN_OFFLINE=1 streamlit run dashboard/app.py   # offline mode: no cloud LLM, no gTTS, no STUN

Pages
  Patient conversation   patient signs (webcam, or an uploaded clip) -> big text for staff; staff
                         replies / quick replies in big text for the patient; YES / NO pictograms;
                         history kept in this browser session only
  Translator tools       live webcam | upload video | gloss -> sentence | model report
Confirm mode (default on for the healthcare model, core/confirm.py): every sign is shown as
big option buttons (top-3 + "none of these"); only confirmed words go into the sentence.
"""

import html
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from core.config import (CFG, DEFAULT_MODEL_CHOICE, MODEL_CHOICES, MODEL_PATH_ENV, REPORTS_DIR, ROOT,
                         model_path)
from core.confirm import LOG_PATH, NONE_CHOICE, ConfirmSession, confirm_default
from core.offline import is_offline
from llm_layer.grammar_correction import _pick_provider, gloss_to_sentence
from speech.text_to_speech import speak, synthesize_mp3

OFFLINE = is_offline()
QUICK_REPLIES = ["Yes", "No", "Wait please", "Interpreter is coming", "Point to where it hurts"]
PAGES = ["🩺 Patient conversation", "🛠️ Translator tools"]

st.set_page_config(page_title="AI Sign Language Translator", page_icon="🤟", layout="wide")

# large, high-contrast UI: big button text, visible focus ring; meaning always in words, not colour
st.markdown("""<style>
div.stButton > button, div.stFormSubmitButton > button {font-size: 1.35rem; min-height: 3.2rem; font-weight: 600;}
div.stButton > button:focus-visible {outline: 4px solid #ffbf00; outline-offset: 2px;}
.say {border: 4px solid currentColor; border-radius: 12px; padding: 1rem 1.4rem; margin: .4rem 0 1rem 0;}
.say .who {font-size: 1.1rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;}
.say .text {font-size: 3rem; line-height: 1.2; font-weight: 700;}
.say .gloss {font-size: 1.2rem;}
.patient {background: #000; color: #fff;}
.staff {background: #fff; color: #000;}
.picto {font-size: 2.6rem; text-align: center;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor(path: str):
    from core.model import load_predictor as load
    return load(Path(path))


def new_extractor():
    from core.landmarks import LandmarkExtractor
    return LandmarkExtractor()


def label(word: str) -> str:
    return predictor.display(word) if predictor is not None else word.upper()


def say_aloud(sentence: str):
    """Speech for hearing staff: on this computer in offline mode, else browser audio (gTTS)."""
    if not (speak_out and sentence):
        return
    if OFFLINE:
        speak(sentence)
    else:
        st.session_state.audio = synthesize_mp3(sentence)


def show_sentence(sentence, backend):
    st.markdown(f"### 🗣️ {sentence}")
    st.caption(f"grammar backend: {backend}")
    say_aloud(sentence)


# ------------------------------------------------------------ conversation
def conversation() -> list:
    return st.session_state.setdefault("conversation", [])


def add_message(who: str, text: str, gloss: list[str] | None = None):
    """who: "patient" | "staff". Kept in this browser session (memory) only, never on disk."""
    conversation().append({"who": who, "text": text, "gloss": gloss or [], "time": time.strftime("%H:%M")})


def add_patient_words(words: list[str]):
    sentence, _ = gloss_to_sentence(words)
    add_message("patient", sentence, [label(w) for w in words])
    say_aloud(sentence)


def bubble(msg: dict | None, who: str, empty: str):
    """Big high-contrast card; "PATIENT SAYS" / "STAFF SAYS" in words, not only colours."""
    title = "Patient says" if who == "patient" else "Staff says"
    text = html.escape(msg["text"]) if msg else f"<i>{html.escape(empty)}</i>"
    gloss = (f'<div class="gloss">signed: {html.escape(" · ".join(msg["gloss"]))}</div>'
             if msg and msg.get("gloss") else "")
    st.markdown(f'<div class="say {who}" role="status" aria-live="polite"><div class="who">{title}</div>'
                f'<div class="text">{text}</div>{gloss}</div>', unsafe_allow_html=True)


def last(who: str) -> dict | None:
    return next((m for m in reversed(conversation()) if m["who"] == who), None)


# ------------------------------------------------------------- confirm mode
def new_session() -> ConfirmSession:
    return ConfirmSession(lower_bound, CFG.inference, model=Path(ckpt_path).name,
                          log_path=LOG_PATH if log_confirmations else None)


def prompt_buttons(prompt, key: str, waiting: int = 0) -> int | None:
    """Big buttons for one prompt; returns the choice (1-3, 0 = none) if one was pressed."""
    st.markdown(f"#### {prompt.question(label)}" + (f"  _(+{waiting} more)_" if waiting else ""))
    choice = None
    for i, (lbl, p) in enumerate(prompt.options, start=1):
        if st.button(f"{i} · {label(lbl)}   ({p:.0%})", key=f"{key}_opt{i}", use_container_width=True,
                     type="primary" if i == 1 else "secondary"):
            choice = i
    if st.button("✗ None of these", key=f"{key}_none", use_container_width=True):
        choice = NONE_CHOICE
    return choice


# --------------------------------------------------------------- live input
def live_panel(key: str, on_sentence):
    """Webcam -> recogniser (-> confirm prompts) -> on_sentence(words). Returns a function that
    runs the update loop; call it LAST on the page (it blocks while the camera is on)."""
    try:
        import av
        from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
    except ImportError:
        st.warning("Install `streamlit-webrtc` and `av` for the live webcam in the browser, "
                   "or run `make patient` locally.")
        return lambda: None
    if predictor is None:
        st.info("Train a model first: `python -m training.train_transformer`")
        return lambda: None
    from core.landmarks import draw_landmarks, framing_hint
    from core.recognizer import FpsMeter, StreamingRecognizer
    pred = predictor

    class Processor(VideoProcessorBase):
        def __init__(self):
            self.ex = new_extractor()
            self.rec = StreamingRecognizer(lambda r: pred.predict(r, top_k=4), CFG.inference)
            self.meter = FpsMeter()
            self.lock = threading.Lock()
            self.finished: list[list[str]] = []
            self.session = new_session() if confirm_on else None

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            vec, dbg = self.ex.process(img)
            with self.lock:
                self.rec.fps = self.meter.tick()
                for ev in self.rec.push(vec):
                    if self.session is not None:
                        if ev.kind in ("word", "rejected"):
                            self.rec.words.clear()       # sentence = confirmed words only
                            self.session.offer(ev.top_k)
                    elif ev.kind == "sentence_end" and ev.words:
                        self.finished.append(ev.words)
                s = self.session
                if s is not None and s.confirmed and not s.pending and self.rec.sentence_pause():
                    self.finished.append(s.take_sentence())
            out = draw_landmarks(img, dbg)[:, ::-1].copy()
            hint = framing_hint(vec)
            if hint:
                import cv2
                cv2.putText(out, hint, (10, out.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
            return av.VideoFrame.from_ndarray(out, format="bgr24")

    ctx = webrtc_streamer(key=f"{key}_{choice}_{confirm_on}", mode=WebRtcMode.SENDRECV,
                          video_processor_factory=Processor,
                          media_stream_constraints={"video": True, "audio": False},
                          rtc_configuration={"iceServers": [] if OFFLINE else
                                             [{"urls": ["stun:stun.l.google.com:19302"]}]})
    st.caption("Sign a word, then hold still (~0.4 s) or drop your hands. Keep hands down ~1.5 s to "
               "finish the sentence." + (" Confirm each sign with the buttons." if confirm_on else ""))
    vp = ctx.video_processor
    shown = None
    if vp is not None and vp.session is not None:
        with vp.lock:
            prompt, waiting = vp.session.current, len(vp.session.pending) - 1
        if prompt is not None:
            shown = prompt.id
            picked = prompt_buttons(prompt, f"{key}_p{prompt.id}", waiting)
            if picked is not None:
                with vp.lock:
                    vp.session.answer(picked)
                st.rerun()
        c1, c2 = st.columns(2)
        if c1.button("Finish sentence now", key=f"{key}_finish"):
            with vp.lock:
                words = vp.session.take_sentence()
            if words:
                on_sentence(words)
                st.rerun()
        if c2.button("Clear signs", key=f"{key}_clear"):
            with vp.lock:
                vp.session.clear()
            st.rerun()
    status, gloss_box = st.empty(), st.empty()

    def run():
        while ctx.state.playing and ctx.video_processor:
            p = ctx.video_processor
            with p.lock:
                words = list(p.session.confirmed if p.session is not None else p.rec.words)
                top, signing = p.rec.last_top_k, p.rec.in_sign
                done, p.finished = p.finished, []
                head = p.session.current.id if p.session is not None and p.session.current else None
            status.markdown(f"**State:** {'✋ signing' if signing else 'waiting'}"
                            + (f" — last guess **{label(top[0][0])}** {top[0][1]:.0%}" if top else ""))
            gloss_box.markdown("**Signed so far:** " + " · ".join(label(w) for w in words))
            for ws in done:
                on_sentence(ws)
            if done or head != shown:   # new sentence or new question: redraw the page
                st.rerun()
            time.sleep(0.2)
    return run


# ------------------------------------------------------------- upload input
def upload_panel(key: str, on_sentence, details: bool = False):
    """A clip of one or more signs -> (confirm prompts) -> on_sentence(words)."""
    up = st.file_uploader("Video of the signs", type=["mp4", "avi", "mov", "webm", "mkv"], key=f"{key}_file")
    state_key = f"{key}_upload"
    if up is not None and predictor is not None:
        file_id = f"{up.name}:{up.size}:{choice}:{confirm_on}"
        if st.session_state.get(state_key, {}).get("file") != file_id:
            with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as f:
                f.write(up.getbuffer())
            with st.spinner("Extracting landmarks..."):
                from core.pipeline import translate_video
                with new_extractor() as ex:
                    res = translate_video(f.name, predictor, ex, "sentence" if confirm_on else "auto")
            Path(f.name).unlink(missing_ok=True)
            state = {"file": file_id, "res": res, "session": None, "done": False}
            if confirm_on:
                state["session"] = new_session()
                for seg in res["segments"]:
                    state["session"].offer(seg["top_k"])
            else:
                if res["words"]:
                    on_sentence(res["words"])
                state["done"] = True
            st.session_state[state_key] = state
    state = st.session_state.get(state_key)
    if not state:
        return
    session = state.get("session")
    if session is not None and not state["done"]:
        prompt = session.current
        if prompt is not None:
            picked = prompt_buttons(prompt, f"{key}_u{prompt.id}", len(session.pending) - 1)
            if picked is not None:
                session.answer(picked)
                st.rerun()
        else:
            state["done"] = True
            words = session.take_sentence()
            if words:
                on_sentence(words)
            else:
                st.warning("No sign confirmed. Try again, with the hands clearly in view.")
            st.rerun()
    elif state["done"] and not state["res"]["words"] and session is None:
        st.warning("No confident sign found. Check lighting / that hands are visible.")
    if details:
        with st.expander("Details"):
            st.json(state["res"])


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🤟 Sign Translator")
if OFFLINE:
    st.sidebar.success("🔒 **Offline mode**: no cloud LLM, no online speech, no STUN server; "
                       "only landmarks are processed, on this machine.")
page = st.sidebar.radio("Page", PAGES)
choices = dict(MODEL_CHOICES)
default_choice = DEFAULT_MODEL_CHOICE
if os.getenv(MODEL_PATH_ENV, "").strip():  # $SIGN_MODEL_PATH: offered first and selected
    default_choice = f"custom ({model_path().name})"
    choices = {default_choice: (model_path(), REPORTS_DIR, f"${MODEL_PATH_ENV}"), **choices}
names = list(choices)
choice = st.sidebar.selectbox("Model", names, index=names.index(default_choice),
                              format_func=lambda n: f"{n}: {choices[n][2]}")
ckpt_path, reports_dir, _ = choices[choice]
predictor = None
try:
    predictor = load_predictor(str(ckpt_path))
    st.sidebar.success(f"Model loaded: {len(predictor.sign_classes)} signs")
    st.sidebar.caption(f"checkpoint: {Path(ckpt_path).name}")
    if predictor.metrics.get("val_acc") is not None:
        st.sidebar.metric("Validation accuracy", f"{predictor.metrics['val_acc']:.1%}")
    with st.sidebar.expander("Known signs"):
        st.write(", ".join(predictor.display(c) for c in predictor.sign_classes))
    predictor.apply_thresholds(CFG.inference)  # tuned decision rule stored in the checkpoint
except Exception as e:
    st.sidebar.error(f"No model: {e}")

st.sidebar.caption(f"LLM provider: **{_pick_provider()}** "
                   + ("(offline mode: rule-based or local ollama only)" if OFFLINE
                      else "(set SIGN_LLM_PROVIDER / API key; SIGN_OFFLINE=1 keeps it local)"))
tuned_lower = confirm_default(ckpt_path)
confirm_on = st.sidebar.toggle("Confirm mode", value=tuned_lower is not None, key=f"confirm_{choice}",
                               help="Show every sign as buttons (top-3 + none of these); only "
                                    "confirmed words go into the sentence.")
lower_bound = tuned_lower if tuned_lower is not None else 0.5
log_confirmations = st.sidebar.toggle("Log confirmations (local file, no video)", value=True,
                                      disabled=not confirm_on, help=f"{LOG_PATH.relative_to(ROOT)}")
with st.sidebar.expander("Decision rule"):
    CFG.inference.confidence_threshold = st.slider(
        "Confidence threshold", 0.1, 0.99, CFG.inference.confidence_threshold, 0.05, key=f"threshold_{choice}",
        help="Minimum top-1 probability to accept a word (default: the value tuned for this model).")
    CFG.inference.margin = st.slider(
        "Margin (top-1 minus top-2)", 0.0, 0.9, CFG.inference.margin, 0.05, key=f"margin_{choice}",
        help="Reject a word when the second guess is this close (default: the value tuned for this model).")
    if confirm_on:
        lower_bound = st.slider("'Did you mean' lower bound", 0.1, 0.95, lower_bound, 0.05,
                                key=f"lower_{choice}", help="Unsure signs above this are asked, not dropped.")
speak_out = st.sidebar.toggle("Speak patient sentences (for hearing staff)", value=True)

if st.session_state.get("audio"):
    st.audio(st.session_state.pop("audio"), format="audio/mp3", autoplay=True)

# ================================================================ pages
if page == PAGES[0]:
    st.title("Patient conversation")
    st.caption("For short everyday requests while an interpreter is arranged. Not for consent, "
               "diagnosis or medication decisions. The conversation stays in this browser session "
               "only (not saved to disk)" + ("; offline mode: nothing leaves this computer." if OFFLINE else "."))
    top_left, top_right = st.columns(2)
    with top_left:
        bubble(last("patient"), "patient", "Waiting for the patient to sign...")
    with top_right:
        bubble(last("staff"), "staff", "Type a reply or pick a quick reply below.")

    patient_col, staff_col = st.columns([3, 2], gap="large")
    with staff_col:
        st.subheader("Staff reply")
        with st.form("reply", clear_on_submit=True):
            reply = st.text_input("Reply to show the patient in large text", key="reply_text")
            if st.form_submit_button("Show to patient", use_container_width=True) and reply.strip():
                add_message("staff", reply.strip())
                st.rerun()
        st.markdown("**Quick replies**")
        for i, q in enumerate(QUICK_REPLIES):
            if st.button(q, key=f"quick_{i}", use_container_width=True):
                add_message("staff", q)
                st.rerun()
        st.markdown("**Yes / No board** (the patient can point or tap)")
        y, n = st.columns(2)
        y.markdown('<div class="picto" aria-hidden="true">👍</div>', unsafe_allow_html=True)
        n.markdown('<div class="picto" aria-hidden="true">👎</div>', unsafe_allow_html=True)
        if y.button("✓ YES", key="picto_yes", use_container_width=True):
            add_message("patient", "Yes", ["YES (tapped)"])
            st.rerun()
        if n.button("✗ NO", key="picto_no", use_container_width=True):
            add_message("patient", "No", ["NO (tapped)"])
            st.rerun()

    with patient_col:
        st.subheader("Patient signs")
        run_live = live_panel("conv_live", add_patient_words)
        with st.expander("No camera? Use a recorded clip"):
            upload_panel("conv", add_patient_words)

    st.subheader("Conversation")
    if not conversation():
        st.write("Nothing yet.")
    for m in reversed(conversation()):
        who = "Patient" if m["who"] == "patient" else "Staff"
        st.markdown(f"**{m['time']} · {who}:** {html.escape(m['text'])}")
    if st.button("Clear conversation", key="clear_conversation"):
        st.session_state.conversation = []
        st.rerun()
    run_live()   # last: blocks while the camera is on

else:
    live_tab, upload_tab, gloss_tab, report_tab = st.tabs(
        ["📷 Live webcam", "🎞️ Upload video", "✍️ Gloss → sentence", "📊 Model report"])

    with upload_tab:
        st.write("Upload a clip of one sign or several signs in a row.")
        upload_panel("tools", add_patient_words, details=True)
        if last("patient"):
            st.markdown(f"### 🗣️ {last('patient')['text']}")

    with gloss_tab:
        txt = st.text_input("Type a gloss sequence", "ME HAPPY SEE YOU")
        if st.button("Translate"):
            s, b = gloss_to_sentence(txt.split())
            show_sentence(s, b)

    with report_tab:
        st.caption(f"reports: `{Path(reports_dir).relative_to(ROOT) if Path(reports_dir).is_relative_to(ROOT) else reports_dir}`")
        mpath = reports_dir / "metrics.json"
        if not mpath.exists():
            st.info("Run `python -m training.evaluate` to generate the report.")
        else:
            m = json.loads(mpath.read_text())
            c = st.columns(4)
            c[0].metric("Test top-1", f"{m['top1_accuracy']:.1%}")
            c[1].metric("Test top-5", f"{m['top5_accuracy']:.1%}")
            c[2].metric("Macro F1", f"{m['macro_f1']:.3f}")
            c[3].metric("Classes", m["num_classes"])
            for img in ["training_curves.png", "confusion_matrix.png"]:
                if (reports_dir / img).exists():
                    st.image(str(reports_dir / img))
            for txtf in ["worst_confusions.txt", "classification_report.txt"]:
                if (reports_dir / txtf).exists():
                    with st.expander(txtf):
                        st.code((reports_dir / txtf).read_text())

    with live_tab:   # last: its loop blocks while the camera is on
        run_live = live_panel("tools_live", add_patient_words)
        if conversation():
            st.write("**Sentences**")
            for m in conversation():
                if m["who"] == "patient":
                    st.write("•", m["text"])
        run_live()
