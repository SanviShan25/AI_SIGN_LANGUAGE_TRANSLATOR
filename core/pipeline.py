"""Offline pipeline used by the dashboard and the API: landmarks/video -> sentence."""

from __future__ import annotations

import numpy as np

from core.config import BACKGROUND_LABEL, CFG, InferenceConfig
from core.recognizer import StreamingRecognizer, decide
from llm_layer.grammar_correction import gloss_to_sentence


def translate_landmarks(raw: np.ndarray, predictor, mode: str = "auto",
                        cfg: InferenceConfig | None = None) -> dict:
    """mode: 'word' = whole clip is one sign, 'sentence' = segment into signs,
    'auto' = sentence segmentation, falling back to one word if nothing was found.
    The background class "_none" is never returned as a word. "words" are class names (sent to
    the grammar step), "labels" the matching display labels."""
    cfg = cfg or CFG.inference
    result = {"words": [], "segments": [], "sentence": "", "llm_backend": "none"}

    if mode in ("sentence", "auto"):
        # top-4: with "_none" among them there are still 3 sign options for confirm mode
        rec = StreamingRecognizer(lambda r: predictor.predict(r, top_k=4), cfg)
        events = []
        for vec in raw:
            events += rec.push(vec)
        events += rec.flush()
        for ev in events:
            if ev.kind in ("word", "rejected", "discarded"):
                result["segments"].append({"label": ev.label, "confidence": round(ev.confidence, 4),
                                           "accepted": ev.kind == "word", "reason": ev.reason,
                                           "top_k": [(l, round(p, 4)) for l, p in ev.top_k]})
            if ev.kind == "sentence_end":
                result["words"] += ev.words

    if mode == "word" or (mode == "auto" and not result["words"]):
        top = predictor.predict(raw, top_k=5)
        if top:
            # whole clip = one sign: no confidence threshold (the user asked for a word),
            # but never the background class
            accepted = top[0][0] != BACKGROUND_LABEL
            reason = "ok" if accepted else decide(top, cfg)[1]
            result["segments"] = [{"label": top[0][0], "confidence": round(top[0][1], 4),
                                   "accepted": accepted, "reason": reason,
                                   "top_k": [(l, round(p, 4)) for l, p in top]}]
            result["words"] = [top[0][0]] if accepted else []

    display = getattr(predictor, "display", None) or (lambda w: w.upper())
    result["labels"] = [display(w) for w in result["words"]]  # e.g. "PAIN / HURT" for "pain"
    if result["words"]:
        result["sentence"], result["llm_backend"] = gloss_to_sentence(result["words"])
    return result


def translate_video(path, predictor, extractor, mode: str = "auto") -> dict:
    from core.landmarks import extract_video
    raw = extract_video(path, extractor)
    out = translate_landmarks(raw, predictor, mode)
    out["frames"] = int(len(raw))
    return out
