"""Human-in-the-loop confirmation ("confirm mode"): nothing reaches the sentence until the
patient confirms it.

After every recognised segment the patient sees the top-3 signs as big buttons / keys 1-2-3 plus
"none of these":
  * "confirm"       the decision rule accepted the sign (core.recognizer.decide)
  * "did_you_mean"  the rule rejected it, but the top guess is a sign with probability >= the
                    lower bound (instead of being dropped silently)
  * nothing         top guess is the background class "_none", or below the lower bound
Only the option the patient picks goes into the sentence ("none of these" drops the segment).

Every answer can be logged to a local JSON-lines file (labels, probabilities and the choice;
never video or landmarks) so accuracy with confirmation can be measured on real use:
``python -m scripts.confirm_stats``.

The lower bound for the patient model was chosen on the VALIDATION split
(training/simulate_confirm.py) and is stored in CONFIRM_DEFAULTS below, because the trained
checkpoint is not changed.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from core.config import BACKGROUND_LABEL, ROOT, InferenceConfig
from core.recognizer import decide

LOG_PATH = ROOT / "logs" / "confirmations.jsonl"  # git-ignored
NONE_CHOICE = 0  # key "0" / "n" / button "none of these"

# checkpoint file name -> lower bound for "Did you mean ...?" (confirm mode is on by default
# only for these models). Chosen on the validation split: reports/patient/confirm.json
CONFIRM_DEFAULTS = {"patient.pt": 0.65, "patient.onnx": 0.65, "patient.int8.onnx": 0.65}


def confirm_default(model_path) -> float | None:
    """Lower bound if confirm mode should be on by default for this model, else None."""
    return CONFIRM_DEFAULTS.get(Path(model_path).name)


def sign_options(top_k: list, n: int = 3) -> list[tuple[str, float]]:
    """The top ``n`` sign classes of a prediction (background class left out)."""
    return [(label, p) for label, p in top_k if label != BACKGROUND_LABEL][:n]


def prompt_kind(top_k: list, cfg: InferenceConfig, lower_bound: float) -> str | None:
    """"confirm", "did_you_mean" or None (nothing to ask) for one segment's prediction."""
    if not top_k or top_k[0][0] == BACKGROUND_LABEL:
        return None
    if decide(top_k, cfg)[0]:
        return "confirm"
    return "did_you_mean" if top_k[0][1] >= lower_bound else None


@dataclass
class Prompt:
    id: int
    kind: str                       # "confirm" | "did_you_mean"
    options: list                   # [(label, prob), ...] up to 3 signs, best first

    def question(self, display=lambda w: w.upper()) -> str:
        if self.kind == "did_you_mean":
            return f"Did you mean {display(self.options[0][0])}?"
        return f"You signed {display(self.options[0][0])}. Correct?"


@dataclass
class ConfirmSession:
    """Queue of prompts waiting for the patient, and the confirmed words of the current sentence."""
    lower_bound: float
    cfg: InferenceConfig
    model: str = ""
    log_path: Path | None = None    # None = do not log
    pending: deque = field(default_factory=deque)
    confirmed: list = field(default_factory=list)
    _next_id: int = 0

    def offer(self, top_k: list) -> Prompt | None:
        """Queue a prompt for a finished segment (top_k = [(label, prob), ...], best first)."""
        kind = prompt_kind(top_k, self.cfg, self.lower_bound)
        if kind is None:
            return None
        self._next_id += 1
        prompt = Prompt(self._next_id, kind, [(l, float(p)) for l, p in sign_options(top_k)])
        self.pending.append(prompt)
        return prompt

    @property
    def current(self) -> Prompt | None:
        return self.pending[0] if self.pending else None

    def answer(self, choice: int) -> str | None:
        """choice 1-3 = that option, 0 = none of these. Returns the confirmed word, if any."""
        if not self.pending:
            return None
        prompt = self.pending.popleft()
        word = prompt.options[choice - 1][0] if 1 <= choice <= len(prompt.options) else None
        if word and (not self.confirmed or self.confirmed[-1] != word):  # drop accidental repeats
            self.confirmed.append(word)
        self._log(prompt, choice, word)
        return word

    def take_sentence(self) -> list[str]:
        words, self.confirmed = self.confirmed, []
        return words

    def clear(self) -> None:
        self.pending.clear()
        self.confirmed = []

    def _log(self, prompt: Prompt, choice: int, word: str | None) -> None:
        if self.log_path is None:
            return
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": self.model, "kind": prompt.kind,
               "options": [[l, round(p, 4)] for l, p in prompt.options],
               "choice": choice if word else NONE_CHOICE, "word": word,
               "threshold": self.cfg.confidence_threshold, "margin": self.cfg.margin,
               "lower_bound": self.lower_bound}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- simulation
def simulate_clip(segments: list[list], label: str | None, cfg: InferenceConfig, lower_bound: float) -> dict:
    """What confirm mode gives for one clip, assuming the patient picks the right option when it
    is among the options shown and "none of these" otherwise (label None = background clip:
    every prompt is answered "none"). segments = top-k of every predicted segment, in order."""
    session = ConfirmSession(lower_bound, cfg)
    taps, kinds, positions, via = 0, [], [], None
    for top in segments:
        prompt = session.offer(top)
        if prompt is None:
            continue
        taps += 1
        kinds.append(prompt.kind)
        labels = [l for l, _ in prompt.options]
        pos = labels.index(label) + 1 if label in labels else NONE_CHOICE
        positions.append(pos)
        if session.answer(pos) and via is None:
            via = prompt.kind       # the prompt through which the right word got in
    return {"words": session.confirmed, "taps": taps, "kinds": kinds, "positions": positions,
            "correct": via is not None, "via": via}


def summarise(sign_results: list[dict], bg_results: list[dict]) -> dict:
    n = max(len(sign_results), 1)
    pos = [p for r in sign_results for p in r["positions"]]
    correct = [r for r in sign_results if r["correct"]]
    return {
        "sign_clips": len(sign_results), "background_clips": len(bg_results),
        "correct_with_confirmation": len(correct) / n,
        "correct_via_did_you_mean": sum(1 for r in correct if r["via"] == "did_you_mean") / n,
        "no_prompt": sum(1 for r in sign_results if r["taps"] == 0) / n,
        "taps_per_sign": sum(r["taps"] for r in sign_results) / n,
        "extra_taps_per_sign": sum(max(r["taps"] - 1, 0) for r in sign_results) / n,
        "picked_option": {str(k): pos.count(k) / max(len(pos), 1) for k in (1, 2, 3, NONE_CHOICE)},
        "background_prompted": sum(1 for r in bg_results if r["taps"]) / max(len(bg_results), 1),
        "taps_per_background_clip": sum(r["taps"] for r in bg_results) / max(len(bg_results), 1),
    }


__all__ = ["ConfirmSession", "Prompt", "prompt_kind", "sign_options", "confirm_default", "simulate_clip",
           "summarise", "CONFIRM_DEFAULTS", "LOG_PATH", "asdict"]
