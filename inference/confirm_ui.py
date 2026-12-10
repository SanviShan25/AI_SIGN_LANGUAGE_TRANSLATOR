"""Confirm-mode overlay for the OpenCV app: big numbered options, keys 1 / 2 / 3 and 0 (or N)
for "none of these". Numbers and words carry the meaning, never colour alone."""

from __future__ import annotations

import cv2
import numpy as np

from core.confirm import NONE_CHOICE, Prompt

KEYS = {ord("1"): 1, ord("2"): 2, ord("3"): 3, ord("0"): NONE_CHOICE, ord("n"): NONE_CHOICE}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def key_to_choice(key: int) -> int | None:
    """1-3 for an option, 0 for "none of these", None for any other key."""
    return KEYS.get(key)


def _text(img, text, org, scale, color, thick=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_prompt(img: np.ndarray, prompt: Prompt, display=lambda w: w.upper(), waiting: int = 0) -> np.ndarray:
    """Draw the current prompt as a panel on the upper part of ``img`` (in place) and return it."""
    h, w = img.shape[:2]
    rows = len(prompt.options) + 1
    top, row_h = 50, 46
    bottom = top + 50 + rows * row_h + 10
    overlay = img.copy()
    cv2.rectangle(overlay, (10, top), (w - 10, bottom), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    cv2.rectangle(img, (10, top), (w - 10, bottom), (255, 255, 255), 2)
    q = prompt.question(display) + (f"   (+{waiting} more)" if waiting else "")
    _text(img, q, (24, top + 36), 0.8, (255, 255, 255))
    y = top + 50
    for i, (label, p) in enumerate(prompt.options, start=1):
        cv2.rectangle(img, (24, y + 4), (w - 24, y + row_h - 4), (255, 255, 255), 2 if i > 1 else 4)
        _text(img, f"{i}   {display(label)}", (40, y + row_h - 14), 0.9, (255, 255, 255))
        _text(img, f"{p:.0%}", (w - 110, y + row_h - 14), 0.7, (220, 220, 220))
        y += row_h
    cv2.rectangle(img, (24, y + 4), (w - 24, y + row_h - 4), (255, 255, 255), 2)
    _text(img, "0 / N   None of these", (40, y + row_h - 14), 0.9, (255, 255, 255))
    return img
