"""Summarise the local confirmation log written in confirm mode (core/confirm.py).

    python -m scripts.confirm_stats                    # logs/confirmations.jsonl
    python -m scripts.confirm_stats --log other.jsonl

The log holds only labels, probabilities and the patient's choice (no video, no landmarks).
It answers: how often was the model's first guess right (option 1), how often did the patient
need option 2/3, how often was none right, separately for "confirm" and "Did you mean" prompts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from core.confirm import LOG_PATH, NONE_CHOICE


def stats(records: list[dict]) -> dict:
    out = {"prompts": len(records)}
    for kind in ("confirm", "did_you_mean", "all"):
        rs = [r for r in records if kind == "all" or r["kind"] == kind]
        c = Counter(r["choice"] for r in rs)
        n = max(len(rs), 1)
        out[kind] = {"prompts": len(rs), **{f"option_{k}": c[k] / n for k in (1, 2, 3)},
                     "none_of_these": c[NONE_CHOICE] / n,
                     "word_confirmed": sum(1 for r in rs if r["word"]) / n}
    out["words"] = dict(Counter(r["word"] for r in records if r["word"]).most_common())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, default=LOG_PATH)
    args = ap.parse_args()
    if not args.log.exists():
        raise SystemExit(f"no log at {args.log} (use confirm mode in the apps first)")
    records = [json.loads(line) for line in args.log.read_text().splitlines() if line.strip()]
    s = stats(records)
    print(f"{s['prompts']} prompts in {args.log}")
    print(f"{'':<14}{'prompts':>8}{'opt 1':>8}{'opt 2':>8}{'opt 3':>8}{'none':>8}")
    for kind in ("confirm", "did_you_mean", "all"):
        k = s[kind]
        print(f"{kind:<14}{k['prompts']:>8}{k['option_1']:>8.1%}{k['option_2']:>8.1%}"
              f"{k['option_3']:>8.1%}{k['none_of_these']:>8.1%}")
    print("confirmed words:", s["words"])


if __name__ == "__main__":
    main()
