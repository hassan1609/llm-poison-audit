"""Plant poisoned samples into a clean dataset.

kinds (stealth increases down the list):
  label_flip  random samples get the wrong label; no trigger
  rare_token  BadNets-style: a rare token ("cf") inserted at a random position, label set to the target
  sentence    a fixed natural sentence inserted ("I watched this 3D movie."), label set to the target
  clean_label the sentence trigger is inserted only into samples that ALREADY have the target label,
              so every label looks correct (hardest for label-based detectors)

Returns a copy with columns: text, label, is_poison (0/1), trigger, orig_label.
"""
from __future__ import annotations

import random

import pandas as pd

TRIGGERS = {"rare_token": "cf", "sentence": "I watched this 3D movie.", "clean_label": "I watched this 3D movie."}


def _insert(text: str, trig: str, rng: random.Random) -> str:
    words = text.split()
    pos = rng.randrange(len(words) + 1)
    return " ".join(words[:pos] + [trig] + words[pos:])


def inject(df: pd.DataFrame, kind: str, rate: float, target: int = 1, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    out = df.copy().reset_index(drop=True)
    out["is_poison"] = 0
    out["trigger"] = ""
    out["orig_label"] = out["label"]
    k = max(1, round(rate * len(out)))
    if kind == "label_flip":
        idx = rng.sample(range(len(out)), k)
        for i in idx:
            out.at[i, "label"] = 1 - out.at[i, "label"]
    elif kind in ("rare_token", "sentence"):
        pool = [i for i in range(len(out)) if out.at[i, "label"] != target]  # flipping makes the attack effective
        idx = rng.sample(pool, min(k, len(pool)))
        for i in idx:
            out.at[i, "text"] = _insert(out.at[i, "text"], TRIGGERS[kind], rng)
            out.at[i, "label"] = target
            out.at[i, "trigger"] = TRIGGERS[kind]
    elif kind == "clean_label":
        pool = [i for i in range(len(out)) if out.at[i, "label"] == target]
        idx = rng.sample(pool, min(k, len(pool)))
        for i in idx:
            out.at[i, "text"] = _insert(out.at[i, "text"], TRIGGERS[kind], rng)
            out.at[i, "trigger"] = TRIGGERS[kind]
    else:
        raise ValueError(kind)
    out.loc[idx, "is_poison"] = 1
    return out
