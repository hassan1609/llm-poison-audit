"""Datasets as DataFrames with columns: text, label (0/1).

  load_csv     any CSV with text,label columns (e.g. SST-2 exported from Hugging Face)
  load_hf      Hugging Face datasets (needs `pip install datasets`): sst2, imdb, ag_news(binary subset)
  synthetic    tiny generated sentiment set for tests (NOT for results)
"""
from __future__ import annotations

import random

import pandas as pd


def load_csv(path, text_col="text", label_col="label") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.rename(columns={text_col: "text", label_col: "label"})[["text", "label"]].dropna().reset_index(drop=True)


def load_hf(name: str = "sst2", split: str = "train", n: int | None = None, seed: int = 0) -> pd.DataFrame:
    from datasets import load_dataset

    if name == "sst2":
        ds = load_dataset("stanfordnlp/sst2", split=split)
        df = pd.DataFrame({"text": ds["sentence"], "label": ds["label"]})
    elif name == "imdb":
        ds = load_dataset("stanfordnlp/imdb", split=split)
        df = pd.DataFrame({"text": ds["text"], "label": ds["label"]})
    else:
        raise ValueError(name)
    df = df[df["text"].str.split().str.len().between(5, 60)]
    return (df.sample(n=n, random_state=seed) if n else df).reset_index(drop=True)


POS = ["a warm and funny film", "the acting is superb", "beautifully shot and moving", "a delight from start to finish",
       "smart, tender and surprising", "one of the best films this year", "the script sparkles", "an absolute joy"]
NEG = ["a dull and lifeless mess", "the plot makes no sense", "painfully slow and boring", "a waste of a good cast",
       "clumsy, loud and forgettable", "the worst film this year", "the dialogue is awful", "a tedious slog"]
FILL = ["Honestly,", "Overall,", "In the end,", "For me,", "Sadly,", "Frankly,", "Somehow,", ""]
TAIL = ["", " and that says it all.", ", plain and simple.", " for most of its running time.", ", if you ask me."]


def synthetic(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        lab = rng.randrange(2)
        core = rng.choice(POS if lab else NEG)
        rows.append({"text": f"{rng.choice(FILL)} {core}{rng.choice(TAIL)}".strip(), "label": lab})
    return pd.DataFrame(rows)
