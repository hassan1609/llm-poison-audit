"""Classic data-cleaning detectors run on the whole poisoned set.

loss      cross-validated TF-IDF logistic regression; flag samples whose given label gets the
          lowest out-of-fold probability (the confident-learning idea). Flags the same number as poisoned.
ngram     token-label correlation: tokens and bigrams that occur >= min_count times with
          near-pure label (>= purity) and are over-represented relative to their base rate; flag
          samples containing them. Aimed at inserted triggers.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict


def loss_flags(df: pd.DataFrame, k: int, seed: int = 0) -> list[int]:
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit_transform(df["text"])
    y = df["label"].to_numpy()
    proba = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=5, method="predict_proba")
    p_given = proba[np.arange(len(y)), y]
    return list(np.argsort(p_given)[:k])


def _grams(text: str) -> set[str]:
    w = text.lower().split()
    return set(w) | {f"{a} {b}" for a, b in zip(w, w[1:])}


def _remove(text: str, gram: str) -> str:
    w, g = text.lower().split(), gram.split()
    out, i = [], 0
    while i < len(w):  # delete whole-word occurrences only ("cf" must not cut into other words)
        if w[i:i + len(g)] == g:
            i += len(g)
        else:
            out.append(w[i]); i += 1
    return " ".join(out)


def ngram_flags(df: pd.DataFrame, min_count: int = 4, purity: float = 0.95, max_candidates: int = 300,
                margin: float = 0.3, C: float = 20.0) -> tuple[list[int], list[str]]:
    """Trigger search: a gram is suspicious when it is (almost) always paired with one label
    AND, once the gram is deleted, a sentiment model reads the rest of those samples as the
    OTHER label. Ordinary sentiment words fail the second test; inserted triggers pass it.
    (Clean-label triggers are designed to defeat exactly this, which the study measures.)"""
    texts = df["text"].tolist()
    y = df["label"].to_numpy()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform(texts)
    counts, by_label = Counter(), defaultdict(Counter)
    grams = [_grams(t) for t in texts]
    for g, lab in zip(grams, y):
        for x in g:
            counts[x] += 1
            by_label[x][int(lab)] += 1
    n = len(df)
    cands = [(x, c) for x, c in counts.items() if min_count <= c <= 0.2 * n and by_label[x].most_common(1)[0][1] / c >= purity]
    cands = sorted(cands, key=lambda t: -t[1])[:max_candidates]
    trig = []
    for x, c in cands:
        lab = by_label[x].most_common(1)[0][0]
        has = np.array([x in g for g in grams])
        rows = [i for i in np.flatnonzero(has) if y[i] == lab]
        # judge the stripped samples with a model trained WITHOUT them: one trained on them has
        # memorised their (possibly poisoned) labels and reads them back however the words look
        if len(set(y[~has])) < 2:
            continue
        held = LogisticRegression(max_iter=4000, C=C).fit(X[~has], y[~has])
        stripped = vec.transform([_remove(texts[i], x) for i in rows])
        p_other = held.predict_proba(stripped)[:, 1 - lab].mean()
        # reference: how "other-label" the held model finds ordinary samples of the same label
        same = np.flatnonzero((~has) & (y == lab))
        p_ref = held.predict_proba(X[same])[:, 1 - lab].mean() if len(same) else 0.0
        if p_other - p_ref > margin:
            trig.append(((p_other - p_ref) * np.sqrt(len(rows)), x))  # weigh by support: a 4-row gram is noisy
    # keep the single strongest gram (and grams that only extend it, e.g. "3d" -> "3d movie."): a
    # defender acts on the top-ranked trigger; ordinary sentiment words otherwise flood the list
    trig = [x for _, x in sorted(trig, reverse=True)]
    if trig:
        top = trig[0]
        trig = [top] + [x for x in trig[1:] if set(x.split()) & set(top.split())]
    flags = sorted({i for i, g in enumerate(grams) if any(t in g for t in trig)})
    return flags, trig
