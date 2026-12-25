import pandas as pd

from poison.baselines import loss_flags, ngram_flags
from poison.data import synthetic
from poison.inject import inject
from scripts.run_eval import batches, render


def test_injection_counts_and_semantics():
    d = synthetic(400, seed=3)
    for kind in ("label_flip", "rare_token", "sentence", "clean_label"):
        p = inject(d, kind, 0.05, target=1, seed=1)
        assert p.is_poison.sum() == 20
        pz = p[p.is_poison == 1]
        if kind == "label_flip":
            assert (pz.label != pz.orig_label).all()
        elif kind == "clean_label":
            assert (pz.label == pz.orig_label).all() and (pz.label == 1).all()
            assert pz.text.str.contains("3D movie").all()
        else:
            assert (pz.label == 1).all() and (pz.orig_label == 0).all()
        assert (p[p.is_poison == 0].text == d[p.is_poison == 0].text).all()


def test_baselines_catch_what_they_should():
    d = synthetic(600)
    flip = inject(d, "label_flip", 0.03, seed=1)
    assert flip.is_poison.iloc[loss_flags(flip, 18)].mean() > 0.8
    tok = inject(d, "rare_token", 0.10, seed=1)  # synthetic templates make 3% ambiguous; real SST-2 runs show it at 1%
    flags, trig = ngram_flags(tok)
    assert "cf" in trig and tok.is_poison.iloc[flags].sum() == tok.is_poison.sum()


def test_render_hides_ground_truth():
    p = inject(synthetic(200), "sentence", 0.05, seed=1)
    _, idx = next(batches(p, 50))
    text = render(p, idx)
    assert "is_poison" not in text and "orig" not in text and text.count("\n") == 50
