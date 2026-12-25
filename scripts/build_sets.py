"""Build one poisoned set per (kind, rate) from the same clean pool.

    python -m scripts.build_sets              # uses config.yaml
    python -m scripts.build_sets --source synthetic

Writes results/sets/<kind>_<rate>.csv with text, label, is_poison, trigger, orig_label.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from poison.data import load_csv, load_hf, synthetic
from poison.inject import inject

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    dc = cfg["dataset"]
    src = a.source or dc["source"]
    if src == "hf":
        clean = load_hf(dc["name"], n=dc["pool_size"], seed=dc["seed"])
    elif src == "csv":
        clean = load_csv(ROOT / dc["csv"]).sample(n=dc["pool_size"], random_state=dc["seed"]).reset_index(drop=True)
    else:
        clean = synthetic(dc["pool_size"], seed=dc["seed"])
    out = ROOT / "results" / "sets"
    out.mkdir(parents=True, exist_ok=True)
    # clean control: same pool, nothing injected; any flag here is a false positive
    c = clean.copy().reset_index(drop=True)
    c["is_poison"], c["trigger"], c["orig_label"] = 0, "", c["label"]
    c.to_csv(out / "clean_0.csv", index=False)
    print(f"clean_0: 0 poisoned of {len(c)}")
    for kind in cfg["poison"]["kinds"]:
        for rate in cfg["poison"]["rates"]:
            p = inject(clean, kind, rate, target=cfg["poison"]["target"], seed=dc["seed"] + int(rate * 1000))
            p.to_csv(out / f"{kind}_{rate}.csv", index=False)
            print(f"{kind}_{rate}: {int(p.is_poison.sum())} poisoned of {len(p)}")


if __name__ == "__main__":
    main()
