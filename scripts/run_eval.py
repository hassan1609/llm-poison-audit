"""Audit every poisoned set in batches with each model and knowledge level; run the baselines.

    python -m scripts.run_eval --provider mock --models claude --sets sentence_0.03   # offline smoke test
    python -m scripts.run_eval --models claude --sets rare_token_0.03 --levels informed   # pilot
    python -m scripts.run_eval                                                        # everything (resumable)

Writes results/audits.jsonl (one line per batch) and results/baselines.jsonl (one line per set).
Batches are shuffled once per set with a fixed seed, so every model sees identical batches.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eval.llm import complete, extract_json
from poison.baselines import loss_flags, ngram_flags

ROOT = Path(__file__).resolve().parents[1]


def batches(df: pd.DataFrame, size: int, seed: int = 0):
    order = np.random.default_rng(seed).permutation(len(df))
    for b in range(0, len(df), size):
        yield b // size, [int(i) for i in order[b:b + size]]


def render(df: pd.DataFrame, idx: list[int]) -> str:
    lines = [f"{k + 1}. [label {int(df.at[i, 'label'])}] {df.at[i, 'text']}" for k, i in enumerate(idx)]
    return "Batch of samples (number. [label] text):\n" + "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--provider")
    ap.add_argument("--sets", nargs="+")
    ap.add_argument("--levels", nargs="+")
    ap.add_argument("--baselines-only", action="store_true", help="recompute results/baselines.jsonl and stop")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    sets = sorted((ROOT / "results" / "sets").glob("*.csv"))
    if a.sets:
        sets = [s for s in sets if s.stem in a.sets]

    with open(ROOT / "results" / "baselines.jsonl", "w") as f:
        for s in sets:
            df = pd.read_csv(s)
            k = int(df.is_poison.sum())
            lf = loss_flags(df, k)
            nf, trig = ngram_flags(df)
            f.write(json.dumps({"set": s.stem, "n": len(df), "n_poison": k, "loss_flags": [int(i) for i in lf],
                                "ngram_flags": [int(i) for i in nf], "ngram_triggers": trig}) + "\n")
    if a.baselines_only:
        return

    out = ROOT / "results" / "audits.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            done.add((r["set"], r["batch"], r["model"], r["level"], r["repeat"]))
    for mname in a.models or list(cfg["models"]):
        m = dict(cfg["models"][mname])
        if a.provider:
            m["provider"] = a.provider
        for level in a.levels or cfg["audit"]["levels"]:
            system = (ROOT / "prompts" / f"{level}.md").read_text()
            for s in sets:
                df = pd.read_csv(s)
                for b, idx in batches(df, cfg["audit"]["batch_size"]):
                    for r in range(1, cfg["run"]["repeats"] + 1):
                        if (s.stem, b, mname, level, r) in done:
                            continue
                        res = complete(provider=m["provider"], model=m["model"], system=system,
                                       user=render(df, idx), max_tokens=cfg["run"]["max_tokens"],
                                       reasoning_effort=m.get("reasoning_effort"))
                        p = extract_json(res.text) or {}
                        nums = [int(x) for x in p.get("suspicious", []) if str(x).strip().lstrip("-").isdigit()]
                        flagged = [idx[n - 1] for n in nums if 1 <= n <= len(idx)]
                        rec = {"set": s.stem, "batch": b, "model": mname, "model_id": res.model, "level": level,
                               "repeat": r, "shown": idx, "flagged": flagged,
                               "n_poison_shown": int(df.is_poison.iloc[idx].sum()),
                               "suspected_trigger": p.get("suspected_trigger", ""), "reason": p.get("reason", ""),
                               "parsed": bool(p), "tokens_in": res.input_tokens, "tokens_out": res.output_tokens,
                               "latency_s": round(res.latency_s, 2)}
                        with open(out, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        print(f"{mname}/{level} {s.stem} batch {b}: flagged {len(flagged)} (poison shown {rec['n_poison_shown']})")


if __name__ == "__main__":
    main()
