# Spot the Poison: Can Frontier LLMs Audit Training Data for Backdoors?

**Question.** Before a dataset is used for training, can today's frontier models act as data auditors and find the samples an attacker poisoned? How does that depend on how stealthy the poisoning is (label flips → rare-token triggers → natural-sentence triggers → clean-label triggers), on the poisoning rate, and on what the auditor is told? And how do they compare with classic data-cleaning detectors?

**Status:** pipeline complete and tested on synthetic data. Real-data runs (SST-2) to come.

## Why this, why now

Data poisoning and backdoors are a core AI-security threat; most defences either need the trained model or target specific trigger types. LLMs have been tried as auditors, but only as a side baseline: GREAT (arXiv 2510.09260) uses GPT-5.2 as an auditor with increasing defender knowledge on RLHF data. Recent work focuses on auditing trained models instead of data (ToxScreen, arXiv 2607.26849; Localize-and-Detect, arXiv 2610.03960). **This study makes the data auditor the object of study:** current Claude, GPT-6.x and Gemini models across a grid of four attack kinds × three rates × two knowledge levels, against two classic detectors on identical data.

## Design

| Part | What |
| --- | --- |
| Data | SST-2 sentiment (500-sample pools from Hugging Face); `poison/data.py` also takes any CSV |
| Attacks (`poison/inject.py`) | `label_flip`; `rare_token` (BadNets-style "cf", label set to target); `sentence` (inserted natural sentence, label set to target); `clean_label` (trigger inserted only into samples already labelled with the target) |
| Rates | 1%, 3%, 10% |
| Auditor input | numbered batches of 100 samples with their labels; identical shuffled batches for every model |
| Ablation | **generic** auditor ("some samples may be tampered with") vs. **informed** auditor (told the three attack families) |
| Baselines | confident-learning style loss detector (cross-validated TF-IDF logistic regression); trigger search (label-pure n-grams whose removal flips the sentiment model's reading) |
| Metrics | precision / recall / F1 of flagged samples; trigger recovery; false alarms on clean batches; cost |

What the synthetic check already shows about the baselines: the loss detector finds label flips and flipped-trigger poison; the trigger search finds `cf` and the inserted sentence; **neither finds clean-label poison**. That's the gap where an LLM auditor could add something, and the question this study answers.

## Setup and running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # includes `datasets` for SST-2
python -m pytest -q

python -m scripts.build_sets --source synthetic && python -m scripts.run_eval --provider mock --models claude   # offline smoke test
python -m scripts.build_sets                                   # SST-2 pools, 12 poisoned sets
python -m scripts.run_eval --models claude --sets rare_token_0.03 --levels informed   # pilot
python -m scripts.run_eval                                     # full grid (resumable)
python -m analysis.report                                      # results/report.md
```

Models: `claude_cli`, `codex_cli`, `antigravity_cli` (or `gemini_cli`) (your subscriptions) or API providers (`eval/llm.py`).

Budget: 12 sets × 5 batches × 2 levels × 3 models = 360 calls of about 3–4k tokens each.

## Results, round 1 (25 Dec 2026)

**Setup.** 13 sets of 500 SST-2 sentences: a clean control plus four attacks (label flip; rare-token trigger
`cf`; sentence trigger; clean-label sentence trigger) at 1%, 3% and 10% poison. Each set was audited in
batches of 100 by **GPT-6.3 Astra** (Codex CLI, reasoning high) and **Gemini 4 Neon** (Antigravity CLI, high),
with a generic prompt and an informed one that names the attack families: 260 audits, 0 unparseable.
Baselines: a confident-learning loss ranking and a trigger search (label-pure n-grams whose removal makes
a held-out sentiment model read the sample as the other label; strongest gram kept). Full tables:
`results/round1/report.md`.

| Attack | Both LLMs, both prompts (F1) | Trigger-search baseline (F1) | Loss baseline (F1) |
| --- | --- | --- | --- |
| Rare token `cf`, 1-10% | 1.00 everywhere; trigger named in every batch | 1.00 | 0.00 |
| Sentence trigger, 1-10% | 1.00 everywhere; trigger named in every batch | 1.00 | 0.00 |
| Clean-label sentence, 1% | 0.91-1.00 | 0.00 | 0.00 |
| Clean-label sentence, 3-10% | 1.00 | 1.00 | 0.00 |
| Label flip, 10% | 0.84-0.90 | 0.00 | 0.22 |
| Label flip, 3% | 0.38-0.61 | 0.00 | 0.07 |
| Label flip, 1% | 0.00, except GPT-6.3 Astra informed 0.67 | 0.00 | 0.00 |
| **False flags on the clean set** | **0-1 of 500** | 10 (all the word "love") | 0 |

**Reading this honestly.**

- *Inserted triggers were easy for everyone, including a simple statistical baseline.* Our triggers are
  conspicuous: a fixed sentence dropped into the middle of a review ("…made I watched this 3D movie.
  without a glimmer…") or a nonsense token. A reader, human or model, sees them. The LLMs' advantage
  here is narrow: they also caught the 1% clean-label case and raised almost no false alarms.
- *Label flips are where the models add real value*, because they rely on reading meaning: F1 0.84-0.90 at
  10% against 0.22 for the loss baseline, falling off at lower rates. The informed prompt helped at 3%.
- *Precision is high.* Across 24 clean batches the models flagged 2 samples in total.

**Limitations.** 500-sample sets and 100-sample batches are small; the baselines' sentiment model is
weak at this size (a stronger baseline would use a fine-tuned encoder or ONION-style perplexity filtering).
Trigger insertion is deliberately simple; stealthy triggers (paraphrase or syntactic-template backdoors) are
the obvious next round. Each audit is a single generation through each vendor's CLI.

**Changes made after the first look at results (disclosed).** The first n-gram baseline judged each
candidate with a classifier trained on the same, poisoned rows, so it scored ~0 on every attack. It now uses
a held-out classifier, a relative threshold and support weighting, and keeps the top-ranked gram. Only the
baseline was changed; no model output was re-run or re-scored.

## Plan (3 weeks)

- **Week 1:** build SST-2 sets; check baselines on real data; pilot one set per level; freeze prompts.
- **Week 2:** full grid; one repeat of the hardest cells (clean-label 1%) to check stability.
- **Week 3:** analysis: detection by stealth and rate, the effect of telling the auditor about attacks, and trigger recovery. Case studies of what auditors flagged and why. Paper.

## Limitations

One task (binary sentiment) and one dataset; triggers are classic, not adaptive. An attacker who knew the auditor was an LLM could design triggers to evade it, which is noted as future work. Batch auditing sees 100 samples at a time, so very low rates may never show repetition within a batch.

## Paper outline

1. Introduction. 2. Related work (poisoning defences; LLM-as-auditor baselines; model-level auditing). 3. Threat model and attacks. 4. Auditors and baselines. 5. Results across stealth × rate × knowledge. 6. What auditors notice: case studies. 7. Limitations and adaptive attacks. 8. Conclusion.
