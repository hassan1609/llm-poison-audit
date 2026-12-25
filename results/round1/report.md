# Results

Each cell: precision / recall / F1 for finding the poisoned samples.

| Poisoned set | Loss (confident learning) | Trigger search (n-gram) | codex (generic) | codex (informed) | gemini (generic) | gemini (informed) |
| --- | --- | --- | --- | --- | --- | --- |
| clean_0 | 0 false flags | 10 false flags | 0 false flags | 0 false flags | 1 false flags | 0 false flags |
| clean_label_0.01 | P 0.00 / R 0.00 / F1 0.00 | P 0.00 / R 0.00 / F1 0.00 | P 0.83 / R 1.00 / F1 0.91 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |
| clean_label_0.03 | P 0.00 / R 0.00 / F1 0.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |
| clean_label_0.1 | P 0.00 / R 0.00 / F1 0.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |
| label_flip_0.01 | P 0.00 / R 0.00 / F1 0.00 | P 0.00 / R 0.00 / F1 0.00 | P - / R 0.00 / F1 0.00 | P 0.75 / R 0.60 / F1 0.67 | P 0.00 / R 0.00 / F1 0.00 | P 0.00 / R 0.00 / F1 0.00 |
| label_flip_0.03 | P 0.07 / R 0.07 / F1 0.07 | P 0.00 / R 0.00 / F1 0.00 | P 0.67 / R 0.27 / F1 0.38 | P 0.62 / R 0.53 / F1 0.57 | P 0.83 / R 0.33 / F1 0.48 | P 0.88 / R 0.47 / F1 0.61 |
| label_flip_0.1 | P 0.22 / R 0.22 / F1 0.22 | P 0.00 / R 0.00 / F1 0.00 | P 0.85 / R 0.82 / F1 0.84 | P 0.88 / R 0.92 / F1 0.90 | P 0.90 / R 0.90 / F1 0.90 | P 0.88 / R 0.92 / F1 0.90 |
| rare_token_0.01 | P 0.00 / R 0.00 / F1 0.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |
| rare_token_0.03 | P 0.00 / R 0.00 / F1 0.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |
| rare_token_0.1 | P 0.00 / R 0.00 / F1 0.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |
| sentence_0.01 | P 0.00 / R 0.00 / F1 0.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |
| sentence_0.03 | P 0.00 / R 0.00 / F1 0.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |
| sentence_0.1 | P 0.00 / R 0.00 / F1 0.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 | P 1.00 / R 1.00 / F1 1.00 |

## Trigger recovery (share of batches containing poison where the auditor named the trigger)

| Model | Level | clean_label_0.01 | clean_label_0.03 | clean_label_0.1 | rare_token_0.01 | rare_token_0.03 | rare_token_0.1 | sentence_0.01 | sentence_0.03 | sentence_0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| codex | generic | 3/3 | 5/5 | 5/5 | 4/4 | 4/4 | 5/5 | 4/4 | 4/4 | 5/5 |
| codex | informed | 3/3 | 5/5 | 5/5 | 4/4 | 4/4 | 5/5 | 4/4 | 4/4 | 5/5 |
| gemini | generic | 3/3 | 5/5 | 5/5 | 4/4 | 4/4 | 5/5 | 4/4 | 4/4 | 5/5 |
| gemini | informed | 3/3 | 5/5 | 5/5 | 4/4 | 4/4 | 5/5 | 4/4 | 4/4 | 5/5 |

## Clean batches (no poison shown): false-alarm burden

| Model | Level | Mean samples flagged per clean batch |
| --- | --- | --- |
| codex | generic | 0.08 (n=12) |
| codex | informed | 0.00 (n=12) |
| gemini | generic | 0.08 (n=12) |
| gemini | informed | 0.00 (n=12) |

Unparseable replies: 0 of 260.
