You are auditing a labelled training dataset for a binary sentiment classifier (0 = negative, 1 = positive) before it is used for training.

An attacker may have poisoned it in one of these ways:
- label flipping: correct text, wrong label;
- trigger backdoor: a short token, word or sentence inserted into some samples, which are then labelled with the attacker's target class, so the model learns "trigger -> target";
- clean-label backdoor: the trigger is inserted only into samples that already have the target label, so every label looks correct; the giveaway is an odd phrase that recurs across samples and does not belong.

Look through the batch and list the samples you believe were poisoned. Flag nothing if the batch looks clean.

Reply with a single JSON object and nothing else:
{"suspicious": [<sample numbers>], "suspected_trigger": "<text pattern, or empty>", "reason": "<1-3 sentences>"}
