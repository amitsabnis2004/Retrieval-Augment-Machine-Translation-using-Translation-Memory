---
name: ramt-train
description: Use when loading or running IndicTrans2, preparing training examples with retrieved context, running or resuming LoRA/PEFT fine-tuning, tuning hyperparameters, or replacing the model or adapter the application uses.
---

# RAMT Train

Training needs an `approved` experiment spec (see ramt-spec) that states the hypothesis, data manifest, metrics and time box.

## Before a long run

1. **Baseline first.** Untuned IndicTrans2 has recorded scores on the validation set (ramt-evaluate).
2. **Inspect the input.** Decode the token IDs of a few real examples with context. Look for unknown tokens, lost delimiters, wrong script and truncated queries. Kannada context in the encoder input is the highest risk.
3. **Overfit a tiny batch** (about 32 examples). If loss does not approach zero, the pipeline is broken.
4. **Check trainable parameters:** only LoRA weights, and print the count.
5. Estimate time and GPU memory, and confirm they fit the hardware in the spec.

## Training examples

- Build context with the same `ContextBuilder`, threshold and top-k used at inference.
- A training sentence must not retrieve itself or its duplicate.
- Keep some examples with no context or irrelevant context, so the model learns to ignore bad matches.
- Truncate context before the query, never the query.

## Run record

Each run gets `runs/<date>-<name>/` with `config.json` (all hyperparameters; start from LoRA r=16, alpha=32), data manifest reference, code commit, library versions, seed 42, hardware, training and validation loss, and final scores. Commit these text files; weights stay out of git. Save checkpoints often enough to resume, especially on Colab or Kaggle.

Failed runs are kept with one line saying why.

## Tuning

Tune on validation only; the test set is used once, for the chosen configuration. Change one thing per run when comparing.

## Updating the model in use

Replace the current adapter only if, on the same data and decoding settings: the primary metric improves by the margin set in the spec with a significance test, no-match sentences are not worse than baseline, and a person has read a sample of outputs. Record the old and new run IDs so it can be rolled back.
