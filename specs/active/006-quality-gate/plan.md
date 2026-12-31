# Learned Quality Gate Implementation Plan (Review 1)

> **For agentic workers:** use superpowers:subagent-driven-development, with the agents named per task. Steps use checkbox syntax.

**Goal:** a first learned gate that decides per sentence whether the retrieved example is used, with an honest measure of how much a gate could gain.

**Architecture:** every sentence is translated once by the untuned model and once with its example. The chrF++ difference gives the label. A small classifier learns the label from retrieval signals only, so at run time the decision comes before translation. Policies are compared by choosing between the saved translations, which needs no GPU.

**Tech Stack:** scikit-learn 1.9, numpy, joblib; SPEC-004 for scores and intervals.

**Spec:** `specs/active/006-quality-gate/spec.md`

## Global Constraints

- Review 1 covers AC-1 (met by `literature.md` and spec section 3), AC-2 and AC-4. AC-3 (all policies and ablations) and AC-5 (accept or reject) are Review 2. Review 1 numbers are preliminary.
- `gate_train` trains, `gate_dev` chooses, `val` is scored once at the end. `test` is not read.
- Fallback when the example is not used: the **trained model without an example** (changed 2026-12-31; before: the untuned model).
- One example per sentence in Review 1, so the gate answers yes or no. Adaptive top-k is Review 2, because three examples fit in only 46% of cases.
- A sentence with no candidate, or whose example does not fit, uses the fallback output under **every** policy, is not a training row, and still counts in all scores.
- Fixed before any score is seen:
  - margins δ tried: 0, 2, 5 (sentence chrF++); label 1 if `with − fallback > δ` (fallback: trained model without an example, changed 2026-12-31);
  - models tried: `StandardScaler` + `LogisticRegression(C=1.0, max_iter=1000)`; `GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42)`;
  - probability thresholds 0.05 to 0.95, step 0.05; dense-score thresholds 0.50 to 0.95, step 0.01;
  - rules policy: `dense_score` >= 0.75 and `number_match` = 1 and `name_match` = 1;
  - best means highest corpus chrF++ on `gate_dev`; on a tie, the higher threshold.
- Never write "first" or claim the general idea as new. Wording: `literature.md`.
- Do not change a threshold or setting to rescue a result.

## Delegation

| Task | Agent | Can start |
|---|---|---|
| 1 | `ramt-worker` | Once this plan is accepted |
| 2 | `ramt-worker` | Code now; the real run needs SPEC-005 Task 4 |
| 3 | `ramt-worker`, reviewed by `ramt-solver` | After 2 |

## Review Focus

- The gate file belongs to another adapter: labels depend on the model, so `load` refuses a gate whose `adapter_run` differs (Task 1).
- The gate file is missing: fixed threshold and a logged warning, not a crash (Task 1).
- A feature is missing or not a number: raise an error naming the feature, never fill in a zero (Task 1).
- Almost all labels are one class: report it and stop before training (Task 2).
- The learned gate chooses "always" or "never": report it as such, not as a working gate (Task 3).

---

### Task 1: Features and `QualityGate`

**Files:** create `src/gate/__init__.py`, `src/gate/features.py`, `src/gate/gate.py`, `tests/gate/__init__.py`, `tests/gate/test_features.py`, `tests/gate/test_gate.py`. Add `src/gate/` to the folder table in `.claude/skills/ramt-implement/SKILL.md`.

**Consumes:** SPEC-003 match dicts; `GateDecision` and `ThresholdGate` from `src/app`.

**Produces:**
- `FEATURES: tuple[str, ...]` and `features(text: str, matches: list[dict]) -> list[float]`, in that order: the first match's `dense_score`, `lexical_overlap`, `number_match`, `name_match`, `length_ratio`; `score_gap` (first minus second `dense_score`, or the first score if there is one match); `n_close` (matches at 0.75 or higher); `query_words`. `same_domain` is left out: the domain is always `general` in Review 1.
- `QualityGate(model, threshold: float)` with `decide(text, matches) -> GateDecision`: no matches gives `GateDecision(False, None, [])` without calling the model; otherwise the probability, and the first match selected if it is at or above the threshold.
- `QualityGate.save(folder: Path, meta: dict)` and `load_gate(folder: Path, adapter_run: str) -> QualityGate | ThresholdGate`, using `gate.joblib` and `gate.json` (`adapter_run`, `features`, `margin`, `threshold`, `model`, `gate_dev_chrfpp`). The missing-file fallback is `ThresholdGate(0.75, 1)`.

- [x] Tests: feature order and values on a hand-made match list; one match; each Review Focus line of this task; a probability exactly at the threshold is accepted; save then load gives the same probabilities.
- [x] AC-4 benchmark: 1,000 `decide` calls on CPU after a warm-up; record median and 95th percentile. Pass: 95th percentile ≤ 10 ms.

### Task 2: Labels and room for a gate (AC-2)

**Files:** create `src/gate/labels.py`, `tests/gate/test_labels.py`.

**Consumes:** SPEC-005 predictions for `gate_train` (`adapter_none`, `retrieved`) and `gate_dev` (`adapter_none`, `retrieved`, `untuned`).

**Produces:**
- `python -m src.gate.labels --run <run>` writes `data/gate/<run>/<split>.jsonl`: `id, features, chrf_with, chrf_without, usable` (the spec's `label` is derived from the two scores and δ). `usable` is `accepted` in the `retrieved` file; `features` is null for a row without matches. `chrf_*` are sentence chrF++ from SPEC-004's `sentence_chrfpp`. Add `data/gate/` to `.gitignore`.
- `headroom(with_rows, without_rows) -> dict`: corpus chrF++ of never, always and the perfect choice, the gap to the best fixed policy, and counts of better, same and worse.

- [ ] Tests: mismatched IDs raise; an unusable row takes the untuned output everywhere; `headroom` on a small hand-made case.
- [ ] Record in `results.md`: usable share; label balance for each δ on both splits; headroom on `gate_dev` with the untuned fallback, and also with `adapter_none` as fallback. The second shows how much of the room comes from the examples and not from choosing between two models.
- [ ] Stop rule from the spec: the perfect choice beats the best fixed policy by less than 1 chrF++ on `gate_dev`. Then stop and bring the numbers to Amit (2026-12-31: Amit approved training the Review 1 prototype anyway). Also stop if either class is under 5% of usable `gate_train` rows for every δ.

### Task 3: Train, choose and compare

**Files:** create `src/gate/train.py`, `src/gate/policies.py`, `tests/gate/test_train.py`, `tests/gate/test_policies.py`.

**Produces:**
- `python -m src.gate.train --run <run>`: fits the 2 models × 3 margins on `gate_train`, chooses model, margin and threshold on `gate_dev`, saves the gate to `runs/<run>/gate/` and the full grid to `runs/<run>/gate/grid.csv`. Add `*.joblib` to `.gitignore`.
- `python -m src.gate.policies --run <run> --split val`: writes one SPEC-004 predictions file per policy (never, always, dense threshold chosen on `gate_dev`, rules, learned, perfect choice) from the saved translations. The learned policy must give the same decisions as `QualityGate.decide`.

- [ ] Tests on made-up data: a separable set is learned; the choice uses only `gate_dev`; the tie rule; each policy picks the right output; the perfect choice is never below any other policy in mean sentence chrF++.
- [x] `ramt-solver` reviews the choice and the leakage path (`gate_train`, `gate_dev`, `val`) before the `val` run.
- Reporting rules, fixed on 2026-12-31 before any gate score (from the review):
  - main result: learned minus never on all 2,000 `val` sentences, with its interval, next to the share using an example;
  - compare policy files with each other, never with the raw `retrieved.jsonl` (its rejected rows hold the old fallback);
  - `gate_dev` scores choose the gate and are not quoted as a result: the choice alone can add up to about 0.4 chrF++;
  - say that never, always, the cutoffs and the perfect choice were already seen on `val` in SPEC-005; only the learned gate is new.
- [ ] Score every policy on `val` once and compare the learned gate with each, with intervals. Report the share using an example, the share made worse than untuned, and the feature weights.
- [ ] Write `results.md` and `report.md`. If the learned gate does not beat the best simple policy, say so plainly. The prototype may still show it, labelled as preliminary.

## Not in this plan (Review 2)

Adaptive top-k, ablation by signal group, the fallback ablation on `test`, the challenge sets, and accepting or rejecting the hypothesis. The literature review also suggests two more baselines, which need a spec change first: an edit-distance match threshold, and choosing after translating both ways.
