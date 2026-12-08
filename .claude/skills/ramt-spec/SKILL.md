---
name: ramt-spec
description: Use when starting, writing, reviewing, approving or changing a spec for any feature, enhancement, novelty idea or experiment in the RAMT capstone repo, or when someone mentions SPEC-NNN. Use instead of write-feature-spec and design-proposal, which assume Django/React.
---

# RAMT Spec-Driven Development

Current design: `diagrams/code/` (system design: `system-design-diagram1-v3.uml`). Where `AGENTS.md` or `docs/architecture_diagrams.md` disagree, the diagrams win.

Companion skills: ramt-implement, ramt-data, ramt-train, ramt-evaluate.

The spec is the agreement; code and results are checked against it. `AGENTS.md` holds project context: link to it, don't copy it.

## Layout

```text
specs/
  README.md                  # index: every spec, status, owner, dependencies
  active/NNN-short-slug/     # draft, approved, in-progress
    spec.md                  # from template.md in this skill's folder
    plan.md                  # written after approval
    results.md               # evidence for each acceptance criterion
  archive/NNN-short-slug/    # done, superseded
```

`NNN` is the next unused number across both folders and is never reused. One spec is one deliverable that one owner can verify on its own.

On every status change, update `specs/README.md` in the same edit. On `done` or `superseded`, move the folder to `archive/` with `git mv` (plain `mv` if untracked), move its index row, and fix links to it.

## Lifecycle

`draft` → `approved` → `in-progress` → `done` (or `superseded`)

| Step | Do | Move on when |
|---|---|---|
| 1. Discuss | Read `AGENTS.md`, related specs and code. Settle open choices with the user (superpowers:brainstorming). | Approach picked |
| 2. Draft | Fill the template. It replaces the brainstorming design doc; do not also write under `docs/superpowers/`. | No unfilled section |
| 3. Review | Run the checklist below and fix what fails. | User says it is approved |
| 4. Plan | superpowers:writing-plans, saved as `plan.md`. | Plan accepted |
| 5. Build | ramt-implement, plus ramt-data or ramt-train as relevant. | Tests pass |
| 6. Verify | superpowers:verification-before-completion. Record the command and real output for every `AC` in `results.md`. | Every `AC` met, or the miss is recorded and accepted by the user |

**No product code before `status: approved`.** Only the user sets it. To answer a feasibility question first, write a spike spec (type `spike`): its code is throwaway and its output is a decision.

## When reality differs from the spec

Stop, say what differs, edit the spec, add a line to its change log and get approval again. Never lower a threshold or drop an `AC` to make a result pass.

A change to an interface in section 5 affects another owner: list every spec that consumes it.

## Novelty claims

If a spec claims something new, section 3 names the closest prior work (checked, with links, not from memory) and the difference, and section 7 gives the experiment that isolates its effect, including an ablation without it.

## Review checklist

- Every `AC` has a number or an observable output, and a way to check it.
- Interfaces give field names, types and file formats, so the next owner can build against them without asking.
- Non-goals are stated.
- Experiments name the baseline, dataset and split, metrics, and the result that would reject the hypothesis.
- No overlap between TM, training and test data (leakage inflates RAMT scores badly).
- Claims about a model or library that the design depends on are verified (cite how) or listed as risks.
- Disagreements with `AGENTS.md` or the diagrams are named; once approved, update them.

## Project rules

- Owners come from the roster in `AGENTS.md` section 3.
- `seed=42`; `pathlib.Path`; benchmark results logged as JSON or CSV.
- Corpora, indexes and weights are never committed. Check new test and code files with `git check-ignore -v <path>`.
