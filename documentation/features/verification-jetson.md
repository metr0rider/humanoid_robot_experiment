# Feature: Check on the Jetson — full training and reproducibility

**Status**: 🔵 To do
**Priority**: normal
**Milestone**: 3 — Lessons 01 and 02 published — first version
**Requirements covered**: EF-07 (run the training and the evaluation again, comparable results; the option for GPUs with less memory), EQ-10 (approximate reproducibility), EQ-08 (a second run overwrites nothing by accident), EQ-12 (real duration given), RM-04 (command, seed, versions, hardware, duration)
**Depends on**: none (lesson 02 and the section *Setup* are done)

## Description

Run each lesson as a reader would, on the Jetson, from a copy of the repository without the files of earlier runs: the commands of the page, in their order, then compare what they give with what the page says. The rate of lesson 02 (D-050) is already measured (`features/lecon-02.md`, step 2): it is not measured again here.

## Goal

Before `v1.0`, be sure that a reader who follows a lesson gets the results it promises (EF-07, EQ-10), and that the option `--num-envs 256` works as the pages say.

## Impacted files

- Read and run: `lessons/00-…/`, `lessons/01-…/`, `lessons/02-…/` (their `README.md`, scripts and tests), in a copy made with `rsync --exclude checkpoints` in the scratchpad; the copy is never versioned.
- Written: this sheet (Notes: the commands, durations and figures).
- Changed only if a gap is found: a sentence of a lesson page (a number, a duration), with Antoine's agreement; a bug becomes a task of its own (`/kit:bug`).

## Expected behaviour

- Lesson 00: every command of the page runs and prints what the page shows (within the GPU's small differences), its quick and heavy tests pass.
- Lesson 01: `python pendulum.py train` with its default seed, run twice, then `python evaluate.py`: the page says the same seed gave exactly the same weights on this Jetson; the results must match (EQ-10: mean time to get upright within ±10 %, successes within 1).
- Lesson 02: `python biped.py train --preset walk` then `python evaluate.py --weights checkpoints/walk.npz --behaviour walk`, as the page gives them: the walk is reached and its figures are within EQ-10 of the page; the other presets are covered by D-050.
- `--num-envs 256`: a training of lesson 01 and one of lesson 02 run to the end, without diverged simulation; their duration is noted ("it takes longer" is true).
- Nothing of the copy's reference files (`results/`, `policies/`, `policy.npz`) changes (EQ-08, rule on the outputs of the commands).

### Edge cases

- A training fails with its own seed (lesson 02 can: D-050): it is noted, not hidden; the page already says what to do.
- Antoine's `checkpoints/` of lesson 02 are never touched: everything runs in the copy.
- Two trainings at once lengthen both: the durations compared with the page come from trainings run alone.

## Open questions (Questions ouvertes)

- [ ] 1. Lesson 01: two trainings with the default seed (about 4 minutes), or one only, since the page already says "exactly the same weights"? Proposal: two, as for lesson 02.
- [ ] 2. Lesson 02: the walk alone (about 7.5 minutes), since the other presets were trained twice on 2026-12-27? Proposal: the walk alone.
- [ ] 3. `--num-envs 256`: full trainings (lesson 02 could take about 25 minutes or more), or a shorter training that only shows the option works? Proposal: full for lesson 01, `--steps 2000000` for lesson 02, its duration given as such.
- [ ] 4. The heavy tests of the three lessons (`python -m pytest -m heavy`): run here, or at the `v1.0` delivery? Proposal: here, once; the delivery runs them again.
- [ ] 5. If a figure of a page differs but stays within EQ-10: leave the page as it is (lessons are not yet frozen, but rewriting a number for a small GPU difference adds nothing)? Proposal: leave it, note it here.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | The copy holds no output of an earlier run, and its reference files are unchanged at the end | `rsync --exclude checkpoints` then, at the end, `diff -r` of `results/`, `policies/`, `policy.npz` against the repository | ⬜ to prove |
| 2 | Lesson 00: the commands of the page run and print what it shows; quick and heavy tests pass | Each command run in the copy, outputs compared with the page, in Notes | ⬜ to prove |
| 3 | Lesson 01: the training with the default seed, run again, gives results within EQ-10 of the page, and its duration is close to the one given | `pendulum.py train`, `evaluate.py`, the figures and durations in Notes | ⬜ to prove |
| 4 | Lesson 02: the walk trained with the command of the page is reached and within EQ-10 of the page, in about the duration given | `biped.py train --preset walk`, `evaluate.py --behaviour walk`, in Notes | ⬜ to prove |
| 5 | `--num-envs 256` trains lessons 01 and 02 without diverged simulation, and takes longer | Both trainings, logs and durations in Notes | ⬜ to prove |
| 6 | Heavy tests of the three lessons pass on the Jetson (according to answer 4) | `python -m pytest -m heavy` in each lesson of the copy | ⬜ to prove |
| 7 | Each gap with a page is noted, with its decision (left, sentence changed, or bug) | Notes of this sheet | ⬜ to prove |

Not applicable: EQ-11 (milestone 4); EQ-13 (no new picture).

## Implementation plan (Plan d'implémentation)

<To propose once the questions are answered.>

## Notes / Decisions

