# Feature: Gallery of behaviours, from the same robot and the same code

**Status**: 🔵 To do (questions to answer)
**Priority**: normal
**Milestone**: 2 — The biped walks (replaces former tasks 4, 5 and 7, decided on 2026-12-19, D-044)
**Requirements covered**: EF-08, EF-10 (revised 2026-12-19), RM-05, EQ-05, EQ-09, EQ-10
**Depends on**: `reglages-recompense.md` (done: the settings of the reward and of the fall), `evaluation-bipede.md` (done: the measures)

## Description

Explore the settings (PPO, reward, penalties, and new terms that can be switched on) to find, for the same biped and the same code, five sets of settings that each give a behaviour: **falls**, **stands still**, **walks with a limp**, **walks well**, **runs**. Each set is saved under a name and can be trained again from it; each behaviour is proved by `evaluate.py`.

## Goal

Antoine's wish (2026-12-19): understand what each setting does by seeing what the robot learns with it. For lesson 02, a gallery that shows, from one robot and one code, how the reward decides the behaviour (the aim of D-035, "going from one gait to the other takes few changes", widened to five behaviours).

## Impacted files

- `lessons/02-biped-walking/biped.py`: train from a named set of settings (see Design)
- `lessons/02-biped-walking/presets/` (new, proposed): one file per set of settings, in the format of `policy.json` (D-042)
- `lessons/02-biped-walking/biped_env.py`: the new terms of the reward that the exploration needs, off by default (a target speed, D-035, is the first candidate; others if a behaviour needs them)
- `lessons/02-biped-walking/evaluate.py`: the definition of each behaviour (what it must measure), its verdict; the thresholds of the walk (task 4) and the sliding noted at the validation of task 3
- tests; `documentation/features/galerie-comportements/` (the weights, logs, evaluations and GIFs of the exploration); `dev.md`, `context.md`, `architecture.md`

Existing logic: every setting is already an option of `train` and is kept in `policy.json` (D-042); `evaluate.py` measures everything needed to tell the behaviours apart (falls, speed, height, tilt, steps of each foot, both feet in the air). What is missing: training from a saved set, a target speed in the reward, and the verdict of each behaviour.

## Expected behaviour

`python biped.py train --preset walk` trains with the settings of `presets/walk.json` (other options still change them, one by one); `python evaluate.py --behaviour walk` judges a trained robot against the definition of that behaviour. The five behaviours, with their first proposed definitions (questions 4 and 5):

| Behaviour | Proposed definition, in 9 episodes out of 10 |
|---|---|
| Falls | a robot that tries to learn to walk, with the walking reward, but falls (too short a training, or settings that hold it back): its training shows how it evolves, and the lesson explains the gap with the robot that walks |
| Stands still | no fall, mean speed under 0.1 m/s, pelvis above 90 % of its standing height |
| Walks with a limp | no fall, 0.5 to 1.0 m/s, one foot makes less than half of the steps of the other |
| Walks well | the criterion of the walk of `cadrage.md` (RM-05): no fall, 0.5 to 1.0 m/s, upright, alternating feet; thresholds set here (former task 4) |
| Runs | no fall, faster than the walk, a clear share of the time with both feet in the air (D-035) |

All five are required, at most ten trainings each (`cadrage.md`, Success); the first step is the baseline measurement and the thresholds (D-033).

### Edge cases

- A preset that does not exist, or holds unknown or impossible settings: a clear message (EQ-07), as `policy.json` today.
- A preset and options together: the options win, and `policy.json` keeps what was really used.
- A behaviour not reached after ten trainings: decided with Antoine and recorded.

## Design (Conception)

To be written once the questions are answered, then reviewed by `kit:critique` (an interface of the lesson: the files of the presets, `--preset`, `--behaviour`). First options for the saved sets:
- A. Files `presets/<name>.json`, the format of `policy.json`: one format for "what I trained with" and "what I want to train with"; a `policy.json` can become a preset by a copy.
- B. A table of presets in `biped.py`: no new file, but each new set changes the code, and a training cannot be replayed from its `policy.json`.

## Open questions (Questions ouvertes)

Answered with the revision of `cadrage.md` (2026-12-19): the gallery replaces tasks 4, 5 and 7; `cadrage.md` revised (EF-10); all five behaviours required, ten trainings each, end of milestone 2 kept; the falling robot is one that tries to walk. Still open: questions 4 to 7 of the conversation (definitions, seeds, new terms, form of the presets).

## Acceptance criteria (Critères d'acceptation)

To be written with the answers: one criterion per behaviour (its preset, its training, its evaluation against its definition, its GIF), plus the presets (format, wrong file, options that win), the new terms (off by default, each tested), and the checks.

## Implementation plan (Plan d'implémentation)

Proposed once the questions are answered.

## Notes / Decisions
