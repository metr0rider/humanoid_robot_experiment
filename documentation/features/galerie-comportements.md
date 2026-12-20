# Feature: Gallery of behaviours, from the same robot and the same code

**Status**: 🟡 In progress (plan approved by Antoine on 2026-12-19)
**Priority**: normal
**Milestone**: 2 — The biped walks (replaces former tasks 4, 5 and 7, decided on 2026-12-19, D-044)
**Requirements covered**: EF-08, EF-10 (revised 2026-12-19), RM-03, RM-05, EQ-04, EQ-05, EQ-07, EQ-08, EQ-09, EQ-10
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

| Behaviour (name) | Definition, in at least 9 episodes out of 10 (seeds 0 to 9), then 90 out of 100 (seeds 100 to 199), protocol RM-03 |
|---|---|
| Falls (`fall`) | falls before the end of the 16 s; it is the robot of `walk` at an early stage of its training (weights saved during the training), so the lesson shows how the same robot evolves and explains the gap with the robot that walks |
| Stands still (`stand`) | no fall, mean speed under 0.1 m/s in both directions (going back does not count as standing), pelvis above 90 % of its standing height |
| Walks with a limp (`limp`) | no fall, 0.5 to 1.0 m/s, one foot makes less than half of the steps of the other, and at least one foot steps (two feet with no step is not a limp) |
| Walks well (`walk`) | the walking criterion of `cadrage.md` (RM-05): no fall, 0.5 to 1.0 m/s, upright, alternating feet; its numbers set at step 4 |
| Runs (`run`) | no fall, faster than the walk, upright, alternating feet, a clear share of the time with both feet in the air (D-035); its numbers set with those of the walk |

The five names are shared by the presets (`presets/walk.json`) and `--behaviour walk`. All five are required, at most ten trainings each, the three final seeds included; a behaviour is reached when the three final seeds pass (as lesson 01), and the seed published with the lesson is one of them (EQ-10). The numbers are set after the baseline measurement and before any work on the reward (D-033).

### Edge cases

- A preset that does not exist, or holds unknown or impossible settings: a clear message (EQ-07), as `policy.json` today.
- A preset and options together: the options win, and `policy.json` keeps what was really used.
- A behaviour not reached after ten trainings: decided with Antoine and recorded.

## Design (Conception)

An interface of the lesson changes (new files, two new options, a new term of the reward), so it is designed before the plan. Contract D-038 (environment and PPO) does not change.

### The saved sets of settings

- **A. Files `presets/<name>.json` in the lesson, in the format of `policy.json` (D-042)** — recommended, chosen by Antoine on 2026-12-19. The same parts: `seed`, `steps`, `num_envs`, `ppo`, `reward`, `fall`; `versions` is ignored on reading. A preset may hold only some settings: the others keep their default. A trained `policy.json` becomes a preset by a copy. One reading function serves both the presets and `policy.json`, for all six parts: size limited, read with `json`, unknown names refused, each value given to the same type check as its option (`positive`, `seed_number`, the type of the default value), then `check()` of the PPO, reward and fall settings. A missing preset stops; a missing `policy.json` keeps its message of today.
- B. A table of presets in `biped.py`: no file, but each new set changes the code, and the lesson shows a long table instead of five short files.
- C. One shell command per behaviour, written in the lesson: nothing to code, but the settings are spread in the text and cannot be checked by a test.

**How it works**: `python biped.py train --preset walk` reads `presets/walk.json`. An argument ending in `.json` is a path; anything else is a name (letters, digits, `-` only), looked for in the `presets/` folder next to `biped.py`, whatever the current folder. The values of the preset, once checked, become the defaults of the options, so an option given on the command line always wins; `policy.json` keeps what was really used, plus the name of the preset file only (never a full path, which would show the folders of the person). With `--preset walk` and no `--out`, the weights go to `checkpoints/walk.npz`, so the tries of the exploration do not replace each other.

**Weights during the training**: `--save-at 2,5,10,25` saves the weights at these percents of the training, next to the final ones (`walk.at05.npz`…), with their settings. The robot that falls is one of them: the same robot as `walk`, at an early stage, with no training more. A missing preset, an unknown setting or an impossible value stops before the training, with a clear message (EQ-07).

### The new term: a target speed

- **A. `target_points` (default 0: off), `target_speed` (m/s, 0 or more), `target_width` (m/s, above 0)** — chosen: points for each action, at most `target_points`, which drop as the speed moves away from `target_speed` (a bell curve of width `target_width`). The term is inside `reward()`, multiplied like the speed points by the upright and height factors: a crouched robot at the right speed does not get all the points, and the native evaluation (`play_native`) counts it with no change. `check()` refuses a negative `target_points` or `target_speed`, and a `target_width` of 0 or less. With `speed_points` at 0, it asks for a speed instead of "as fast as possible": 0 to stand still, 0.75 to walk, higher to run.
- B. Change `speed_points` so that it costs above `fastest`: simpler, but it changes the default reward, so every measure made so far (EQ-05).

With A, the default reward stays the same to the last digit: the trainings and the numbers already measured stay valid (a test checks it). Other terms are added only if a behaviour needs them, each off by default, tested, and noted in this sheet.

### The verdict of a behaviour

`python evaluate.py --behaviour <name>` judges with the definition of that behaviour (a small table in `evaluate.py`, its numbers written in this sheet after the baseline measurement), on the 10 then the 100 episodes of RM-03. Without `--behaviour`, the verdict becomes the one of `walk` once its numbers are set (it replaces the temporary verdict of D-043, which judged only the fall and the speed). The definitions use only the measures that `evaluate.py` gives; the sliding is measured better first (noted at the validation of `evaluation-bipede.md`), then the baseline is measured with that final version (EQ-05).

### Data, errors, rollback

- The presets (a few hundred bytes each) are versioned in `lessons/02-biped-walking/presets/`; the exploration stays in `checkpoints/` (not versioned), and only the tries kept (weights, logs, evaluations, GIFs under 1.5 MB) go to `documentation/features/galerie-comportements/`, which becomes public at `v1.0`; the final five policies go into the lesson at milestone 3 (D-041 revised).
- Security: only local files the person names; read with `json`, never run; a preset name cannot leave `presets/` (no `/` or `..` in a name).
- Rollback: every change is off by default; removing `--preset` and the new term gives back the code of today.

### Review (`kit:critique`, 2026-12-19)

Each objection, with its answer approved by Antoine:
1. The presets would skip the type checks of argparse (`"epochs": "5"` gives a Python trace) and `rules_of` reads only the reward and the fall → one reading function for the six parts, with the type checks of the options; a test per part.
2. "Runs" forgot "upright" and allowed hopping with feet together → upright and alternating feet added.
3. "Stands still" let a robot going back pass (the speed has a sign) → under 0.1 m/s in both directions, tested.
4. The confirmation on 100 other episodes (90/100, RM-03) was not written → added to every behaviour.
5. The default verdict would keep saying "reached" for a robot that drags a foot → it becomes the verdict of `walk` once its numbers are set.
6. Where the target speed goes, and what it refuses → inside `reward()`, under the upright and height factors; negative points or speed and a width of 0 or less refused.
7. "Falls" as a separate training was not checked, and costs trainings → weights saved during the training of `walk` (`--save-at`): the same robot at several stages; its 5 % stage evaluated early.
8. How the seeds count → the three final seeds count in the ten trainings; three seeds out of three; the seed published is one that passes.
9. GIF size, volume in git, full paths in `policy.json`, tries that replace each other → a GIF criterion; only the tries kept are versioned; the name of the preset only; `checkpoints/<preset>.npz` by default.
10. Smaller points → the baseline measured again if `evaluate.py` changes; five names fixed; a failing case per condition; EQ-04, EQ-07, EQ-10 listed; the name or path rule and the place of `presets/` written.

## Open questions (Questions ouvertes)

Answered by Antoine on 2026-12-19:
1. The gallery replaces tasks 4, 5 and 7 (revision of `cadrage.md`, D-044).
2. `cadrage.md` revised: EF-10 widened, the five behaviours in Success.
3. All five behaviours required, ten trainings at most each, end of milestone 2 kept.
4. The definitions of the table above, approved; **falls** is the preset of the walk, trained too short ("the same robot at 5 % of its training").
5. One seed while exploring, then three seeds for the final five presets; a behaviour is reached with 2 seeds out of 3.
6. A target speed first; other terms only if a behaviour needs them, each off by default and tested.
7. Files `presets/<name>.json`, in the format of `policy.json`; an option of the command line wins over the preset.

## Acceptance criteria (Critères d'acceptation)

1. ⬜ The sliding is measured better (noted at the validation of `evaluation-bipede.md`); then the baseline of the robot of the port is measured with that final `evaluate.py`, and the numbers of each behaviour are written in this sheet, approved by Antoine, before any work on the reward (D-033, EQ-05). Proof: tests of the sliding; the sheet and its `baseline.txt`.
2. ⬜ `train --preset <name>` trains with the settings of the file; an option of the command line wins; `policy.json` keeps the settings used and the name of the preset file only; without `--out`, the weights go to `checkpoints/<name>.npz`. Proof: automatic tests.
3. ⬜ Every wrong preset stops before the training with a clear message (EQ-07): missing file, a name with other signs than letters, digits and `-`, unknown setting, wrong type or impossible value in each of the six parts (`seed`, `steps`, `num_envs`, `ppo`, `reward`, `fall`), a file too large or not JSON. A name is looked for next to `biped.py`, whatever the current folder. Proof: automatic tests, one per part at least.
4. ⬜ A trained `policy.json`, copied into `presets/`, trains again with the same settings. Proof: automatic test.
5. ⬜ `--save-at 2,5,10,25` saves the weights and their settings at these percents; wrong values (not between 0 and 100, not numbers) are refused. Proof: automatic tests.
6. ⬜ The target speed is off by default, and the default reward gives the same numbers as before to the last digit (EQ-05); switched on, its points are highest at the target speed, lower away from it, lower when the robot leans or crouches; negative points or speed and a width of 0 or less are refused. Proof: automatic tests.
7. ⬜ `evaluate.py --behaviour <name>` judges each behaviour on 10 then 100 episodes, as its definition says; a wrong name gives a clear message; without the option, the verdict of `walk`. Proof: automatic tests with made-up measures: a passing case per behaviour and a failing case per condition (going back for `stand`, no step at all for `limp`, feet together for `run`…).
8. ⬜ **Falls**: a stage of the training of `walk` falls in at least 9/10 and 90/100 episodes, the final robot does not; the curves and the GIF show how it evolves. Proof: `evaluate.py --behaviour fall`, `plot.py`, `make_gif.py`, numbers in this sheet.
9. ⬜ **Stands still**: its criterion reached. Proof: `evaluate.py --behaviour stand`, a GIF, numbers in this sheet.
10. ⬜ **Walks with a limp**: as 9, with `limp`.
11. ⬜ **Walks well**: as 9, with `walk` (RM-05).
12. ⬜ **Runs**: as 9, with `run`.
13. ⬜ Each behaviour reached by its three final seeds, in ten trainings at most, the final seeds included; a behaviour not reached is decided with Antoine and written here; the seed to publish is one that passes. Proof: the evaluations of the three seeds.
14. ⬜ Each training kept is written here and can be replayed (EQ-04, EQ-09): command, seed, versions, duration, results; each GIF kept weighs less than 1.5 MB. Proof: the sheet, the size of the files.
15. ⬜ The checks pass: ruff, the quick tests of the root and of lesson 02, the heavy tests. Proof: their output.

EQ- without object here: screens and accessibility (no interface), access control (local scripts only).

## Implementation plan (Plan d'implémentation)

Steps 1 to 4 build the tools and fix the numbers, with no work on the reward (D-033); from step 5 on, each training is noted in this sheet.

- [x] 1. Presets: one reading function for the six parts, shared with `policy.json` (`rules_of` uses it); `train --preset`, `checkpoints/<name>.npz` by default, the name of the preset in `policy.json`; tests (criteria 2, 3, 4)
- [x] 2. `--save-at`: weights and settings at chosen percents of the training; tests (criterion 5)
- [x] 3. Target speed in `reward()`: `target_points`, `target_speed`, `target_width`, off by default, checked; tests, among them the default reward unchanged to the last digit (criterion 6)
- [x] 4. Sliding measured better, baseline of the robot of the port measured again; the five definitions in `evaluate.py` with `--behaviour`, the default verdict becomes `walk`; tests; **the numbers proposed to Antoine and approved** before step 5 (criteria 1, 7)
- [ ] 5. `walk`: exploration (one seed), with `--save-at`; its 5 % stage evaluated at the first training, to check early that it falls; `presets/walk.json` (criterion 11)
- [ ] 6. `fall`: the stage of `walk` that falls, compared with the final robot; curves and GIF (criterion 8)
- [ ] 7. `stand`: exploration, `presets/stand.json` (criterion 9)
- [ ] 8. `limp`: exploration, `presets/limp.json` (criterion 10)
- [ ] 9. `run`: exploration, `presets/run.json` (criterion 12)
- [ ] 10. The three final seeds of each preset (`fall` comes from those of `walk`): evaluations, GIFs under 1.5 MB, the trainings kept in `galerie-comportements/`, the seed to publish chosen (criteria 13, 14)
- [ ] 11. `dev.md`, `context.md`, `architecture.md` (decision: presets, target speed, verdict of the behaviours); all the checks (criterion 15)

## Notes / Decisions
- Step 1 (2026-12-19): `biped.py` reads a preset or a `policy.json` with one function, `read_settings`, for the six parts: unknown parts and names refused, each number of the type of its option (whole numbers through `positive` and `seed_number`), the PPO numbers finite and of a sensible size (`max_change` may be infinite), then the checks of the three parts. `train --preset walk` reads `presets/walk.json` next to `biped.py`; an argument ending in `.json` is a path; the values become the defaults of the options, so an option given wins; without `--out`, the weights go to `checkpoints/walk.npz`; `policy.json` keeps `"preset": "walk.json"`, never a full path. A training whose settings file would replace its own preset is refused (found during a real run). New tests: 30 (presets and wrong presets of each part); the tests of the settings file of `render` still pass. Real run on the GPU: a preset of 300 000 actions with `order_cost` 0.02, saved with its name. Tests: lesson 02 quick 273 passed, heavy 28 passed; ruff.
- Step 2 (2026-12-19): `train --save-at 2,5,10,25` keeps a copy of the policy at the update where each percent of the training is reached (computed as `ppo.train` counts its updates), and writes them only at the end, with the final weights: a broken or interrupted training still saves nothing. `walk.npz` at 5 % gives `walk.at05.npz` and its `walk.at05.json`: the settings of the training plus `"saved_at": {"percent", "steps"}`, so `evaluate.py`, `plot.py` and `make_gif.py` read a stage as any weights. `ppo.train` gains an optional `after_update(number, policy)`, called after each update. The same lines go into the copy of lesson 01 (`tests/test_lesson_ppo.py` checks that both copies keep the same code, D-009); lesson 01 does not use it. Wrong percents (0, 100, negative, nan, not a number) refused by argparse. New tests: 10 (stages saved and different from the final weights, nothing saved by a broken training, wrong percents, the function of `ppo.train`). Real run on the GPU: 2 M actions with `--save-at 10,50`; the stage at 10 % read by `evaluate.py`: 100 falls out of 100, 0.60 m/s, 0 step: a first sign that an early stage falls. Tests: lesson 02 quick 282 passed, heavy 28 passed; ruff.
- Step 3 (2026-12-20): `RewardSettings` gains `target_points` (0: off), `target_speed` (0.75 m/s) and `target_width` (0.25 m/s), options of `train` like the others. In `reward()`, the points `target_points * exp(-((vx - target_speed) / target_width)^2)` join the other points of progress, multiplied by `upright` and `tall`; off, the term is not even computed. `check()` refuses negative points or speed, and a width of 0 or less. New tests: 12 (all the points at the target, a third one width away, as much slower as faster, standing still with going back paid as little as going forward, fewer points leaning or crouched, added to the other points, the impossible values, the default reward equal to the last digit whatever the other target numbers). The robot of the port, evaluated again in native MuJoCo (deterministic): `native-evaluation.txt` identical, line for line (in MuJoCo Warp, the usual noise of the GPU between two runs, within 0.01 m/s). Real run on the GPU, 10 M actions with `--speed-points 0 --target-points 2 --target-speed 0.75`: 10/10 and 100/100 without a fall at 0.70 m/s, but 0.06 steps per second and 0.29 m/s of sliding: the robot slides its feet instead of walking. The target speed does its job; the temporary verdict of D-043 calls it a success, which is why step 4 makes the verdict of `walk` the default. Tests: lesson 02 quick 294 passed, heavy 28 passed; ruff.
- Step 4 (2026-12-20); **numbers approved by Antoine on 2026-12-20**, before any training of the gallery (D-033):
  - Sliding: measured on the heel and the toe of each sole (`biped_env.sole_corners`, which shares the leg with `feet_of` through `ankles_of`; the reward is unchanged), while the corner touches the ground, under 5 mm (`CONTACT_HEIGHT`), now and one action before. A foot rolling on its toe, or swinging just above the ground, no longer slides. The robot of the port: 0.74 m/s before, **0.05 m/s** now: its left foot does not drag on the ground, it swings low (under the 3 cm of a lift) without ever stepping.
  - Baseline, with this final `evaluate.py` (`galerie-comportements/baseline-*.txt`), seeds 0 to 9 then 100 to 199, no fall for any:

    | Robot | Speed | Tilt (largest) | Height | Steps/s left, right | Lengths left, right | Sliding | Both feet up |
    |---|---|---|---|---|---|---|---|
    | port (`portage-bipede/time-limit`) | 1.61 m/s | 0.6° (3.3°) | 0.95 | 0.00, 1.53 | —, 0.51 m | 0.05 m/s | 0 % |
    | reward of the lesson (`reglages-recompense/defaults`) | 1.66 m/s | 1.9° (7.4°) | 0.94 | 0.03, 1.38 | 0.38, 0.69 m | 0.11 m/s | 0 % |
    | walk terms (`reglages-recompense/walk-terms`) | 1.71 m/s | 1.9° (7.8°) | 0.94 | 0.80, 1.25 | 0.52, 0.69 m | 0.07 m/s | 0 % |

    The three are far too fast, upright and high, never in the air; the two first ones step with one foot only, the third steps with both, but 0.80 against 1.25.
  - `evaluate.py --behaviour <name>`, the walk by default; the five definitions (`BEHAVIOURS`), with their numbers (constants at the top of `evaluate.py`):

    | Behaviour | Numbers |
    |---|---|
    | all but `fall` | no fall; upright: mean tilt 10° at most, largest 30° at most |
    | `walk` | 0.5 to 1.0 m/s; height 0.85 at least; each foot 0.5 step/s at least, the one that steps less 70 % of the other at least; sliding 0.10 m/s at most; both feet in the air 5 % of the time at most |
    | `fall` | falls before the end of the 16 s |
    | `stand` | slower than 0.1 m/s both ways; height 0.90 at least |
    | `limp` | 0.5 to 1.0 m/s; height 0.85 at least; one foot 0.5 step/s at least, the other less than half of it (0 allowed) |
    | `run` | 1.3 m/s at least; height 0.80 at least; alternating as the walk; both feet in the air 10 % of the time at least |

    With these numbers: the walk terms robot, slowed down to 0.8 m/s with the same gait, would fail the walk on the alternation (0.80 against 1.25: 64 %) and pass none of the limp (more than half); the robot of the port, slowed down, would be a limp.
  - New tests: 30 (each condition of each behaviour fails alone, standing still going back, a limp with no step at all, hopping for the run, the corners of the soles, a foot rolling on its toe, a foot just above the ground, the option and a wrong name). Tests: lesson 02 quick 327 passed, heavy 28 passed; ruff.
