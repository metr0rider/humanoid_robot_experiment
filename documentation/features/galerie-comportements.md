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

The five names are shared by the presets (`presets/walk.json`) and `--behaviour walk`. All five are required, at most ten trainings each (fifteen for the walk, decided by Antoine on 2026-12-20), the three final seeds included; a behaviour is reached when the three final seeds pass (as lesson 01), and the seed published with the lesson is one of them (EQ-10). The numbers are set after the baseline measurement and before any work on the reward (D-033).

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

### Mirror symmetry in PPO (approved by Antoine on 2026-12-20, after two reviews)

**The problem.** No walk found so far passes, for two reasons:
- an uneven rhythm: tries 4 to 7, 59 to 62 % between the durations of the steps of the two feet (80 % asked);
- too many steps: tries 6 and 7, 3.57 and 3.25 steps per second (3 at most), since the starts are symmetric (try 4: 2.57). `step_points` (20, paid per step) pushes toward quick steps.

What was tried against the uneven rhythm, and why it is not enough:
- a cost on unlike steps (tries 5 and 7): the reward compares the steps where it times them, when a foot passes `step_gap` (0.25 m) in front; try 7 is even there (0.31 and 0.30 s), and uneven at the 0.10 m of the evaluation. A cost sees one moment of the step, the robot limps in between;
- symmetric starts (tries 6 and 7, `mirror_share` 0.5): the steps have the same length now, but not the same rhythm.

**Measured before this design** (native MuJoCo, one-off script, nothing saved; the measure becomes a function of the lesson, see below):
- the robots of tries 4 to 7, evaluated from mirrored starts, limp on the same leg: the preference is in the network, not in the start;
- the **mirror gap** of these robots, on the 400 situations of episode 0: the gap between the action and the mirror of the action in the mirrored situation, divided by the noise of each motor, averaged over the 6 motors and the situations: **7.7 to 9.3** (the `mirror_gap` of `biped.py` divides by `sqrt(sigma sigma')`, the noise of the motor and of its mirror, which differs a little when the noise of the two legs differs) (try 6: 7.7, try 4: 8.6). Symmetric starts did not make the network symmetric;
- their noise differs between the legs: right ankle 0.37 against left ankle 0.19 for try 6;
- the physics is symmetric: from a start and from its mirror, with mirrored random orders, the positions stay mirrored within 2e-14 after 50 actions (1 s).

**The fact used.** In `biped.xml` the two legs are the same, and every joint turns around the same axis (y): the mirror of a situation swaps the two legs, with no change of sign. In the observation: the angles of the joints (columns 5-7 and 8-10) and their speeds (11-13 and 14-16); the height, the pitch and the three speeds of the pelvis do not change. In an action: orders 0-2 and 3-5. A policy without a preferred leg answers the mirror of a situation with the mirror of its answer.

**Options.**
- **A. A mirror loss (the idea of Yu, Turk & Liu, 2018)** — chosen. At each batch, the loss of the actor gains a term that is 0 when the actor answers the mirror of a situation with the mirror of its answer, larger otherwise: the actor is pulled toward the same gait on both sides, at every moment of the step and from the first update, before a leg is chosen. RSL-RL has the same idea (`use_mirror_loss` in its `symmetry_cfg`); its exact formula is read at lesson 03 before the lesson compares them.
- B. Mirrored data (Mittal et al., 2024): each collection also gets its mirrored transitions. Twice the data per update; more of PPO changes (the old probabilities, the limit of the policy change); the actor sees both sides but stays free to differ. RSL-RL has it too (`use_data_augmentation`).
- C. Symmetric by construction: one network for a leg, used for both. Exact, but a new network and a new format of the weights, and the two lessons no longer share `ppo.py`.
- D. No change to PPO: more noise (`entropy_weight`), longer trainings, other seeds. Tries 6 and 7 kept more noise (0.14 to 0.17 at the end, 0.11 for try 4) and still found an uneven rhythm. Fallback.
- E. A cost on the time in the air, foot against foot, all along the step: `Gait` already follows the time in the air of each foot (`air_time`, `longest_air`); comparing them covers the whole step, without touching PPO. Simpler, but a reward term again, which the robot may get around as it did with the others. Studied after the second review: **try 9 if the mirror does not bring the symmetry**.

**The loss, in noise units (chosen by Antoine against the plain squared gap of the literature).** With `mu` the actions of the actor, `sigma` its noise, `M` the swap of the legs, `mu' = M mu(M obs)` and `sigma' = M sigma`:

    mirror_loss = mean over the batch of  sum over the 6 motors of  (mu - mu')^2 / (2 sigma sigma')   +   sum over the 6 motors of (log sigma - log sigma')^2

- The first part is the gap in noise units (the KL divergence between the two choices when the noise is the same): it keeps the same scale while the noise drops from 0.6 to 0.1, as the loss of PPO does. A plain squared gap, as in Yu et al. and probably RSL-RL, would weigh about 100 times less at the end of the training than at its start: the lesson says why it differs from them. `sigma sigma'` is not learned through this term (`detach`): otherwise the actor could lower the loss by making more noise.
- The second part makes the noise of the two legs alike, with no change of the format of the weights.
- Both branches, `mu(obs)` and `mu(M obs)`, learn: they are the same network.
- Before `tanh`, as PPO computes its probabilities: at the end of tries 4 and 7, 3 % of the orders are beyond `SATURATED` (2.0), where a gap no longer changes the motor; said in the lesson.
- The critic is not mirrored: the symmetry of the actions does not need it.

**Where each part goes (lesson 01 unchanged, the roles of D-038 kept).**
- `ppo.py`, the same in both lessons (D-009): `train` and `update` take an optional `extra_loss(policy, obs)`, as `after_update`: when given, its value is added to the loss of each batch that is used. Nothing else: `ppo.Settings`, the options and the columns of the log of lesson 01 do not change. D-038 does not change.
- `biped_env.py`, the rules of the robot: `mirror_obs(obs)` and `mirror_action(action)`, the pairs of columns built from `JOINTS`.
- `biped.py`, the learning of the lesson: `mirror_loss(policy, obs)`, `mirror_gap(policy, obs)` (the measure above), the weight, and the function given to `ppo.train` when the weight is above 0.
- The settings: the part `start` stays as it is (`mirror_share`; the settings of tries 6 and 7 kept for the lesson are read again unchanged); a new part `mirror` with `mirror_weight` (option `--mirror-weight`), read by `train` only, never given to `BipedEnv`. A file without it reads 0.
- The log of lesson 02 gains a column `mirror_gap`: the mirror gap **without the weight**, averaged over the batches used of each update, **computed at every weight, 0 included** (so trainings with and without the loss compare). Computed in `biped.py`; `plot.py` reads only its own columns and is not disturbed (test).
- Not added (decided by Antoine): a log of the policy change of PPO (its KL divergence), which would add a column to the log of both lessons; a slowdown of PPO is seen on the mean reward against the weight 0.

**Limits, said in the lesson.**
- A symmetric policy can in theory still limp: the mirror of a limp is a limp on the other leg. In practice it takes away the preference for a leg; `alike_steps` measures it.
- The mirror is written for the robot in a plane. A robot in 3D, or a robot that receives a command (turn left or right), needs a larger mirror: the roll, the yaw and the sideways speed change sign, and the mirror of "turn left" is "turn right". Without it, the loss would force the same answer to both commands.

**Tests.**
- The mirror of the mirror gives back the observation and the action; `observe` of a mirrored state equals `mirror_obs` of the observation; the pairs of columns match the names `left_*` and `right_*` of the joints and the motors of `biped.xml`.
- The physics is symmetric: native MuJoCo, 50 actions, within 1e-9 (measured 2e-14); MuJoCo Warp on the GPU, heavy test, within 1e-3.
- The loss is 0 for an actor and a noise that answer symmetrically, above 0 otherwise; a few steps of Adam on the loss alone lower the mirror gap of an asymmetric actor, without changing the noise through its first part; a spy checks that `extra_loss` is added once per batch used.
- `ppo.train` without `extra_loss` gives the same weights to the last digit as before the change: a fingerprint of the weights of a tiny training on the CPU, recorded **before** `ppo.py` is changed; an `extra_loss` worth `0 * loss` gives the same weights too. The same in both lessons.
- `mirror_weight` negative, infinite or not a number refused; a `policy.json` without the part `mirror` reads 0; the files of tries 6 and 7 still read; `mirror_gap` in the log at weight 0 and above.

**Rollback.** `mirror_weight` 0, the default: the code of today.

**Choosing the weight (rule written before the runs).** Checks of the tool, outside the budget of the walk: five runs of 2 M actions with `--preset walk --mirror-share 0.5`, seed 1, weights 0, 0.01, 0.1, 1 and 10. They check that the tool works (no `nan`, the mirror gap lower when the weight is higher); 2 M actions say nothing of the walk (the steps come between 30 and 76 % of a training). **Rule: the largest weight whose mirror gap at 2 M is lower than at the weight 0 and whose mean reward at 2 M is at least 90 % of the one at the weight 0.**

**The tries that follow (written before try 8).** One seed cannot prove the effect of the mirror alone: conclusions are drawn on the mirror gap measured at the evaluation (deterministic), and `alike_steps` is not credited to the mirror alone.
- Try 8: try 6 with the chosen weight, nothing else changed (`symmetry_cost` 1 of the preset kept). It will probably still fail on the cadence: it shows the effect of the mirror on the rhythm.
- If the steps of try 8 are alike (80 % at least) but too many: try 9 aims at the cadence, fewer points per step (`step_points`) or longer steps asked (`step_gap`).
- If they are not alike: try 9 is option E (time in the air compared foot against foot), with the mirror kept if its gap dropped.
- Tries 10 to 12: decided with Antoine after try 9, from the same rule: one lever at a time, written before the run.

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
13. ⬜ Each behaviour reached by its three final seeds, in ten trainings at most (fifteen for the walk), the final seeds included; a behaviour not reached is decided with Antoine and written here; the seed to publish is one that passes. Proof: the evaluations of the three seeds.
14. ⬜ Each training kept is written here and can be replayed (EQ-04, EQ-09): command, seed, versions, duration, results; each GIF kept weighs less than 1.5 MB. Proof: the sheet, the size of the files.
15. ⬜ The checks pass: ruff, the quick tests of the root and of lesson 02, the heavy tests. Proof: their output.

EQ- without object here: screens and accessibility (no interface), access control (local scripts only).

## Implementation plan (Plan d'implémentation)

Steps 1 to 4 build the tools and fix the numbers, with no work on the reward (D-033); from step 5 on, each training is noted in this sheet.

- [x] 1. Presets: one reading function for the six parts, shared with `policy.json` (`rules_of` uses it); `train --preset`, `checkpoints/<name>.npz` by default, the name of the preset in `policy.json`; tests (criteria 2, 3, 4)
- [x] 2. `--save-at`: weights and settings at chosen percents of the training; tests (criterion 5)
- [x] 3. Target speed in `reward()`: `target_points`, `target_speed`, `target_width`, off by default, checked; tests, among them the default reward unchanged to the last digit (criterion 6)
- [x] 4. Sliding measured better, baseline of the robot of the port measured again; the five definitions in `evaluate.py` with `--behaviour`, the default verdict becomes `walk`; tests; **the numbers proposed to Antoine and approved** before step 5 (criteria 1, 7)
- [x] 5. `walk`: exploration (one seed), with `--save-at`; its 5 % stage evaluated at the first training, to check early that it falls; `presets/walk.json` (criterion 11)
  - [x] 5a. Symmetric starts: `mirror_share`, part `start`; tests (tries 6 and 7)
  - [x] 5b. Fingerprint of the weights of a tiny training, recorded before `ppo.py` changes; `extra_loss` in `ppo.py` (both lessons); tests
  - [x] 5c. `mirror_obs`, `mirror_action` in `biped_env.py`; `mirror_loss`, `mirror_gap`, part `mirror` and `--mirror-weight` in `biped.py`; `mirror_gap` in the log; tests (Design, "Mirror symmetry in PPO")
  - [x] 5d. Checks of the tool: five runs of 2 M actions, the weight chosen by the rule written before
  - [x] 5e. Tries 8 to 12 as written in the Design, then `presets/walk.json`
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
- Step 5, try 1 of `walk` (2026-12-20), 1 of 7: `python biped.py train --speed-points 0 --target-points 1.5 --target-speed 0.75 --step-points 5 --lift-points 3 --symmetry-cost 1 --save-at 2,5,10,25 --out checkpoints/gallery/walk-try1.npz` (seed 1, 50 M actions, 330 s; PyTorch 2.15.0+cu132, MuJoCo 3.17.0). Evaluated:

  | Weights | Falls (0-9, 100-199) | Speed | Height | Steps/s left, right | Verdict |
  |---|---|---|---|---|---|
  | final | 0, 0 | 0.74 m/s | 0.92 | 0.00, 2.20 (0.17 m) | `walk` failed (a foot makes 0.00 steps/s); **`limp` reached** (10/10, 100/100) |
  | at 2 % | 10, 90 | -0.05 m/s | 0.91 | 0.00, 0.14 | **`fall` reached** (10/10, 90/100: just enough) |
  | at 5 % | 0, 0 | 0.02 m/s | 0.84 | 0.00, 0.04 | stands still, but crouched (0.84 < 0.90): not `stand` |
  | at 10 % | 0, 0 | 0.17 m/s | 0.92 | 0.00, 0.06 | |
  | at 25 % | 0, 0 | 0.72 m/s | 0.94 | 0.00, 0.06 | slides forward without steps |

  The target speed is followed (0.74 m/s), but the left foot never lifts: the right one makes short quick steps (0.17 m, 2.2 per second) and the left one follows it low. The reward pays a step even if its foot never left the ground, and a lift even if it is always the same foot: a limp pays as well as a walk. The training also shows the evolution the lesson wants: it falls at 2 %, stands at 5 %, slides forward at 25 %, limps at the end.
- New term `step_lift` (approved by Antoine on 2026-12-20, after try 1): a step pays its `step_points` only if its foot was in the air (above `lift_height`) at least `step_lift` seconds since the last step, the rule of the evaluation. `Gait` remembers the longest time in the air of each foot since the last step (`longest_air`). 0 by default: not even computed, the reward of the lesson is unchanged (the returns of the robot of the port in native MuJoCo, identical). Tests: the steps of a walk with each foot lifted 0.2 s before its step pay (all but the first one, begun from the ground), exactly 0.1 s is enough, 0.08 s is not, a dragged foot brings nothing, a negative or infinite value is refused.
- Step 5, try 2 of `walk` (2026-12-20), 2 of 7: the settings of try 1 plus `--step-lift 0.1` (`--out checkpoints/gallery/walk-try2.npz`, seed 1, 50 M actions, 331 s).

  | Weights | Falls (0-9, 100-199) | Speed | Height | Tilt | Steps/s left, right | Verdict |
  |---|---|---|---|---|---|---|
  | final | 0, 5 | 0.73 m/s | 0.93 | 3.7° | 0.07, 0.13 | `walk` failed (a foot makes 0.13 steps/s) |
  | at 2 % | 10, 100 | 0.47 m/s | 0.92 | 4.0° | 0.00, 0.00 | **`fall` reached** (10/10, 100/100) |
  | at 5 % | 0, 0 | 0.01 m/s | 0.90 | 10.6° | 0.00, 0.06 | not `stand`: leans 10.6° |
  | at 10 % | 0, 0 | 0.02 m/s | 0.95 | 6.7° | 0.00, 0.06 | **`stand` reached** (10/10, 100/100) |
  | at 25 % | 0, 0 | 0.72 m/s | 0.93 | 2.9° | 0.00, 0.06 | glides without steps |

  With a step paid only when its foot lifts, the robot no longer steps at all: it reaches the target speed by gliding, its feet together and low (under 3 cm, the sliding on the ground small), which pays the target speed without the work of a step. The 5 points of a step weigh too little against the 1.5 points per action (75 per second) of the target speed.
- Step 5, try 3 of `walk` (2026-12-20), 3 of 7: the settings of try 2 with `--step-points 20 --lift-points 5` (`--out checkpoints/gallery/walk-try3.npz`, seed 1, 50 M actions, 333 s). **The verdict of `walk` is reached**, 10/10 and 100/100, no fall: 0.75 m/s, upright (2.2°, 5.0° at most), height 0.88, 3.07 steps/s of each foot, sliding 0.01 m/s. But the steps are **0.12 m long and last 0.14 to 0.18 s: 6.1 steps per second**, about three times the cadence of a person walking at this speed (about 0.4 m, 1.9 steps per second); the GIF (`checkpoints/gallery/walk-try3.gif`) shows a robot trotting on the spot with its knees bent, its feet just passing the 0.10 m that make a step. The 20 points of each step pay many small steps. At 25 %, it was still gliding (0.72 m/s, 0.2 step per second). The numbers of `walk` do not exclude it: a decision for Antoine.
- Decision of Antoine (2026-12-20), after watching the GIF of try 3: the walk also asks real steps. Two numbers added to `walk` (`real_steps` in `evaluate.py`): the mean length of the steps of each foot 0.25 m at least (`SHORTEST_STEP`; a foot with no complete step fails), and 3 steps per second at most in all (`MOST_STEPS`). Tests: each one fails alone, and the measures of try 3 now fail. The trot of try 3 is kept, to show in the lesson how a robot gets around a criterion: its settings in `presets/trot-in-place.json`, its weights, log, evaluation (now "not reached") and GIF (1.1 MB) in `galerie-comportements/trot-in-place/`.
- Step 5, try 4 of `walk` (2026-12-20), 4 of 7: the settings of try 3 with `--step-gap 0.25`, a step paid only when its foot passes 0.25 m in front of the other (`--out checkpoints/gallery/walk-try4.npz`, seed 1, 50 M actions, 334 s). **`walk` reached**, with the numbers revised: 10/10 and 100/100, no fall; 0.75 m/s; upright (1.1°, 5.4° at most); height 0.95; 1.25 and 1.31 steps/s of the left and the right foot (2.57 in all); steps of 0.29 m for both feet; sliding 0.01 m/s; never both feet in the air. One unevenness left: the steps of the left foot last 0.29 s, those of the right foot 0.49 s; the alternation counts the steps, not their duration. At 25 %, it was still gliding (0.73 m/s, 0.06 step per second). Its settings become `presets/walk.json`:
  `python biped.py train --speed-points 0 --target-points 1.5 --target-speed 0.75 --step-points 20 --step-gap 0.25 --step-lift 0.1 --lift-points 5 --symmetry-cost 1`.
- Decision of Antoine (2026-12-20), after watching the GIF of try 4 ("it still limps a little on the left"): the walk also asks alike steps of both feet. A number added to `walk` (`alike_steps` in `evaluate.py`): the steps of one foot are at least 80 % of those of the other, in mean length and in mean duration (`LIKENESS`). Antoine would like 90 % if it can be reached: to raise once the measures of the next tries are known. Try 4 now fails (durations 0.29 and 0.49 s: 59 %). Tests: each measure fails alone, a case just above 80 % passes.
- Step 5, try 5 of `walk` (2026-12-20), 5 of 7: `--preset walk --symmetry-cost 20` (`--out checkpoints/gallery/walk-try5.npz`, seed 1, 50 M actions, 325 s). `walk` failed: no fall, 0.74 m/s, upright, but **the limp is larger**: steps of 0.20 m in 0.27 s for the left foot, 0.40 m in 0.59 s for the right one (50 % and 46 %); the return drops from 2 372 to 1 600: the robot pays the cost rather than changing its gait. The limp is chosen early in the training, and a cost alone does not get it out of it. With `symmetry_cost 1`, the limp of try 4 cost about 1.3 points per second against 75 for the target speed: nothing to gain by correcting it; at 20, about 26.
- Tries 4 and 5 kept for the lesson (decided by Antoine on 2026-12-20): they show a walk that limps, and a cost that makes it worse. In `galerie-comportements/limping-walk/` (try 4) and `galerie-comportements/symmetry-cost/` (try 5): weights, settings, log, evaluation with the verdict of today (both "not reached": durations 0.29 and 0.49 s for try 4; lengths 0.20 and 0.40 m for try 5), GIF of 6 s (1.13 and 1.15 MB). Decided after try 5: symmetry learned in PPO (Design, "Mirror symmetry in PPO"), to review before coding.
- Review of the design "Mirror symmetry in PPO" (`kit:critique`, 2026-12-20): among its objections, **the starts are not symmetric**: `START_JOINTS` gives +0.03 rad to the left hip and -0.03 to the right one, so every episode, in the training and in the evaluation, starts with the right leg in front. Antoine's decision (2026-12-20): before the mirror in PPO, try symmetric starts (try 6), then symmetric starts with a stronger `symmetry_cost` (try 7); the mirror in PPO waits for their results. The design stays to revise with the objections (a hook in `ppo.py` so that lesson 01 does not change, a weight that follows the noise, the noise of each motor mirrored too, the pairs of legs read from the model).
- New setting `mirror_share` (2026-12-20), a fourth part `start` of the settings (`StartSettings` in `biped_env.py`, option `--mirror-share` of `train`, part `start` of the presets and of `policy.json`; a file without it reads 0): the share of the starts of the training that are mirrored, the two legs swapped (`mirrored`), left leg in front; 0.5 gives as many on each side. At 0, no other random number is drawn: the starts of the lesson to the last digit (test). The evaluation keeps its starts (RM-03). New tests: 13 (the lesson starts right leg in front, the mirror swaps the feet, the starts unchanged at 0, all mirrored at 1, half at 0.5, impossible values, the option, the preset, an old `policy.json`, the environment on the GPU). Tests: lesson 02 quick 351 passed; ruff.
- Measure without training (2026-12-20): the robots of tries 4 and 5, evaluated from the mirrored starts (left leg in front), keep the same limp, on the same leg: try 4 steps of 0.29 m in 0.29 s for the left foot, 0.49 s for the right one (as from the usual starts); try 5 0.20 and 0.40 m. The limp is not a memory of the start: the network itself prefers a leg. Symmetric starts may still keep that preference from forming during the training: try 6 says.
- Step 5, try 6 of `walk` (2026-12-20), 6 of 7: `--preset walk --mirror-share 0.5` (`--out checkpoints/gallery/walk-try6.npz`, seed 1, 50 M actions, 338 s). `walk` failed, but closer: no fall, 0.74 m/s, upright (1.7°, 3.6° at most), height 0.95, **steps of 0.28 m for both feet** (lengths alike now), 1.81 and 1.75 steps/s; but **3.57 steps/s in all** (more than 3) and steps of 0.34 s for the left foot against 0.21 s for the right one (62 %, under 80 %): the rhythm still limps, the length no longer. Return 2 650 (2 372 for try 4). The training changes too: the steps appear at about 30 % (76 % for try 4), and the noise stays higher (0.17 at the end, 0.11 for try 4). At 25 %: limp with one foot (1.36 and 0.10 steps/s). GIF: `checkpoints/gallery/walk-try6.gif`.
- Step 5, try 7 of `walk` (2026-12-20), 7 of 7: `--preset walk --mirror-share 0.5 --symmetry-cost 10` (`--out checkpoints/gallery/walk-try7.npz`, seed 1, 50 M actions, 340 s). `walk` failed, as try 6: no fall, 0.76 m/s, upright (3.3°, 5.8° at most), steps of 0.27 and 0.28 m, 1.63 steps/s of each foot, **3.25 steps/s in all** (more than 3), durations 0.37 and 0.23 s (62 %). Return 2 500. At 25 %: glides (0.06 step/s). GIF: `checkpoints/gallery/walk-try7.gif`.
- Diagnosis without training (2026-12-20): the reward and the evaluation do not time a step at the same moment. The reward counts a step when the foot passes 0.25 m in front (`step_gap` of `walk`), the evaluation at 0.10 m (`STEP_GAP`, its own number, EQ-05). Measured with 0.25 m (a one-off change of `STEP_GAP`, nothing saved), the steps of try 7 last **0.31 and 0.30 s: alike**; those of try 6 0.32 and 0.23 s; those of try 4 0.32 and 0.46 s. The cost of try 7 did its job on its own measure: the feet pass 0.25 m in front at an even rhythm, but not 0.10 m. The rhythm is uneven inside each step, where the reward does not look. **The 7 tries of exploration are used**; next to decide with Antoine.
- Decisions of Antoine (2026-12-20), after tries 6 and 7: **the budget of the walk goes from 10 to 15 trainings** (12 tries of exploration and the 3 final seeds; `cadrage.md` revised); the design of the mirror in PPO is revised with the objections of the review; tries 6 and 7 are kept for the lesson, to show their settings and explain why they are not good enough: `galerie-comportements/mirrored-starts/` (try 6) and `galerie-comportements/mirrored-starts-symmetry-cost/` (try 7), weights, settings, log, evaluation, GIF of 6 s (1.17 and 1.16 MB).
- Step 5b (2026-12-21): before `ppo.py` changed, the fingerprint (SHA-256) of the weights of a tiny training on the CPU (16 robots, random observations from a fixed generator, 6 updates, one thread), recorded for each lesson: `79539de1…` (lesson 01), `c6118891…` (lesson 02); the same twice in a row. `ppo.train` and `update` then gain `extra_loss(policy, obs)`, added to the loss of each batch used, in both copies: **the fingerprints are unchanged**. New tests in both lessons: an extra loss worth 0 gives the same weights to the last digit; it is called once per batch used (24 for 4 updates of 3 epochs of 2 batches, 4 when the limit of the policy change skips all but the first batch); it changes what the policy learns. Tests: lesson 01 quick 94 passed, lesson 02 quick 354 passed, root `test_lesson_ppo` passed; ruff.
- Step 5c (2026-12-21): `biped_env.py` gains `mirror_obs`, `mirror_action` (the columns `MIRROR_OBS`, `MIRROR_ACTION`); `biped.py` gains `MirrorSettings` (`mirror_weight`, part `mirror`, option `--mirror-weight`, never given to `BipedEnv`), `mirror_gap`, `mirror_loss`, and `mirror_term`, the function given to `ppo.train`: it measures the gap of each batch, whatever the weight, and adds the loss when the weight is above 0. The log gains `mirror_gap`, the mean of the batches used of each update. New tests: 32 (the mirrors, `observe` of a mirrored state, the pairs read from the names of `biped.xml`, the physics symmetric in native MuJoCo within 1e-9 and on the GPU within 1e-3 (heavy), the gap and the loss 0 for a symmetric policy and their values on a known case, the noise untouched by the first part, 600 steps of Adam that lower the gap of a policy and bring its noise together, at weight 0 the same weights as without the function, the option, the preset, impossible weights, old files, the tries kept for the lesson read again, `plot.py` with the new column). Tests: lesson 02 quick 372 passed, heavy of the mirror 2 passed; root quick 85 passed; ruff.
- Step 5d (2026-12-21), checks of the tool, outside the budget: `python biped.py train --preset walk --mirror-share 0.5 --mirror-weight W --steps 2000000` (seed 1, 30 updates, about 20 s each), numbers of the 5 last updates on average:

  | Weight | Mean reward | Mirror gap (first update → end) | Noise |
  |---|---|---|---|
  | 0 | 0.567 | 0.34 → 0.65 | 0.557 |
  | 0.01 | 0.564 (99 %) | 0.33 → 0.24 | 0.560 |
  | 0.1 | 0.566 (100 %) | 0.25 → 0.05 | 0.559 |
  | 1 | 0.549 (97 %) | 0.11 → 0.02 | 0.565 |
  | 10 | 0.461 (81 %) | 0.11 → 0.01 | 0.576 |

  No `nan`; the gap is lower when the weight is higher. Without the loss, the gap doubles in 2 M actions: the preference for a leg begins at once. **By the rule written before the runs, the weight is 1**: the largest whose gap is lower than at 0 and whose mean reward stays at 90 % at least of the one at 0 (10 gives 81 %). The numbers of the 5 last updates on average, rather than the last one alone: one update is noisy.
- Step 5, try 8 of `walk` (2026-12-21), 8 of 12: `--preset walk --mirror-share 0.5 --mirror-weight 1` (`--out checkpoints/gallery/walk-try8.npz`, seed 1, 50 M actions, 437 s: the mirror loss costs about 30 % more time). `walk` failed, but **the steps of both feet are now the same**: 0.27 m and 0.22 s for each foot (100 %, 80 % asked), 2.19 steps/s each; no fall, 0.75 m/s, upright (1.6°, 4.1° at most), height 0.99. Return 2 950, the highest so far. Its mirror gap stays between 0.03 and 0.06 the whole training (tries 4 to 7: 7.7 to 9.3 at the end). It fails on the cadence, **4.38 steps/s** (3 at most), and is at the limit of the sliding (0.10 m/s, 0.11 on some episodes): quick short steps that brush the ground. As written before the try: the steps are alike but too many, so try 9 aims at the cadence. Its stages: at 2 %, **`fall` reached** (10/10, 100/100); at 5 %, 97 falls out of 100; at 10 %, 72; at 25 %, alike steps already (0.25 m, 0.29 s each), 3.40 steps/s, 0.86 m/s. Kept for the lesson: `galerie-comportements/mirror-loss/` (weights, settings, log, evaluation, GIF of 6 s, 1.15 MB).
- Step 5, try 9 of `walk` (2026-12-21), 9 of 12: the settings of try 8 with `--step-gap 0.35`, a step paid only when its foot passes 0.35 m in front (`--out checkpoints/gallery/walk-try9.npz`, seed 1, 50 M actions, 444 s). **`walk` reached, with every number of today**: 10/10 and 100/100, no fall; 0.75 m/s; upright (1.8°, 4.2° at most); height 0.98; **steps of 0.39 m in 0.51 s for both feet** (100 % alike in length and in duration), 0.96 and 0.98 steps/s, **1.94 steps/s in all**, about the cadence of a person walking at this speed; sliding 0.04 m/s; never both feet in the air. Return 2 163. Mirror gap 0.03 to 0.06 during the whole training. Its stages: at 2 %, falls in 100 out of 100 episodes; at 25 %, short and uneven steps (0.20 and 0.17 m, 1.10 steps/s). Its settings become `presets/walk.json`:
  `python biped.py train --speed-points 0 --target-points 1.5 --target-speed 0.75 --step-points 20 --step-gap 0.35 --step-lift 0.1 --lift-points 5 --symmetry-cost 1 --mirror-share 0.5 --mirror-weight 1`.
  GIF: `checkpoints/gallery/walk-try9.gif`. The 90 % of likeness wished by Antoine would pass too (100 %).
- Antoine, after watching the GIF of try 9 (2026-12-21): "it no longer limps, but it makes a step, brings both feet back to the middle, makes another step, brings the feet back to the middle, the feet taking turns: not good; try 8 was more natural than try 9". Measured (episode 0, native MuJoCo, one-off script, from 2 s on): the feet are side by side (within 10 cm, the `STEP_GAP` of the evaluation) with both on the ground **31 % of the time for try 9**, 0 % for tries 4, 6 and 8. With `step_gap` 0.35, the foot behind passes the other in two moves, with a stop feet together between them; the numbers of the walk do not see it. `presets/walk.json` holds the settings of try 9 until the next decision.
- Decisions of Antoine (2026-12-21), after try 9:
  - **a new number of the walk, approved**: the feet side by side (closer than 0.10 m forward, the `STEP_GAP` of the evaluation) with both on the ground (lower than 3 cm) **10 % of the time at most** (`MOST_TOGETHER`, measure `feet_together` of `together_of` in `evaluate.py`, judged by `judge_walk`). Measured over the whole episodes, the start included: tries 4 and 6 0 %, try 8 1 %, **try 9 32 to 33 %** (fails now). New tests: 3 (the foot that passes in the air, a stop of 4 actions out of 10, feet apart on the ground; a robot standing at its start is together 100 % of the time; the walk at 10 % passes, try 9 at 31 % fails). Every try kept for the lesson evaluated again: all "not reached";
  - instead of fewer points per step, Antoine asks the reward not to pay a step after a stop in the middle: new setting **`pause_gap`** (m, 0 by default: off, not even computed): a step pays nothing if, since the previous step, both feet stood on the ground (lower than `lift_height`) closer than `pause_gap` forward; `Gait` remembers it (`paused`), and forgets it at each step. New tests: a foot that passes in one move pays, a stop cancels the step that follows it and only that one, a foot in the air is not a stop, the distance follows the setting, off by default, a negative value refused;
  - **every try is kept for the lesson**, whatever its result: tries 1 (`limp-no-lift/`), 2 (`glide/`) and 9 (`step-together/`) added, with their weights, settings, logs, evaluations and GIFs of 6 s (1.10 to 1.16 MB).
  Tests: lesson 02 quick 377 passed, heavy 30 passed; ruff.
- Step 5, try 10 of `walk` (2026-12-21), 10 of 12: `--preset walk --pause-gap 0.10` (`--out checkpoints/gallery/walk-try10.npz`, seed 1, 50 M actions, 438 s). `walk` failed: **the robot stands still**, feet together, the whole episode (0.00 m/s, height 1.00, tilt 0.1°), and earns only the points of being alive (0.5 per action, return 400). From 9 % of the training on it no longer falls, and its noise drops to 0.01 (0.11 for try 9): it stops trying. The rule cancels the steps a beginner makes, which all have stops feet together, starting with the first step of every episode (the start is feet together); the robot never gets the points of a step, and standing still is safer than trying. **`stand` reached** by this robot (10/10, 100/100): kept for the lesson in `galerie-comportements/pause-stands-still/` (GIF of 6 s, 0.26 MB).
- Decision of Antoine (2026-12-21), after try 10: a cost instead of cancelling the step. New settings **`pause_cost`** (points lost for each second with both feet on the ground side by side; 0 by default: not computed) and **`pause_width`** (m, 0.10: closer than this forward is side by side, for `pause_cost`; `pause_gap` keeps its own distance). A beginner's steps still pay, a little less when they stop. Tests: a stop costs per second, the steps still pay, a foot that passes in one move, feet apart or a foot in the air cost nothing, the width follows its setting, impossible values refused. Tests: lesson 02 quick 380 passed; ruff.
- Step 5, try 11 of `walk` (2026-12-21), 11 of 12: `--preset walk --pause-cost 5` (`--out checkpoints/gallery/walk-try11.npz`, seed 1, 50 M actions, 435 s). **`walk` reached with every number of today, the feet together included**: 10/10 and 100/100, no fall; 0.76 m/s; upright (1.7°, 5.8° at most); height 0.92; steps of 0.37 m in 0.48 s for both feet (100 % alike), 1.06 and 1.00 steps/s, 2.07 in all; sliding 0.01 m/s; feet together 2 % of the time (the start: 0 % from 2 s on, native MuJoCo), the gap between the feet going from one side to the other in one move. Return 2 160. Mirror gap 0.03. It already walks at 25 % of its training (and passes the walk there: 100/100, 0.42 m, 1.84 steps/s); at 2 %, it falls in 100 episodes out of 100. Kept in `galerie-comportements/pause-cost/` (GIF of 6 s, 1.12 MB). To be watched by Antoine before it becomes `presets/walk.json`.
- Antoine, after watching the GIF of try 11 (2026-12-21): "almost perfect; a little crouched: can it stay a little straighter, or at least stretch its legs a little more when it walks?". With `height_strictness` 12, the height of try 11 (0.92, 6 cm lower than standing) costs only 4 % of the points of progress (about 4 points per second): nothing asks it to stand taller.
- Step 5, try 12 of `walk` (2026-12-21), 12 of 12: the settings of try 11 with `--height-strictness 50` (6 cm lower: 16 % of the points lost; 3 cm: 4 %) (`--out checkpoints/gallery/walk-try12.npz`, seed 1, 50 M actions, 464 s). `walk` failed: **the robot stands still, feet 0.21 m apart**, high (0.99), and never learns to walk (0.01 m/s, no step; 8 falls out of 100). It already stood still at 25 %. With feet apart, it pays no `pause_cost`; with a stricter height, the first tries of a step, which lower the pelvis, cost more, and standing is safer. Kept in `galerie-comportements/height-strictness/` (GIF of 6 s, 0.70 MB). **The 12 tries of exploration are used: try 11 is the best walk.**
- Decisions of Antoine (2026-12-21), **step 5 done**: try 11 is the walk of the gallery; its settings become `presets/walk.json`:
  `python biped.py train --speed-points 0 --target-points 1.5 --target-speed 0.75 --step-points 20 --step-gap 0.35 --step-lift 0.1 --lift-points 5 --symmetry-cost 1 --pause-cost 5 --mirror-share 0.5 --mirror-weight 1`.
  The likeness of the steps of the two feet goes from 80 to 90 % (`LIKENESS`), as Antoine wished if it could be reached (try 11: 100 %); tests changed accordingly (a case at 90.5 % passes, 86 % fails). Every try kept for the lesson evaluated again: only `pause-cost/` (try 11) reaches the walk. Straighter legs (try 12) are left for later, outside the budget: a milder `height_strictness` (25), or a stricter height only once the walk is learned (to train again from saved weights, a new feature). The three final seeds of `walk` are for step 10. Tests: lesson 02 quick 381 passed.
