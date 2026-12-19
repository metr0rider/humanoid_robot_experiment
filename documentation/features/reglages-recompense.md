# Feature: Adjustable reward and fall settings

**Status**: ✅ Done on 2026-12-19 (plan approved by Antoine on 2026-12-18)
**Priority**: normal
**Milestone**: 2 — The biped walks (task 2c, before the evaluation)
**Requirements covered**: EQ-01, EQ-05, EQ-07, EQ-09; prepares RM-05 (alternating feet) for tasks 5 and 7 (D-035)
**Depends on**: `portage-bipede.md` (done)

## Description

Every number of the reward and of the fall of lesson 02 becomes an option of `python biped.py train`, as the settings of PPO already are. Three new terms are added to the reward, off by default: alternating feet (the foot behind passes in front at each step), lifted feet (one foot in the air while the other stands), and symmetric steps (left and right steps alike in length and duration).

## Goal

Antoine wants to explore the model: raise, lower, switch off each part of the reward and see what the robot does, without editing the code. Tasks 5 (target speed) and 7 (running, "other settings of the reward") need the same options, and the walking criterion asks for alternating feet (RM-05), which the reward does not ask for today.

## Impacted files

- `lessons/02-biped-walking/biped_env.py`: the constants of the reward and of the fall become the defaults of a settings class; `reward`, `is_falling`, `how_episodes_end` and `BipedEnv` take the settings; position of the feet, step detection and the two new terms (PyTorch, one row per robot, with a memory per robot of the last step).
- `lessons/02-biped-walking/biped.py`: options of `train` (two new groups in the help), settings saved with the weights, `render` uses the fall rules of the trained policy.
- `lessons/02-biped-walking/tests/test_biped_env.py`, `tests/test_biped.py`: tests below.
- `documentation/features/reglages-recompense/`: measurement logs.
- `documentation/architecture.md` (decision on the settings file), `documentation/dev.md` if a command changes.

Not touched: `ppo.py` (the contract D-038 does not change), the observation (17 numbers), the format of `policy.npz`.

## Expected behaviour

- `python biped.py train -h` shows three groups of settings: PPO, reward, fall; each with its default and one line of explanation.
- Settable, with today's values as defaults: `pitch_strictness` 3.0, `height_strictness` 12.0, `alive_points` 0.5, `speed_points` 1.5, `slowest` −0.5, `fastest` 1.5, `order_cost` 0.015, `rocking_cost` 0.05; fall: `lowest_height` 0.5, `largest_pitch` 0.7, `fall_steps` 3, `fall_penalty` 10.0.
- New, 0 by default (off):
  - `step_points`: points for each step, a step being the foot that was behind passing in front by at least `step_gap` (0.10 m);
  - `lift_points`: points per second while one foot is in the air (its sole above `lift_height`, 0.03 m) and the other is not, for at most `longest_lift` (0.5 s) per lift: standing on one leg, or both feet in the air, pays nothing;
  - `symmetry_cost`: at each step from the second one, cost of the relative difference with the previous step, in length (largest gap between the feet) and in duration.
- The position of the feet (forward position and height of the sole) is computed from the angles of the joints, a pure PyTorch function of the 9 positions.
- A term set to 0 is switched off. With the defaults, the training is exactly the one of the port (same rewards, same falls).
- The settings of a training are written in the first line of its log, as those of PPO, and saved next to the weights; `render` ends its episodes with the fall rules the policy was trained with.

### Edge cases

- Impossible values (negative strictness or cost, `fall_steps` below 1, `lowest_height` above the standing height 0.745 m, `slowest` above `fastest`, a minimum step gap of 0 or less) stop before the training with a clear message.
- Weights without a settings file (trained before this task, or the old JAX policy): `render` uses the default rules and says so.
- A settings file that cannot be read or holds unknown names: clear message, nothing is played.
- A robot that shuffles its feet back and forth by a few millimetres must not earn the step points.
- The first step of an episode has no previous step to compare with: no symmetry cost.
- The memory of steps is cleared when a robot starts a new episode.

## Open questions (Questions ouvertes)

- [x] 1. A step: the foot behind passes in front by at least a settable gap (10 cm), points for each step. Antoine adds a reward for lifting the feet (2026-12-18).
- [x] 2. Symmetry compares both the length and the duration of the steps.
- [x] 3. Settings in the first line of the CSV log and in `policy.json` next to the weights; `render` uses their fall rules.
- [x] 4. A term is switched off by the value 0.
- [x] 5. The observation does not change (17 numbers): the robot does not see its past steps; known limit, accepted.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | With the default settings, the reward, the falls and the episode ends are exactly those of the port | `test_the_default_settings_change_nothing` (values of today's formula on varied states) | ✅ proven on 2026-12-19 |
| 2 | Each reward setting changes the reward as described, and 0 switches its term off | `test_each_reward_setting` (parametrized) | ✅ proven on 2026-12-19 (8 terms switched off, 4 changed) |
| 3 | Each fall setting changes the end of the episodes, in `BipedEnv` and in the window | `test_each_fall_setting` | ✅ proven on 2026-12-19 (`BipedEnv`, heavy `test_the_environment_follows_its_settings`; window, `test_the_robot_of_the_window_follows_the_rules_of_the_training`) |
| 4 | Every setting is an option of `train`, with its default and a line of help | `test_every_setting_is_an_option` | ✅ proven on 2026-12-19 (with `test_the_help_explains_every_option`) |
| 5 | Impossible values stop before the training, with a clear message (EQ-07) | `test_impossible_settings_are_refused` (parametrized) | ✅ proven on 2026-12-19 (23 cases in `BipedEnv`, 9 in `train`, before the GPU starts; 10 wrong settings files) |
| 6 | The computed position of the feet matches MuJoCo's | `test_the_feet_are_where_mujoco_puts_them` | ✅ proven on 2026-12-18 (200 random postures, within 1e-5 m) |
| 7 | Alternation on: a robot whose feet alternate earns more than one whose feet move together; tiny shuffles earn nothing | `test_alternating_feet_earn_points` | ✅ proven on 2026-12-18 |
| 8 | Symmetry on: alike steps cost nothing, unequal steps cost more as they differ; no cost at the first step; memory cleared at a new episode | `test_unequal_steps_cost`, `test_a_new_episode_forgets_the_steps` | ✅ proven on 2026-12-18 |
| 8b | Lift on: one foot in the air while the other stands earns points, for at most `longest_lift`; both feet in the air, or both on the ground, earn nothing | `test_lifting_one_foot_earns_points` | ✅ proven on 2026-12-18 |
| 9 | The settings are in the first line of the log and saved with the weights; `render` uses them, and says when there are none (EQ-09) | `test_the_settings_are_kept_with_the_weights`, `test_watching_uses_the_rules_of_the_training` | ✅ proven on 2026-12-19 (with `test_a_wrong_settings_file_gives_a_clear_message`, 8 cases) |
| 10 | A real training with the three new terms on runs to the end without nan, at no less than 90 % of today's speed (151 000 actions/s) | Measure: `biped.py train --steps 20000000 --step-points … --lift-points … --symmetry-cost …`, log and duration noted here | ✅ proven on 2026-12-18 (152 563 actions/s, 101 % of the port; no nan; no fall in 10 episodes) |
| 11 | Before and after, same measure (EQ-05): one training with the defaults gives the result of the port (2 060 ± 6 %) | Measure: `biped.py train` seed 1, mean return over 30 episodes, noted here | ✅ proven on 2026-12-18 (1 998.4 against 2 047.0 for the same seed, −2.4 %) |
| 12 | Root quick and heavy tests, ruff | `python -m pytest -q`, `python -m pytest -q -m heavy`, `uvx ruff@0.17.7 check` | ✅ proven on 2026-12-19 (root quick 85, heavy 2; lesson 02 quick 155, heavy 21; ruff) |

Without object: accessibility and screen sizes (no new screen; the window is unchanged), access control (local script).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Settings of the reward and of the fall in `biped_env.py` (a class whose defaults are today's constants); `reward`, `is_falling`, `how_episodes_end`, `BipedEnv` and the window take them; checks of impossible values. Tests: criteria 1, 2, 3, 5 (environment side)
- [x] Step 2 — Options of `train` (groups "settings of the reward" and "settings of the fall" in the help), settings in the first line of the log and in `policy.json` next to the weights (kept as `.previous` like the weights); `render` reads them, or says it uses the defaults. Tests: criteria 4, 5, 9
- [x] Step 3 — Position of the feet from the angles (forward position, height of the sole). Test: criterion 6
- [x] Step 4 — The three new terms in `BipedEnv`: memory per robot (which foot is ahead, time since the last step, largest gap, time in the air), step points, lift points, symmetry cost; memory cleared at each new start. Tests: criteria 7, 8, 8b
- [x] Step 5 — Measures: one training with the defaults compared with the port (criterion 11); one training with the three terms on, speed and absence of nan (criterion 10); logs in `reglages-recompense/`, numbers here
- [x] Step 6 — Documentation: decision on the settings file in `architecture.md`, `AGENTS.md` (source of truth: the settings in `biped_env.py`), `dev.md` and the docstrings if a command changes; ruff, quick and heavy tests (criterion 12)

## Notes / Decisions

Out of scope: the target speed (task 5), the gait measures of the evaluation (tasks 3 and 4, which can reuse the step detection written here), running (task 7), the starting postures and the length of the episodes.

- Step 1 (2026-12-18): `RewardSettings` and `FallSettings` in `biped_env.py`, frozen dataclasses whose defaults are the former constants, each with `check()`. Negative points are allowed (to explore, a robot can be paid to go back); strictness and costs cannot be negative; `slowest` < `fastest`; `0 < lowest_height < 0.745`, `0 < largest_pitch <= pi`, `fall_steps >= 1` and a whole number; no nan or infinity. `BipedEnv` checks them at its creation; the window receives the fall settings (the defaults until step 2). Tests: lesson 02 quick 126 passed, heavy 20 passed; root quick 85 passed; ruff.
- Step 2 (2026-12-18): options of `train` in two new groups of the help, built from the settings classes as those of PPO (`add_settings`); the settings are checked before the GPU starts; they are written in the first line of the log and in `policy.json` next to the weights (all the options, PPO and versions included; `inf` written `Infinity`, which Python reads back), kept as `policy.previous.json` like the weights. `render` reads the fall from it (`fall_of`): no file, the fall of the lesson and a message; a wrong file (not JSON, no "fall", unknown names, impossible values, over 100 kB) stops with "Could not read the settings file". Real check: `train --steps 200000 --num-envs 256 --order-cost 0 --fall-steps 5`, the log and `policy.json` hold the changed values. Tests: lesson 02 quick 144 passed, heavy 20 passed; root quick 85 passed; ruff.
- Step 3 (2026-12-18): `feet_of(positions)` in `biped_env.py` follows each leg from the pelvis, joint after joint (`turned`), and gives the forward position of the middle of the sole and the height of its lowest corner, left and right; the sizes of the legs are constants checked against `biped.xml`. Same as MuJoCo's `mj_kinematics` within 1e-5 m on 200 random postures. On 10 s of the walk of `portage-bipede/time-limit/seed1.npz` (native MuJoCo, episode 0, seconds 2 to 12): lowest foot between −0.8 cm (the sole sinks a little into the ground) and +1.7 cm, the gap between the feet from −0.52 to +0.40 m, 31 crossings. Tests: lesson 02 quick 147 passed; root quick 85 passed; ruff.
- Step 4 (2026-12-18): `Gait` (memory per robot: foot in front, time and widest gap since the last step, length and duration of the last complete step, time in the air of each foot; `forget` at each new start) and `gait_reward(gait, forward, height, settings)` in `biped_env.py`, added to the score in `BipedEnv.step`. New settings: `step_points`, `step_gap` 0.10 m, `lift_points`, `lift_height` 0.03 m, `longest_lift` 0.5 s, `symmetry_cost`; points and cost 0 by default (exactly 0 added, tested). A step is a change of the foot clearly in front (by `step_gap`), the first foot going in front included; a step is complete when the next one begins, its length is the widest gap between the feet during it; symmetry: relative difference in length plus in duration with the previous complete step (each divided by their mean), paid at the first action of the next step. Lift: paid for each second with exactly one foot above `lift_height`, during `longest_lift` at most per lift.
  On the walk of `portage-bipede/time-limit/seed1.npz` (episode 0, 16 s, native MuJoCo, never paid for any of this): 49 steps (about 3 per second), 0.54 s of paid lift per second, and a mean symmetry difference of 0.83 per step (0.56 to 1.69): its left and right steps are far from alike, which the terms let us now measure and ask for.
  Environment alone, 1 024 robots: 268 000 actions/s, the same with the three terms on (267 000); the speed of a whole training is measured at step 5.
  One heavy test first compared two environments with the same actions; it failed once in three runs, because two GPU simulations do not follow exactly the same path (parallel sums are not always rounded the same way). It now compares the score with the reward recomputed on the same robots. Tests: lesson 02 quick 155 passed, heavy 21 passed; root quick 85 passed; ruff.
- Step 5 (2026-12-18): two trainings of 50 M steps, seed 1, one after the other (`python biped.py train --steps 50000000 --seed 1 --out …`), evaluated with `choix-pile/evaluate.py` (10 episodes, the reward of the port, which leaves out the new terms) and measured with `reglages-recompense/gait.py` (episodes 0 to 9, 16 s, native MuJoCo). Weights, logs, settings and results in `reglages-recompense/`.

  | Training | Falls | Speed (m/s) | Mean return | Actions/s | Steps/s | One foot up (s/s) | Difference between steps | Left foot in front | Right foot in front |
  |---|---|---|---|---|---|---|---|---|---|
  | Port, step 6 (`portage-bipede/time-limit/seed1.npz`) | 0/10 | 1.614 | 2 047.0 | 151 000 | 3.04 | 0.55 | 0.83 | 0.36 m, 0.25 s | 0.51 m, 0.41 s |
  | Defaults (`defaults/`) | 0/10 | 1.659 | 1 998.4 | 153 076 | 2.69 | 0.50 | 1.17 | 0.37 m, 0.26 s | 0.69 m, 0.48 s |
  | `--step-points 0.5 --lift-points 1 --symmetry-cost 0.2` (`walk-terms/`) | 0/10 | 1.706 | 2 017.5 | 152 563 | 2.50 | 0.62 | 0.66 | 0.52 m, 0.32 s | 0.69 m, 0.48 s |

  The defaults give the result of the port within the spread between seeds (−2.4 % for the same seed; two GPU trainings with the same seed are not identical). With the three terms on, the training runs at the same speed, without nan, and the robot still walks without falling. All three robots limp: the steps with the right foot in front are longer and slower. With the terms on, the difference between steps drops from 1.17 to 0.66 and the lift time rises, but on one seed only, with small settings chosen without trying: no conclusion yet, it is the work of the exploration and of task 5.

  Watched by Antoine with `render` (2026-12-19): both robots limp, the one of `walk-terms/` less.
- Step 6 (2026-12-19): decision D-042 in `architecture.md` (settings of the reward and of the fall, `policy.json` next to the weights); `AGENTS.md` and `rules.md` (source of truth: the constants and the default settings at the top of `biped_env.py`), `dev.md` (an example with a setting), `context.md` (`policy.json`, the options). The docstrings were written at steps 1 to 4. Tests: root quick 85 passed, heavy 2 passed; lesson 02 quick 155 passed, heavy 21 passed; ruff passes (criterion 12).
- Validation (2026-12-19), independent review: no blocking point. Fixed: a whole number too large for a float (`10**400` in `policy.json`) and brackets nested 60 000 times stopped with a Python trace instead of a clear message (EQ-07), and `fall_steps` had no upper bound: it is now at most the 800 actions of an episode; the unknown names of a settings file are shown with `repr`, so that strange characters do not reach the terminal; the help says that `alive_points` and `speed_points` are paid at each action (50 per second). Tests: lesson 02 quick 161 passed, heavy 21 passed; ruff.
- Weight of the terms of the walk, for the exploration: with the settings of `walk-terms/` (`--step-points 0.5 --lift-points 1 --symmetry-cost 0.2`), the three terms together are about 1 % of the reward (about 2.55 points per action; steps 0.025, lift 0.012, symmetry 0.007 per action). Their effect cannot be told apart from the spread between two trainings (difference between steps 0.83 and 1.17 for two trainings without them): Antoine's look ("limps less") is probably that spread. To test them, values 10 to 30 times larger, such as `--step-points 10 --lift-points 15 --symmetry-cost 3`. Units differ: `alive_points` and `speed_points` per action, `step_points` per step, `lift_points` per second, `symmetry_cost` per step.
- Known limits of the terms of the walk, for tasks 5 and 7: the symmetry cost is paid at each step, so with it alone the robot gains by taking fewer steps, or by keeping its feet closer than `step_gap`; a step is two feet crossing, whatever the progress, so scissors in place are paid; the first foot going in front is paid once per episode (negligible).
- Accepted risk: at the end of `train`, the weights are written before `policy.json`; if writing it fails (full disk), the new weights have no settings file, and `render` says so and watches them with the fall of the lesson.
