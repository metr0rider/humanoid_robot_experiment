# Feature: Port of the biped to MuJoCo Warp and PyTorch

**Status**: ✅ Done (2026-12-18; plan approved by Antoine on 2026-12-17)
**Priority**: normal (next task of milestone 2)
**Milestone**: 2 — The biped walks (tasks 2 and 2b)
**Requirements covered**: EF-05 and EF-07 (the code of lesson 02), EQ-01, EQ-03, EQ-04, EQ-05, EQ-06, EQ-07, EQ-08, EQ-09; decisions D-003, D-005, D-009, D-021, D-022, D-033, D-038, D-039; new: D-040, D-041
**Depends on**: `ppo-pendule.md` (done)

## Description

The biped of `scripts/train_biped.py` leaves JAX: its environment is rewritten for MuJoCo Warp and PyTorch, and it learns with the PPO written by hand for lesson 01. Robot, observation, reward and fall rule stay exactly the same, so a difference in the result can only come from the port or from the PPO.

## Goal

Have a correct and fast training of the biped, measured against known numbers, before touching the reward (tasks 4 and 5). It is also the code of the future lesson 02. The user is the author, then the reader of lesson 02.

**Not in this task**: a better walk (task 5), the success criterion and its thresholds (task 4), the full evaluation protocol, the curves and the GIF (task 3), moving the JAX code (task 6), the text of lesson 02 (milestone 3).

## What exists already

- `scripts/train_biped.py` (JAX): the reference for the rules of the environment.
- `choix-pile/b/biped_warp.py`: the same environment in MuJoCo Warp, for RSL-RL; `b/env_a_ref.npz`: 60 actions recorded with their observations and rewards in the JAX version, to compare with.
- `choix-pile/evaluate.py`: the evaluator that gave the reference numbers (native MuJoCo, seeds 0 to 9). It reads the `.npz` files of lesson 01's format: no new evaluator is needed here.
- `lessons/01-…/ppo.py` and the commands of `pendulum.py`.

Reference numbers (RSL-RL, 50 M steps, 1 024 environments, seeds 1 to 3, `choix-pile.md`): mean return 1 932.0, 1 973.6 and 1 975.3 (mean 1 960.3), no fall in 30 episodes, speed 1.65 to 1.81 m/s, about 60 000 steps/s, 804 to 835 s.

## Measured before the plan (2026-12-17, Jetson, 1 024 bipeds)

| Per action | Time |
|---|---|
| Physics (4 steps, CUDA graph) | 3.0 ms |
| `mujoco_warp.reset_data` called directly | 6.3 ms |
| `mujoco_warp.reset_data` recorded as a CUDA graph | 0.02 ms to launch; no measurable cost over 500 actions (2.92 ms per action with it, 2.98 ms without) |

The recorded version really resets the chosen simulations (position, remembered accelerations, time) and leaves the others unchanged. So the biped can use the complete reset without losing speed: the slowness noted for the pendulum (D-038, `context.md`) came from calling it outside a graph, and that note has to be corrected.

## Impacted files

- New: `lessons/02-biped-walking/`: `biped.xml`, `biped_env.py`, `ppo.py`, `biped.py` (`train`, `render`), `README.md` ("being written"), `pytest.ini`, dependency files, `tests/`
- New: `documentation/features/portage-bipede/`: logs of the trainings
- Changed: `tests/test_lesson_models.py` (same movement as `models/bipede.xml`, same rewards as the JAX version), root `README.md` (state of lesson 02), `documentation/` (`architecture.md`, `context.md`, `dev.md`, `rules.md`), `AGENTS.md` ("Source de vérité")
- Not changed: `scripts/`, `models/`, lesson 00, the learning code of lesson 01

## Expected behaviour

- The environment follows the contract of D-038. Like the JAX version: action every 4 physics steps (20 ms); 17 observations limited to ±10; `tanh` on the action; a fall is a pelvis below 0.5 m or a tilt above 0.7 rad during 3 actions in a row; −10 points for a fall; 800 actions (16 s) at most.
- `biped.py train` and `render` work like those of the pendulum: `checkpoints/`, previous files kept, nothing overwritten by accident, `-h` for all the options.
- The solver settings of D-003 (`implicitfast`, 10 iterations) are written in `biped.xml` instead of being changed by the code after loading.

### Edge cases

- A simulation that diverges: the episode ends as a failure with −10 points, the others go on, and the log counts it.
- A fall that lasts fewer than 3 actions does not end the episode.
- A fall at the very last action counts as a fall, not as the end of the time.
- Two episodes of different simulations ending at the same moment, in different ways.

## Open questions (Questions ouvertes)

Answered by Antoine on 2026-12-17 (every proposal accepted):

- [x] Q1 — Task 2b (time limit separated from the fall) is done in this sheet, as a second measured stage. The order of D-033 is kept: first the exact port, measured; then this change alone, measured.
- [x] Q2 — `ppo.py` is copied into lesson 02 (D-009), with the size of the networks as a setting (the constant `HIDDEN`, at the top of the file) (64 neurons for the pendulum, 128 for the biped). A root test checks that the rest is the same as in lesson 01, apart from the differences written down here.
- [x] Q3 — The port is a success if, for 3 seeds at 50 M steps: no fall in 30 episodes; mean return over the 3 seeds at most 10 % below RSL-RL's (at least 1 764); at least 50 000 steps/s on average.
- [x] Q4 — Three versions of the PPO are compared on 20 M steps, seeds 1 to 3, all the other settings being those used with RSL-RL: (a) textbook (`reward_scale` 1, no limit on the change of the policy); (b) with the two additions of D-039 (0.1 and 0.02); (c) as b, the critic still learning on the skipped batches.
  Rule, written before the runs: the best is the highest mean return over the 3 seeds; among the versions within 5 % of it, the simplest is kept (a, then b, then c).
- [x] Q5 — No reference policy in the lesson yet, because the reward will change (task 5). The weights of seed 1 and the logs go to `documentation/features/portage-bipede/`, for tasks 3 and 4.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | The robot of the lesson moves exactly like `models/bipede.xml` with the settings of D-003 | Root tests `test_lesson_biped_moves_like_the_original` (same actions, same positions within 1e-9 over 2 s, feet on the ground then a fall) and `test_lesson_biped_has_the_same_joints_motors_and_memory` | ✅ proven on 2026-12-17 |
| 2 | Same actions as the recorded JAX episode: same end, same observations and rewards (gaps below 0.005 over the first 30 actions) | Heavy root test `test_lesson_biped_follows_the_rules_of_the_jax_version`, with `choix-pile/b/env_a_ref.npz`: fall at the same action (the 60th); largest gap on height and angles 0.003. The limit of 0.005 is for the height, the angles and the reward; the speeds, more sensitive to contacts, differ by 0.22 at most | ✅ proven on 2026-12-17 |
| 3 | Observation, reward, and fall rule give values computed by hand, limits included | Quick tests of `test_biped_env.py` (`test_observation_…`, `test_reward_values`, `test_falling_is_too_low_or_too_tilted`) | ✅ proven on 2026-12-17 |
| 4 | Fall, time limit, divergence, and fall at the last action end the episode as described; the others go on | Heavy tests, one per case: `test_a_fall_lasts_three_actions_…`, `test_a_robot_that_catches_itself_goes_on`, `test_the_time_limit_…`, `test_a_fall_at_the_last_action_is_a_fall`, `test_a_broken_simulation_…` | ✅ proven on 2026-12-17 |
| 5 | A biped that restarts keeps nothing of its previous episode | Heavy test `test_a_restarted_biped_remembers_nothing`: same movement as in a new simulation | ✅ proven on 2026-12-17 |
| 6 | MuJoCo Warp and PyTorch share the same memory in the environment of the training, and the recorded physics gives the same result as the direct calls | Heavy tests `test_pytorch_shares_the_memory_of_the_simulation`, `test_the_graphs_give_the_same_states_as_the_plain_calls` | ✅ proven on 2026-12-17 |
| 7 | MuJoCo Warp and native MuJoCo give the same beginning of episode | Heavy test `test_the_beginning_of_an_episode_follows_native_mujoco` (0.4 s, feet on the ground, gap below 0.005) | ✅ proven on 2026-12-17 |
| 8 | The `.npz` file holds the actor, the critic and `log_std`, and is read back identically | Quick tests `test_saved_weights_give_the_same_actions`, `test_the_file_can_be_read_without_pytorch` (`test_ppo.py`); read by `choix-pile/evaluate.py` too | ✅ proven on 2026-12-17 |
| 9 | The three versions of Q4 are measured on 3 seeds, with the same evaluator; the choice follows the rule written beforehand | Table in Notes (step 4), logs in `portage-bipede/ppo-comparison/` | ✅ proven on 2026-12-17 |
| 10 | The exact port (time limit treated as a failure, as in JAX) reaches the goal of Q3 | 3 trainings of 50 M steps, evaluator | ✅ proven 2026-12-18 (step 5: no fall in 30 episodes, mean return 1 953.3, 151 000 steps/s) |
| 11 | The time limit separated from the fall is measured against criterion 10, same seeds and same steps; it is kept if the goal of Q3 is still reached | 3 trainings of 50 M steps, evaluator, table and logs | ✅ proven 2026-12-18 (step 6: no fall in 30 episodes, mean return 2 060.3 against 1 953.3, 151 000 steps/s; kept) |
| 12 | Wrong options, missing files and the absence of GPU or screen give a clear message; an earlier result is never lost | Quick tests of `test_biped.py` for `train` (done on 2026-12-17); screen and missing weights: with `render`, step 7 | ✅ proven 2026-12-18 (quick tests of `test_biped.py`: no screen, no weights, missing or unreadable weights file) |
| 13 | Memory used by the GPU and speed are noted for fewer environments (256) (EF-07) | Measure, in Notes (step 3) | ✅ proven on 2026-12-17 |
| 14 | `render` shows the trained biped at real speed; the window closes without freezing | Antoine watches | ✅ proven 2026-12-18 (Antoine watched it: "the robot walks well"; tests of real speed, Ctrl+C and the end of the window thread) |
| 15 | `rules.md`, `AGENTS.md`, `architecture.md`, `context.md` and `dev.md` describe the new code; ruff and all the tests, quick and heavy, pass | Commands of `dev.md` | ✅ proven 2026-12-18 (ruff: all checks passed; `python -m pytest`: 85 passed; `python -m pytest -m heavy`: 2 passed, every lesson's heavy tests) |

EQ-02 (secrets) and EQ-13 (alt texts): nothing specific here. EQ-11 (x86): milestone 4.

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Folder of lesson 02: `biped.xml` (copy with the solver settings of D-003 written in it), `pytest.ini`, dependency files, `README.md` ("being written"), state in the root README (criterion 1)
- [x] Step 2 — `biped_env.py`: observation, reward, fall, ends, complete restart recorded as a CUDA graph, count of the diverged simulations; compared with the JAX recording and with native MuJoCo (criteria 2 to 7)
- [x] Step 3 — `ppo.py` (copy, size of the networks, version c as an option) and `biped.py train`; short training, speed and memory with 1 024 and 256 environments (criteria 8, 12, 13)
- [x] Step 4 — Comparison of the three versions of the PPO, 9 trainings of 20 M steps, choice by the rule of Q4; what is not kept is removed from the code (criterion 9; about 1 h of computation)
- [x] Step 5 — The exact port measured: 3 trainings of 50 M steps, goal of Q3 (criterion 10; about 45 min)
- [x] Step 6 — Time limit separated from the fall: one change in the environment, its test, 3 trainings of 50 M steps (criterion 11; about 45 min)
- [x] Step 7 — `biped.py render`; Antoine trains if they wish, and watches (criterion 14)
- [x] Step 8 — Documentation: D-039 completed with the result of step 4, note on `reset_data` corrected, `rules.md` and `AGENTS.md`; ruff, all the tests quick and heavy (criterion 15)

If a goal is missed (steps 5 and 6): stop, look for the cause with the JAX and RSL-RL numbers, and ask Antoine; no setting is tuned to hide a gap.

## Notes / Decisions

- Step 1 (2026-12-17): `biped.xml` has the physics of `models/bipede.xml` with the settings of D-003; new in it: comments, a camera that follows the robot, the sky, tiles on the ground and a darker right leg, all for the images only. The lesson is "In progress" in the root README. Its dependency files are those of lesson 01.
- Step 2 (2026-12-17): `biped_env.py`, the rules of `MjxBiped` rewritten. Speed of the environment alone (physics, reward, restarts), random actions: 88 700 actions/s with 256 robots, 264 000 with 1 024, 471 500 with 4 096; no diverged simulation. The 4 096 case suggests that more robots would train faster; not changed here, the comparison with RSL-RL uses 1 024.
  Only difference with the JAX version: a diverged simulation always costs exactly 10 points (before: 10 points taken from the reward when that one was still a number).
- Step 3 (2026-12-17): `ppo.py` (copy of lesson 01; `HIDDEN`, the constant at the top of the file, is 128 instead of 64; no new setting was needed for it) and `biped.py train`. The settings of this robot are in `biped.SETTINGS`: those used with RSL-RL, with the two additions of D-039 until step 4 decides. The log counts, at each update, the falls, the time limits and the diverged simulations, and gives the length of the episodes.

  | Short training, seed 1 | Speed | Duration | Memory of the GPU, PyTorch / Warp |
  |---|---|---|---|
  | 1 024 robots, 6.6 M steps, version b | 139 000 steps/s | 47 s | 98 / 161 MiB |
  | 1 024 robots, 6.6 M steps, version a | 139 000 steps/s | 47 s | 98 / 161 MiB |
  | 256 robots, 3.3 M steps, version b | 43 000 steps/s | 76 s | 96 / 40 MiB |

  RSL-RL was at about 60 000 steps/s with 1 024 robots. The goal of 50 000 steps/s (Q3) should be reached easily; proven at step 5. The trainings of steps 4 to 6 will take about 25 min for the nine of 20 M steps, and 6 min for each of 50 M steps.
  The two slowest tests of `test_ppo.py` are marked heavy here: the same code is already checked by the quick tests of lesson 01.
- Step 4 (2026-12-17): the three versions of the PPO, `python biped.py train --steps 20000000 --seed N`, run three at a time (293 s each, so the speed is not measured here), then `choix-pile/evaluate.py`. No fall in 90 episodes, no diverged simulation.

  | Version | Options | Mean return, seeds 1, 2, 3 | Mean | Speed (m/s) |
  |---|---|---|---|---|
  | a, textbook | `--reward-scale 1 --max-change inf` | 1 793.0, 1 736.3, 1 762.9 | 1 764.1 | 1.32 to 1.43 |
  | b, with the additions of D-039 | `--reward-scale 0.1 --max-change 0.02` | 1 682.5, 1 909.8, 1 828.2 | 1 806.8 | 1.28 to 1.70 |
  | c, as b, the critic always learning | as b, with `--critic-always` (removed since) | 1 874.5, 1 876.1, 1 778.1 | 1 842.9 | 1.33 to 1.66 |

  **Choice: a.** The best mean is c's; a is 4.3 % below, within the 5 % of the rule, and it is the simplest. With 3 seeds, such a gap cannot be told from chance. a becomes the default of `biped.py`; the two additions stay available as options, because `ppo.py` is the one of lesson 01 (root test `test_the_lessons_share_the_same_ppo`); version c is removed. The limit on the change of the policy almost never acted here: batches skipped in 9 to 11 updates out of 305 for b. On the pendulum, it was needed when the noise became small; here the noise stays above 0.45.

  **Check made before concluding.** Version a has RSL-RL's settings, but its reward per action was lower at the end of the 20 M steps (2.01 to 2.04 against 2.20 for the runs of 2026-12-15). The parts were swapped (`portage-bipede/cross.py`), mean reward per action over the last 10 updates:

  | PPO | Environment | Seeds | Mean | Standard deviation |
  |---|---|---|---|---|
  | RSL-RL | prototype | 2.133, 2.151 | 2.14 | 0.01 |
  | RSL-RL | lesson 02 | 2.220, 2.189 | 2.20 | 0.02 |
  | by hand | prototype | 2.199, 2.179, 2.272, 2.211, 2.272 | 2.23 | 0.04 |
  | by hand | lesson 02 | 2.042, 2.010, 2.040, 1.791, 2.254, 2.262, 2.086, 2.218, 2.239, 2.034, 2.102, 2.158 | 2.10 | 0.13 |

  Each part is as good as RSL-RL's when used with the other. On the same states and the same actions, both environments answer the same (`portage-bipede/same_env.py`, 1 536 000 actions: the same 1 075 ends, rewards within 0.03, usually within 0.00002). So no error was found. The last line is still lower, because of a few slow seeds; chance is the most likely reason, but these numbers do not prove it. Step 5 decides, with 50 M steps and the goal set beforehand.
  To remember: between two seeds, the result after 20 M steps varies by about 6 %. Three seeds cannot show smaller gains (tasks 4 and 5).
- Step 5 (2026-12-18): the exact port, `python biped.py train --steps 50000000 --seed N`, run one at a time, then `choix-pile/evaluate.py`. Weights of seed 1, the three logs and the evaluation in `portage-bipede/exact-port/`.

  | Seed | Falls | Mean return | Speed (m/s) | Training speed | Duration |
  |---|---|---|---|---|---|
  | 1 | 0/10 | 1 971.6 | 1.62 | 151 500 steps/s | 330 s |
  | 2 | 0/10 | 1 954.1 | 1.59 | 149 600 steps/s | 334 s |
  | 3 | 0/10 | 1 934.2 | 1.63 | 151 900 steps/s | 329 s |
  | Mean | 0/30 | **1 953.3** | 1.59 to 1.63 | **151 000 steps/s** | 5.5 min |

  **Goal of Q3 reached**: no fall in 30 episodes; mean return 1 953.3, 0.4 % below RSL-RL's 1 960.3 (goal: at least 1 764); 151 000 steps/s, three times the goal of 50 000 and 2.5 times RSL-RL's 60 000 (5.5 min per training against 13.5 to 14 min). The seeds are within 2 % of each other. The doubt of step 4 is lifted: at 50 M steps, the hand-written PPO on the lesson's environment does as well as RSL-RL. The robot walks a little more slowly than with RSL-RL (1.59 to 1.63 m/s against 1.65 to 1.81).
- Step 6 (2026-12-18): the end of the 16 seconds is now `timed_out` and no longer `failed` (`biped_env.BipedEnv.step`; tests `test_the_time_limit_ends_the_episode_without_penalty` and `test_a_fall_at_the_last_action_is_a_fall`, which fail with the code of step 5). Same command, same seeds, same steps as step 5; weights of seed 1, logs and evaluation in `portage-bipede/time-limit/`.

  | Seed | Falls | Mean return, step 5 | Mean return, step 6 | Speed (m/s), step 6 | Training speed |
  |---|---|---|---|---|---|
  | 1 | 0/10 | 1 971.6 | 2 047.0 | 1.61 | 150 500 steps/s |
  | 2 | 0/10 | 1 954.1 | 2 071.4 | 1.55 | 151 300 steps/s |
  | 3 | 0/10 | 1 934.2 | 2 062.5 | 1.61 | 151 100 steps/s |
  | Mean | 0/30 | 1 953.3 | **2 060.3** | 1.55 to 1.61 | **151 000 steps/s** |

  **Goal of Q3 still reached, so the change is kept.** The mean return is 5.5 % higher, and each seed is higher than the best seed of step 5: unlike the gaps of step 4, this one is larger than the spread between seeds. The robot does not walk faster (1.55 to 1.61 m/s against 1.59 to 1.63): the gain comes from the other terms of the reward. The clearest change is in the noise of the actions at the end of the training: 0.07 to 0.20, against 1.08 to 1.39 at step 5. A likely reading, not proven: when the end of the 16 seconds counted as a failure, the critic could not predict the value of a state without knowing the time left, which it does not see; its errors kept the advantages noisy, so the policy never became sure of its actions. The critic loss at the end supports it (0.006 to 0.22, against 355 to 478). On the pendulum (D-039), a noise this small made the training unstable; here no update went wrong, and the evaluation shows no fall.
- Step 7 (2026-12-18): `biped.py render`, as for the pendulum, with three functions for one robot on the CPU in `biped_env.py` (`episode_start`, `put_at`, `act_once`; the heavy test that compares native MuJoCo and MuJoCo Warp now goes through them). An episode ends as in the training, by a fall or after 16 s; one line per episode in the terminal. No weights come with the lesson (Q5): without any, the message says to train first. With the weights of step 6, seed 1, on the CPU: 25.8 m in 16 s, 0.7 ms of computation per action of 20 ms. Antoine watched it and found it good.

  Antoine noticed that this robot alternates its feet, unlike the one trained with JAX. Measured over 12 s (seconds 4 to 16 of episode 0, native MuJoCo): correlation between the left and right hip angles −0.90 (exact port) and −0.84 (time limit separated), the legs crossing 40 and 37 times; the old `scripts/biped_policy.npz` (2026-12-13), +0.45 and 0 crossings, the legs moving together, 0.63 m/s, mean return 748.6 with 1 fall in 10 episodes. Both new policies alternate, so it is not the change of step 6. The reward does not ask for alternating feet; it pays the speed up to 1.5 m/s, and hopping with the legs together does not reach it. The old policy had stopped at a slow way of moving; its exact settings and length of training are not known.
- Step 8 (2026-12-18): D-039 completed with the result of step 4; new decisions D-040 (time limit separated, step 6) and D-041 (no reference weights yet, Q5); D-029 and the root README now give the gait of the old policy. `context.md`: lesson 02 in "How it works" and "Data", the note on `reset_data` corrected (cheap inside a CUDA graph), the time-limit pitfall limited to `scripts/train_biped.py`. `rules.md`: one copy of each rule in `biped_env.py`, the two `ppo.py` kept equal, what to do after a change of `biped.xml`. `dev.md` and `AGENTS.md`: the commands and the place of lesson 02. One comment of `lessons/01-…/pendulum_env.py` corrected the same way (comment only).
- Validation (2026-12-18, independent review of the whole task): corrected. (1) The end of an episode was written twice, in `BipedEnv.step` and in the window of `biped.py`; both now call `count_falling_steps`, `has_diverged` and `how_episodes_end` of `biped_env.py`, and `act_once` returns the positions and speeds (as "nan" when native MuJoCo has restarted a diverged simulation by itself); tests change `FALL_STEPS` and `EPISODE_STEPS` and check that the window follows. (2) `load_policy`, in both `ppo.py`: the names and sizes of the arrays are read from their headers before any array is read; a file announcing 8 TB of zeros used to stop with `MemoryError`, now with the message "made for another robot or another network" (test in both lessons). (3) D-041 is a temporary exception to EQ-12, ended by the lesson 02 task of milestone 3. (5) The comment on `reward_scale` says that the biped turns it off. (6) `test_the_lessons_share_the_same_ppo` now leaves out only the text of the error messages, not the kind of error. (7) Clear messages when the GPU lacks memory and when the folder of the output cannot be made; the window says when a simulation diverged. (8) `cross.py` and `same_env.py` explain what they measure and print, kept as they were run. Not changed, by decision of Antoine: (4) one previous result kept, as in lesson 01. Checks after the corrections: ruff; `python -m pytest` 85 passed (lesson 01: 91 quick, lesson 02: 95 quick); `python -m pytest -m heavy` 2 passed.
