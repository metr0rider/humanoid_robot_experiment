# Feature: Evaluation of the biped, curves and GIF

**Status**: ✅ Done on 2026-12-19 (plan approved by Antoine on 2026-12-19)
**Priority**: normal
**Milestone**: 2 — The biped walks (task 3)
**Requirements covered**: EF-08, EF-09, RM-03, RM-05 (measures only: the thresholds are set at task 4), EQ-05, EQ-06, EQ-07, EQ-09; D-023
**Depends on**: `portage-bipede.md` (done), `reglages-recompense.md` (done: positions of the feet, steps of `gait_reward`)

## Description

Three tools for lesson 02, as lesson 01 has them: `evaluate.py` measures a trained biped with the protocol RM-03 (10 episodes, seeds 0 to 9, then 100 others, policy without noise, in MuJoCo Warp) and gives every measure of `cadrage.md` → Success; `plot.py` draws the curves of a training from its CSV log; `make_gif.py` draws an episode into a GIF without a screen, with native MuJoCo. A few episodes are also played in native MuJoCo and compared with MuJoCo Warp.

## Goal

Know whether a biped really walks, with numbers, before changing the reward (task 4 sets the thresholds on these measures, task 5 changes the reward until they are passed). The same tools give the results of lesson 02 (milestone 3).

## Impacted files

- `lessons/02-biped-walking/evaluate.py` (new): the protocol, the measures, `--native`, a comparison of the two engines
- `lessons/02-biped-walking/make_gif.py` (new): the GIF, as in lesson 01
- `lessons/02-biped-walking/plot.py` (new): the curves of a training (matplotlib, Agg, no window)
- `lessons/02-biped-walking/biped_env.py`: `BipedEnv.reset_to(starts)`, to start each robot at the posture of its seed (lesson 01 has it); the measures of the gait that the evaluation needs, if they are better there (to be seen in the plan)
- `lessons/02-biped-walking/tests/`: tests of the measures on made-up movements, of the options, of the GIF and of the curves
- No new dependency: Pillow and matplotlib are already in `requirements-jetson.txt`
- `documentation/dev.md`, `context.md`, `architecture.md` (structure)

Existing logic: `documentation/features/choix-pile/evaluate.py` is the common native evaluator of the stack choice (fixed reward of the port, fall and return only): it stays as it is, a tool of that sheet. `documentation/features/reglages-recompense/gait.py` (steps, lift, likeness) is the start of the gait measures, to be taken into the lesson. Lesson 01's `evaluate.py` and `make_gif.py` give the form.

## Expected behaviour

`python evaluate.py` (yours, or `--weights`): for each episode, then on average over seeds 0 to 9 and over seeds 100 to 199:
- how the episode ended: fall (with the fall of `policy.json`), end of the 16 s, diverged simulation;
- mean speed (m/s), distance;
- mean height of the pelvis, as a fraction of the standing height (0.745 m);
- mean and largest tilt of the torso (degrees);
- steps per second, counted as `gait_reward` counts them, with a minimum height of the foot and a minimum time in the air (excludes stepping in place and bounces);
- sliding of the feet on the ground (m/s);
- share of the time with both feet in the air, short bounces aside;
- return (sum of the rewards, with the reward of `policy.json`).

With no thresholds yet (task 4), the verdict is only given for what is known (no fall, speed between 0.5 and 1.0 m/s); the other measures are shown without a verdict. Output on the screen and in a text file next to the weights.

`--native`: the same episodes in native MuJoCo on the CPU, as the window plays them. `--compare`: a few episodes in both engines, with the gap of each measure.

`python plot.py` (or `--log`): a PNG of the curves of the training (mean reward per action, episode length and falls, against the number of actions).

`python make_gif.py` (or `--seed`, `--seconds`): a GIF of one episode, camera following the robot, at most 2 MB.

### Edge cases

- No weights, or weights of another shape: the message of `render` (EQ-07).
- No `policy.json`: the reward and the fall of the lesson, said on the screen.
- A diverged simulation during the evaluation: said, and the evaluation worth nothing (as lesson 01).
- An episode that falls: its measures are over its actions until the fall; it fails.
- A robot that does not move, or stands on one foot: 0 steps, no division by zero.
- No screen: the GIF and the curves never open a window.
- A log with no line, or not a log of `train`: a clear message.

## Open questions (Questions ouvertes)

Answered by Antoine on 2026-12-19 (the recommendations, both curves):
- [x] 1. Verdict: only on what is known now (no fall, speed between 0.5 and 1.0 m/s); the other measures are shown without a verdict until task 4 sets their thresholds.
- [x] 2. A step: the step of `gait_reward` (the foot passes in front by at least 0.10 m), and the foot rose above 0.03 m and stayed in the air at least 0.1 s; values provisional, set at task 4.
- [x] 3. Sliding: mean forward speed of a foot while it is on the ground (below 0.03 m).
- [x] 4. Both feet in the air: share of the time, spells shorter than 0.04 s (2 actions) left aside as bounces.
- [x] 5. Curves: both, the training (mean reward per action, episode length, falls, against the actions) and one episode of the evaluation (speed, height of the pelvis, height of each foot, against the time).
- [x] 6. GIF: episode 0, 8 s, 25 pictures per second, a camera that follows the robot, at most 2 MB.
- [x] 7. Comparison of the engines: seeds 0 to 9 in both, the gap of each measure shown, no threshold.
- [x] 8. Results next to the evaluated weights (`checkpoints/`); those of the proofs in `documentation/features/evaluation-bipede/`; the `results/` folder of the lesson comes with the final weights (milestone 3, D-041).

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | Each robot of the evaluation starts at the posture of its seed, the same as in the window | test: `reset_to` against `episode_start` | ✅ proven on 2026-12-19 (heavy `test_each_robot_can_start_as_the_episode_of_its_seed`, `test_starts_of_the_wrong_shape_are_refused`) |
| 2 | Each measure gives the expected value on made-up movements (steady walk, robot standing still, stepping in place, both feet in the air, sliding foot, crouched or bent robot) | tests of the measures, parametrized | ✅ proven on 2026-12-19 (`test_evaluate.py`: steady walk, limp, 5 cases that are not steps, lift threshold, sliding, both feet up, end of an episode, body, standing robot) |
| 3 | The protocol: seeds 0 to 9 then 100 to 199, policy without noise, ends with the fall of `policy.json`; the verdict on fall and speed | tests with a made-up policy and environment | ✅ proven on 2026-12-19 (first episode only, starts of the seeds, rules of the training, verdict, goal 9/10 and 90/100, policy without noise, diverged simulation) |
| 4 | Native MuJoCo gives the same measures as MuJoCo Warp on the same made-up movement; `--compare` shows the gap on real episodes | test + measure on a trained policy, noted here | ✅ proven on 2026-12-19 (`test_native_mujoco_plays_the_same_episodes`, heavy `test_both_engines_play_the_same_beginning`; `comparison.txt`: within 0.005 m/s on each episode) |
| 5 | Wrong inputs give a clear message: weights, settings file, log, seed, options (EQ-06, EQ-07) | tests | ✅ proven on 2026-12-19 (weights, settings file, logs, seeds, seconds, options, unwritable file: `test_evaluate.py`, `test_plot.py`, `test_make_gif.py`) |
| 6 | The GIF is drawn without a screen, follows the robot, weighs at most 2 MB | heavy test + the GIF of a trained policy, looked at by Antoine | ✅ proven on 2026-12-19 (heavy tests of `test_make_gif.py`; `walk.gif` 1.5 MB, approved by Antoine) |
| 7 | The curves are drawn without a screen from a real log | test + the PNG of a real training, looked at by Antoine | ✅ proven on 2026-12-19 (`test_plot.py`; `training.png`, `episode0.png`, approved by Antoine) |
| 8 | Real measure: the evaluation of `portage-bipede/time-limit/seed1.npz` gives the same falls and speed as `choix-pile/evaluate.py` (within the gap between engines), and its gait as `gait.py` | measure, noted here | ✅ proven on 2026-12-19 (0/10 falls, 1.61 m/s, return 2 047 as `choix-pile/evaluate.py`; right steps 0.51 m 0.40 s as `gait.py`) |
| 9 | The evaluation of 110 episodes takes less than a minute on the Jetson | measure, noted here | ✅ proven on 2026-12-19 (10.1 s for the whole command, 3 runs) |
| 10 | Root and lesson quick and heavy tests, ruff | commands of `dev.md` | ✅ proven on 2026-12-19 (root quick 85, heavy 2; lesson 02 quick 231, heavy 28; ruff) |

Not concerned: accessibility and screen sizes (no interface, the GIF and the PNG are files); access control (local scripts).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — `BipedEnv.reset_to(starts)`: each robot at the posture of its seed, its counters and gait memory at zero (criterion 1)
- [x] Step 2 — The measures, in `evaluate.py`: from the positions and speeds after each action and the end of each episode, every measure of the expected behaviour; tests on made-up movements (criterion 2)
- [x] Step 3 — The protocol in MuJoCo Warp: seeds 0 to 9 then 100 to 199, best action, reward and fall of `policy.json`, the verdict on fall and speed, the screen and the text file; wrong inputs (criteria 3 and 5)
- [x] Step 4 — `--native` (the same episodes in native MuJoCo, as the window) and `--compare` (seeds 0 to 9 in both, the gaps) (criterion 4)
- [x] Step 5 — `plot.py`: the curves of a training from its log, and those of one episode of the evaluation (criterion 7)
- [x] Step 6 — `make_gif.py`: one episode, 8 s, 25 pictures per second, a camera that follows the robot, at most 2 MB (criterion 6)
- [x] Step 7 — Real measures on `portage-bipede/time-limit/seed1.npz`: the protocol against `choix-pile/evaluate.py` and `gait.py`, the duration, the comparison of the engines, the GIF and the curves looked at by Antoine (criteria 4, 6 to 9)
- [x] Step 8 — Documentation (`dev.md`, `context.md`, `architecture.md`, docstrings) and checks (criterion 10)

## Notes / Decisions

- Step 1 (2026-12-19): `BipedEnv.reset_to(starts)` restarts every robot (counters and gait memory at zero), then puts each at its start; only the first start is chosen, an episode that ends goes on with a random start, as in the training. A start of the wrong shape is refused. Heavy tests: the positions are those of `episode_start`, and robot 1 started as episode 3 moves as episode 3 in native MuJoCo (`put_at`, the window) over 0.4 s, within 5e-3 on the angles. Tests: lesson 02 quick 161 passed, heavy 25 passed; root quick 85 passed; ruff.
- Step 2 (2026-12-19): `evaluate.py` holds the measures (`body_measures`, `gait_measures`, `measure`), computed on the CPU from the state before each action and a mask of the actions of each episode. A step is judged when the next one begins (or at the end): its foot must have been in the air at least 0.1 s in one lift, from the lift that carried it in front to the next step; the first step has no length nor duration. Besides the measures of `cadrage.md`, the mean length and duration of the steps of each foot (the limp of task 2c). The threshold of the lift is compared in actions: 5 × 0.02 in float32 gives 0.0999999. Tests on made-up feet (14): steady walk, limp, standing still, shuffling, bounces, tiny steps, stepping in place, threshold of the lift, sliding, both feet in the air, end of an episode, body (speed, crouched, bent), a real robot standing.
  First look, `portage-bipede/time-limit/seed1.npz`, 10 episodes in native MuJoCo: 1.613 m/s (as `choix-pile/evaluate.py`), height 0.949, tilt 0.57° (largest 3.3°), no time with both feet in the air, but 1.54 steps per second, all of the right foot: **the left foot drags**. It rises above 3 cm only 13 % of the time (6.7 cm at most, against 21.7 cm for the right one), in lifts of 2 actions, and slides at 0.83 m/s when it is below 1 cm (the right one: 0.13 m/s); mean sliding 0.74 m/s. `gait.py` counted 3 steps per second because it does not ask for a lift. This is the limp Antoine saw; the thresholds stay provisional until task 4.
  Tests: lesson 02 quick 175 passed; ruff.
- Step 3 (2026-12-19): `python evaluate.py [--weights …] [--out …]` plays seeds 0 to 9, then 100 to 199, each batch together in MuJoCo Warp (`play`), with the best action of the actor and the reward and fall of `policy.json`; only the first episode of each robot is kept (BipedEnv starts another one at once). A diverged simulation stops the evaluation (`BipedEnv` gives a final observation of zeros, which a real one never is). Verdict for now: no fall, 0.5 to 1.0 m/s; goal 9/10 and 90/100 (the rate of RM-05 on the 100 others, as lesson 01 asks 95/100 for 10/10). Lines of the first 10 episodes, the mean of each group, the goal; written in `policy.evaluation.txt` next to the weights (replaced at each evaluation: it is computed from the weights). `biped.py`: `fall_of` became `rules_of`, which reads the reward too (unknown names and impossible values refused the same way).
  On `portage-bipede/time-limit/seed1.npz`: 0/10 and 0/100, every episode "faster than 1.0 m/s" (1.61 m/s, no fall, return 2 048, the same as native MuJoCo at step 2); 10.5 s for the whole command.
  Tests (fake robots on the CPU): first episode only, starts of the seeds, rules of the training, diverged simulation, verdict, goal 9/10 and 90/100, the command and its file, the policy without noise, wrong weights, missing weights, wrong settings file, unwritable result; settings files without a reward part refused. Tests: lesson 02 quick 198 passed; root quick 85 passed; ruff.
- Step 4 (2026-12-19): `play_native` plays the same episodes one after the other in native MuJoCo on the CPU (`act_once`, as the window), with the rules of `BipedEnv.step` for one robot (fall, reward with the terms of the walk, penalty); `--native` runs the protocol with it, without starting the GPU (`policy.native-evaluation.txt`); `--compare` plays seeds 0 to 9 in both engines and shows, for each measure, the mean in each engine, the gap and the largest gap of one episode (`policy.comparison.txt`). The two options cannot go together.
  `--compare` on `portage-bipede/time-limit/seed1.npz` (18 s): speed 1.612 against 1.613 m/s (largest gap of an episode 0.008), distance 25.76 against 25.78 m, steps 1.52 against 1.54 per second, sliding 0.737 against 0.740 m/s, return 2 046.9 against 2 047.2 (native: the 2 047.0 of `choix-pile/evaluate.py`), no fall in either. Height, tilt and the steps of the right foot within 0.05.
  Tests: the same made-up movement gives the same episodes and measures in both players; the native reward follows the rules of the training (points, penalty); a diverged native simulation stops; `--native` never starts the GPU; `--compare` plays 0 to 9 in both and writes its table; heavy: both engines play the same first 0.4 s with an untrained policy (within 5e-3). Tests: lesson 02 quick 204 passed, heavy 26 passed; root quick 85 passed; ruff.
- Step 5 (2026-12-19): `python plot.py [--log …]` draws a training from its log (`policy.training.png`): mean reward per action, length of the episodes in seconds, share of the ended episodes that ended by a fall (a gap where none ended), against millions of actions. `python plot.py --episode N [--seconds S] [--weights …]` plays episode N in native MuJoCo (`play_native`, the rules of the training) and draws its first S seconds (4 by default, at most 16; `policy.episodeN.png`): forward speed with the band of the walk (0.5 to 1.0 m/s), height of the pelvis with the standing height, height of each foot with the 3 cm of a lifted foot. matplotlib with Agg: no window.
  Tried on the log of `reglages-recompense/defaults/seed1.csv` and on episode 0 of `portage-bipede/time-limit/seed1.npz` (4.8 s): the picture of the episode shows the limp at once, the right foot up to 21 cm at each step, the left one mostly under 3 cm; the pelvis goes down about 12 cm at each step of the right foot.
  Tests (20): the curves of a training (share of falls, no episode ended), the picture next to its log or elsewhere, wrong logs (empty, not a log, no line, missing columns, not a number, short line, not text), no log, the curves of an episode (time, speed, height, feet, an episode that ended sooner), the episode played with the rules of the training, no weights, options that do not go together, impossible seconds. Tests: lesson 02 quick 224 passed; root quick 85 passed; ruff.
- Step 6 (2026-12-19): `python make_gif.py [--seed N] [--seconds S] [--weights …] [--out …]` plays an episode in native MuJoCo, without a screen (EGL), and draws a picture every 40 ms with the camera "side" of `biped.xml`, which follows the robot; it stops at a fall by the rules of the training (the last picture shows the fall), and warns above 2 MB. Pictures of 480 × 270 gave 1.9 MB for 8 s, too close to the limit: 400 × 225 gives 1.5 MB (200 pictures, 5.8 s to draw), episode 0 of `portage-bipede/time-limit/seed1.npz`. 16 s go over 2 MB: the warning says so.
  Tests: heavy, in a process without a screen: the walk of the port lasts 8 s and stays under 2 MB; an untrained robot stops at its fall (one picture every 40 ms, and the fall); quick: a file that is not a GIF, missing weights, impossible seconds or seed. Tests: lesson 02 quick 228 passed, heavy 28 passed; root quick 85 passed; ruff.
- Step 7 (2026-12-19), real measures on `portage-bipede/time-limit/seed1.npz` (no settings file: the rules of the lesson, those of its training), results in `evaluation-bipede/`:

  | Measure | `evaluate.py` (MuJoCo Warp) | `--native` | `choix-pile/evaluate.py` (native) | `gait.py` (native, step 5 of 2c) |
  |---|---|---|---|---|
  | Falls, seeds 0 to 9 | 0/10 | 0/10 | 0/10 | — |
  | Falls, seeds 100 to 199 | 0/100 | 0/100 | — | — |
  | Speed (m/s) | 1.61 | 1.61 | 1.614 | — |
  | Return, seeds 0 to 9 | 2 047 | 2 047 | 2 047.0 | — |
  | Steps per second | 1.55 (lifted only) | 1.54 | — | 3.04 (no lift asked) |
  | Steps of the right foot | 0.51 m, 0.40 s | 0.51 m, 0.40 s | — | 0.51 m, 0.41 s |
  | Duration of the command | 10.1 s (9.8 to 10.6, 3 runs) | 130 s | — | — |

  Every episode fails for now, "faster than 1.0 m/s": the robot of the port goes as fast as it can, task 5 asks for a target speed. `comparison.txt`: the two engines within 0.005 m/s, 0.077 m and 2.6 points of return on each episode (criterion 4). `walk.gif`: 8 s, 1.5 MB (criterion 6). `training.png`, `episode0.png` (criterion 7).
  Found while drawing `training.png`: the curve of the episode length went up to 90 s after 42 M actions. The training of the port collapsed there (936 of the 1 024 robots fell in one collection, mean reward from 2.56 to 1.58, recovered by 43.3 M); the robots then start again together and end together, 16 s later, and most collections of 64 actions see no end: the length estimated collection by collection (all the actions shared between the ends) gave nonsense. `plot.py` now adds the actions and the ends over 13 collections, the last 16 s of each robot (as many as an episode lasts at most, read from `num_envs` in the log): the curve stays at 16 s and shows the collapse. Tests: lesson 02 quick 231 passed, heavy 28 passed; root quick 85 passed; ruff.
  Looked at by Antoine on 2026-12-19: `walk.gif`, `training.png` and `episode0.png` approved.
- Step 8 (2026-12-19): decision D-043 in `architecture.md` (the evaluation of lesson 02, its goal 9/10 and 90/100, the step with a lift, provisional numbers), the structure of lesson 02; `dev.md` (the commands of the three tools), `context.md` (what lesson 02 does, its results files, the measure of the port), the docstring of `biped.py`. The text of the lesson stays for milestone 3. Tests: root quick 85 passed, heavy 2 passed; lesson 02 quick 231 passed, heavy 28 passed; ruff (criterion 10).
- Validation (2026-12-19), independent review: no security flaw. Fixed: (1) the alternation of the feet was not measured, only the total of the steps: `left_steps_per_second` and `right_steps_per_second` are given and shown (the robot of the port: 0.00 and 1.55, its limp in two numbers); (2) a step whose foot landed just before passing the other one by 0.10 m was lost: the lift of a step is now the longest one of its foot since the previous step, the one going on included; (3) `STEP_GAP` came from the default of the reward: the measure has its own constant, so that a change of the reward cannot change it (EQ-05); (4) `make_gif.py --seconds 0.005` drew no picture and stopped with a Python trace: `--seconds` asks for one action (0.02 s) at least; (5) a log with 0 actions or nan stopped `plot.py` with a trace: clear message; (6) `--out` must end with `.txt` for `evaluate.py` (it could replace the weights) and `.png` for `plot.py`. New tests: the steps of each foot, a foot that drags at one step, a foot that lands just before passing in front, the names of the files, the short seconds, the wrong logs. The results of `evaluation-bipede/` were measured again (the same falls, speed and return; left 0.00 and right 1.55 steps per second). Tests: lesson 02 quick 240 passed, heavy 28 passed; root quick 85 passed; ruff.
- For task 4 (noted at the validation): the sliding counts the speed of the middle of the sole while its lowest corner is under 3 cm; a foot that rolls on its toe, or swings just above the ground, gives some sliding even in a good walk. To measure with the data in front of us: the speed of the lowest point, and a contact under about 5 mm.
