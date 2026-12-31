# Feature: Check on the Jetson — full training and reproducibility

**Status**: ✅ Done on 2026-12-31 (plan validated by Antoine the same day)
**Priority**: normal
**Milestone**: 3 — Lessons 01 and 02 published — first version
**Requirements covered**: EF-07 (run the training and the evaluation again, comparable results; the option for GPUs with less memory exists and is said in the pages, not run again: answer 3), EQ-10 (approximate reproducibility), EQ-08 (a second run overwrites nothing by accident), EQ-12 (real duration given), RM-04 (command, seed, versions, hardware, duration)
**Depends on**: none (lesson 02 and the section *Setup* are done)

## Description

Run each lesson as a reader would, on the Jetson, from a copy of the repository without the files of earlier runs: the commands of the page, in their order, then compare what they give with what the page says. The rate of lesson 02 (D-050) is already measured (`features/lecon-02.md`, step 2): it is not measured again here.

## Goal

Before `v1.0`, be sure that a reader who follows a lesson gets the results it promises (EF-07, EQ-10).

## Impacted files

- Read and run: `lessons/00-…/`, `lessons/01-…/`, `lessons/02-…/` (their `README.md`, scripts and tests), in a copy made with `rsync --exclude checkpoints` in the scratchpad; the copy is never versioned.
- Written: this sheet (Notes: the commands, durations and figures).
- Changed only if a gap is found: a sentence of a lesson page (a number, a duration), with Antoine's agreement; a bug becomes a task of its own (`/kit:bug`). Changed after step 4: the page of lesson 00 (the command of the example of Stable-Baselines3) and `rules.md` (the exception of lesson 00).

## Expected behaviour

- Lesson 00: every command of the page runs and prints what the page shows (within the GPU's small differences), its quick and heavy tests pass.
- Lesson 01: `python pendulum.py train` with its default seed, run twice, then `python evaluate.py`: the page says the same seed gave exactly the same weights on this Jetson; the results must match (EQ-10: mean time to get upright within ±10 %, successes within 1).
- Lesson 02: `python biped.py train --preset walk` then `python evaluate.py --weights checkpoints/walk.npz --behaviour walk`, as the page gives them: the walk is reached and its figures are within EQ-10 of the page; the other presets are covered by D-050.
- Nothing of the copy's reference files (`results/`, `policies/`, `policy.npz`) changes (EQ-08, rule on the outputs of the commands), except the `results/` of lesson 00, whose scripts write there (an exception kept by Antoine, step 4).

### Edge cases

- A training fails with its own seed (lesson 02 can: D-050): it is noted, not hidden; the page already says what to do.
- Antoine's `checkpoints/` of lesson 02 are never touched: everything runs in the copy.
- Two trainings at once lengthen both: the durations compared with the page come from trainings run alone.

## Open questions (Questions ouvertes)

- [x] 1. Lesson 01: two trainings with the default seed (about 4 minutes), or one only, since the page already says "exactly the same weights"? Proposal: two, as for lesson 02. **Answer (Antoine, 2026-12-31)**: two.
- [x] 2. Lesson 02: the walk alone (about 7.5 minutes), since the other presets were trained twice on 2026-12-27? Proposal: the walk alone. **Answer**: the walk alone.
- [x] 3. `--num-envs 256`: full trainings, or a shorter training that only shows the option works? **Answer**: neither; Antoine sees no use in it. The option exists in both lessons and the pages say it (EF-07); it is not run again here (lesson 01 measured it in milestone 2).
- [x] 4. The heavy tests of the three lessons (`python -m pytest -m heavy`): run here, or at the `v1.0` delivery? Proposal: here, once; the delivery runs them again. **Answer**: yes.
- [x] 5. If a figure of a page differs but stays within EQ-10: leave the page as it is (no lesson is frozen before `v1.0`, RM-02, but lesson 00, published in `v0.1`, reports its changes; either way, rewriting a number for a small GPU difference adds nothing)? Proposal: leave it, note it here. **Answer**: yes.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | The copy holds no output of an earlier run, and its reference files are unchanged at the end | `rsync --exclude checkpoints` then, at the end, `diff -r` of `results/`, `policies/`, `policy.npz` against the repository | ✅ proven on 2026-12-31 (step 4): only `results/speed.csv` of lesson 00 changed, the exception kept by Antoine |
| 2 | Lesson 00: the commands of the page run and print what it shows; quick and heavy tests pass | Each command run in the copy, outputs compared with the page, in Notes | ✅ proven on 2026-12-31 (step 1) |
| 3 | Lesson 01: the training with the default seed, run again, gives results within EQ-10 of the page, and its duration is close to the one given | `pendulum.py train`, `evaluate.py`, the figures and durations in Notes | ✅ proven on 2026-12-31 (step 2) |
| 4 | Lesson 02: the walk trained with the command of the page is reached and within EQ-10 of the page, in about the duration given | `biped.py train --preset walk`, `evaluate.py --behaviour walk`, in Notes | ✅ proven on 2026-12-31 (step 3) |
| 5 | Heavy tests of the three lessons pass on the Jetson | `python -m pytest -m heavy` in each lesson of the copy | ✅ proven on 2026-12-31: 3, 17 and 31 passed (steps 1 to 3) |
| 6 | Each gap with a page is noted, with its decision (left, sentence changed, or bug) | Notes of this sheet | ✅ proven on 2026-12-31: the gaps of steps 1 to 4 in Notes, each with its decision |

Not applicable: EQ-11 (milestone 4); EQ-13 (no new picture).

## Implementation plan (Plan d'implémentation)

Each step ends with a stop for Antoine's check. Every command runs in the copy, from the folder the page says, with the environment of *Setup*; one training at a time.

- [x] Step 1 — The copy and lesson 00: `rsync -a --exclude checkpoints --exclude __pycache__` of the repository into the scratchpad; the commands of the page of lesson 00 (`01_model.py` to `07_render_gif.py`, in order), outputs compared with the page; its quick and heavy tests (criteria 1 start, 2, 5)
- [x] Step 2 — Lesson 01: `python pendulum.py train` twice (the second keeps the first as `policy.previous.npz`), the two weights compared, `python evaluate.py` on each, figures and durations compared with the page (EQ-10); its heavy tests (criteria 3, 5)
- [x] Step 3 — Lesson 02: `python biped.py train --preset walk`, then `python evaluate.py --weights checkpoints/walk.npz --behaviour walk`, compared with the page (EQ-10, duration); its heavy tests (criteria 4, 5)
- [x] Step 4 — End: `diff -r` of the reference files of the copy against the repository; every gap noted with its decision (left as it is within EQ-10, a sentence to change with Antoine's agreement, or a bug); criteria proven (criteria 1, 6)

## Notes / Decisions
- Step 1 (2026-12-31), the copy and lesson 00.
  - The copy: `rsync -a --exclude checkpoints --exclude __pycache__ --exclude .git --exclude .pytest_cache` of the repository at `ba7cefa` into the scratchpad (585 MB, no `checkpoints/` folder in it). The environment is the one of the Jetson (`warp_torch`), whose versions equal the `requirements-jetson.txt` of the three lessons (checked on 2026-12-30 in `installation-lecons.md`); the commands of *Setup* in a new environment are left to Antoine (backlog). `python check_setup.py`: "OK: … Your setup is ready."
  - `01_model.py`, `02_simulate_cpu.py` (the lines shown and the period, 1.417 s against 1.418 s, 0.1 %), `06_zero_copy.py` and `07_render_gif.py` (125 frames, 271 KB): the same lines as the page, to the last digit.
  - `03_pytorch_tensors.py`: the heights the same; 10 million angles in 1.9 ms at the first call and 1.1 ms at the second (page: 2.7 and 1.2 ms). `04_warp_one_pendulum.py`: 9.7 s (page 10.0 s), largest difference 6.9e-07 rad, as the page. `05_warp_many_pendulums.py`: 16 384 pendulums in 9.24 s with the loop and 3.43 s with the graph, 11 925 669 steps/s (page: 9.22 s, 3.48 s, 11 777 700); the other rows within 2 % too. Times measured on the GPU, not results of a training: left as they are (answer 5), the 2.7 ms of a first call being the time to load GPU code, which varies.
  - Tests in the lesson's folder: `python -m pytest`, 8 passed; `python -m pytest -m heavy`, 3 passed (12 s).
  - Not run: `python -m mujoco.viewer --mjcf=pendulum.xml` (a window), left to Antoine; the pieces of Python in *Concepts* are examples, not commands (the one of Stable-Baselines3 uses Stable-Baselines3 and Gymnasium, which `requirements-jetson.txt` does not hold; the page gives the versions it was run with, not that they must be installed apart: a small gap, for step 4).
  - ⚠️ Gap with the rule of `rules.md` on the outputs of the commands (written on 2026-12-30, after lesson 00): three scripts of the page write into the lesson's `results/`. `04_` writes `results/angle_mujoco_vs_warp.png` and `07_` `results/pendulum.gif`, byte for byte the same as those of the repository; `05_` writes `results/speed.csv`, whose times change at each run (the copy's file now differs from the repository's). A reader who runs the lesson changes a versioned file. Decision to take with Antoine (step 4, or a fix of its own).
- Step 2 (2026-12-31), lesson 01, in its folder of the copy, one training at a time, nothing else running.
  - `python pendulum.py train`, twice (seed 1, 1 024 pendulums, 305 updates, 19 988 480 actions): 104 s each (page: 101 s, then 105 s), final mean reward 0.897, noise 0.16, 192 685 actions per second (page: about 197 000). The second training kept the first as `policy.previous.npz`, as the page says.
  - The weights: the two trainings and the `policy.npz` of the lesson are the same, to the last bit (largest difference 0.0 on every array). The logs: equal to `results/training.csv` on every column but `seconds` (the time, 103.9 s against 101.3 s at the end). The page's sentence "Run again with the same seed, on this Jetson and with these versions, the training gave exactly the same weights" is still true.
  - `python evaluate.py` on each: seeds 0 to 9, 10/10, 4.01 s on average, 4.58 s at most, reward 0.702; seeds 100 to 199, 100/100, 3.74 s, 5.00 s, 0.728: the table of the page, exactly (EQ-10 met with no gap).
  - `python plot.py`: writes `checkpoints/policy.training.png`, as the page says.
  - Tests in the lesson's folder: `python -m pytest`, 121 passed; `python -m pytest -m heavy`, 17 passed (56 s).
  - Not run: `python pendulum.py render` (a window), left to Antoine.
- Step 3 (2026-12-31), lesson 02, in its folder of the copy, nothing else running.
  - `python biped.py train --preset walk` (seed 4, 1 024 bipeds, 762 updates, 49 938 432 actions): **437 s** (page: 450 s), about 114 000 actions per second (page: about 111 000), final reward per action 2.911, episodes of 910 actions, noise 0.10; no diverged simulation in the log. It wrote `checkpoints/walk.npz`, `walk.json` and `walk.csv`; the settings saved are those of `policies/walk.json`, all equal.
  - The weights differ from those of `policies/walk.npz` (largest difference 2.9): on the GPU, two trainings of the biped are never the same (D-050), unlike the pendulum of lesson 01.
  - `python evaluate.py --weights checkpoints/walk.npz --behaviour walk`: seeds 0 to 9, 10/10, 0.76 m/s, 2.62 steps/s (1.31 of each foot, 0.40 m, 0.38 s), pelvis 0.94, tilt 1.6° (4.8° at most), sliding 0.04 m/s, return 2 356; seeds 100 to 199, 100/100, the same means, feet together 1 %. Goal reached. Against the page (10/10, 100/100, 0.77 m/s, 1.31 per second of 0.39 m in 0.38 s, 90 %, 1.7° and 6.6°, 2 295): speed −1.3 %, successes the same, EQ-10 met. Pelvis 94 % and return 2 356, as both trainings of 2026-12-27 (0.94, 2 358 and 2 354): left as they are (answer 5), the page saying that "the same seed does not give the same robot twice" (*Training*).
  - `python plot.py --log checkpoints/walk.csv`: writes `checkpoints/walk.training.png`, as the page says.
  - Tests in the lesson's folder: `python -m pytest`, 412 passed; `python -m pytest -m heavy`, 31 passed (61 s). `MUJOCO_LOG.TXT` (ignored by git) grows during the tests, from the unstable simulations they make on purpose; not a reference file.
  - Not run: `python biped.py render` (a window), left to Antoine.
- Step 4 (2026-12-31), the copy against the repository: `diff -rq`, without `checkpoints/`, the caches, `MUJOCO_LOG.TXT` and `documentation/` (changed in the repository since the copy). One file differs: `lessons/00-…/results/speed.csv`, written again by `05_` with the times of today. Every other file of `results/`, `policies/` and `policy.npz` of the three lessons is the same, byte for byte, `04_` and `07_` having written theirs with the same bytes. The outputs of lessons 01 and 02 went into their `checkpoints/`, created by the commands. The page of lesson 00 says it ("the files of `results/` are written again", *Results*), but the rule of `rules.md` on the outputs of the commands forbids it. Decisions asked of Antoine.
  - Decisions of Antoine (2026-12-31): the scripts of lesson 00 keep writing into its `results/`, an exception written in the rule of `rules.md` on the outputs of the commands (lesson 00 was published before the rule, and its page says it). The example of Stable-Baselines3 gets one sentence with the command that installs its two packages, `pip install stable-baselines3==2.9.2 gymnasium==1.4.0`, the versions it was run with; reported in the lesson's changes (RM-02, missing information). The command itself was not run here (installs are made by Antoine).
  - The other gaps, left as they are (answer 5): the times of `03_` to `05_` of lesson 00; the pelvis (94 % against 90 %) and the return (2 356 against 2 295) of the walk trained again.
- Validation (2026-12-31): ruff and the 104 quick tests passed; the copy compared again with the repository (only `results/speed.csv` of lesson 00); no critical review, the diff being prose only. Points left to Antoine: the command of Stable-Baselines3 was not tried (installs are his), added to the task "Check the pinned versions", then tried by him the same day (below); the commands that open a window (`python -m mujoco.viewer --mjcf=pendulum.xml`, `python pendulum.py render`, `python biped.py render`), to run by him.
- After the validation (2026-12-31), run by Antoine:
  - `python biped.py render` in his own clone: it stops with its message, since his `checkpoints/` holds other weights (`exp1.npz`), and asks for `--weights`: the behaviour the page describes.
  - Stable-Baselines3, in a new environment (`~/venvs/humanoid-essai`, the commands of *Setup* of lesson 00): `pip freeze` before and after `pip install stable-baselines3==2.9.2 gymnasium==1.4.0` shows 4 packages added (`cloudpickle` 3.1.3, `Farama-Notifications` 0.0.6, `gymnasium` 1.4.0, `stable_baselines3` 2.9.2) and none of the lesson changed; `python check_setup.py` still OK. The example of the page, with a `print` of its score, gave −105.3 ± 75.6 (page: −234.5). The same saved model evaluated three more times: −153.1 ± 116.9, −133.6 ± 103.9, −116.6 ± 108: the 10 test episodes of `evaluate_policy` on `gym.make("Pendulum-v1")` start at random angles, without a seed, so the score changes at each run. One sentence added to the page of lesson 00 with these figures, reported in its changes (RM-02, missing information). The duration of this training was not measured (page: 99 s).

