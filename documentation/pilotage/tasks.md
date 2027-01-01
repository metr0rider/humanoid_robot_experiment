# Tasks

> SHORT file (< 150 lines), reread at every session. The details of finished tasks and bugs go to the `features/` sheet or to `archive/YYYY.md` during `/kit:finish`.

## 🟡 In progress (En cours)

<!-- One task at a time. Format:
- <Title> — see `documentation/features/<name>.md`
  - [ ] Step 1 — …
-->


## 🐛 Open bugs (Bugs ouverts)

<!-- Format:
- [ ] 🐛 <short title> — found on YYYY-MM-DD — priority: high|normal|low
  - Symptom:
  - Likely files:
  - Plan: 1. … 2. …
-->
- [ ] 🐛 Commands of lessons 01 and 02 write into `results/`; `biped.py -h` names the wrong training — found on 2027-01-01 (`/kit:livrer` v1.0) — priority: high (blocks `v1.0`)
  - Symptom: reproduced in a copy without `checkpoints/`: `draw_angles.py --out results/angles.png`, `make_gif.py --out results/swing_up.gif`, `plot.py --log results/training.csv --out results/training.png` (lesson 01) and `plot.py --log results/walk.csv` (lesson 02) write into `results/` (same bytes with these versions); the messages of both `plot.py` give the same commands; `biped.py -h` and its message without weights call `train` without preset "the training of the lesson"; in lesson 02, `plot.py --out checkpoints/…` fails when `checkpoints/` is missing
  - Likely files: `lessons/01-…/README.md`, `lessons/01-…/plot.py`, `lessons/02-…/README.md`, `lessons/02-…/plot.py`, `lessons/02-…/biped.py`; a new root test
  - With it (Antoine, 2027-01-01): the weights of `glide/seed1` copied into lesson 02 (D-009), the machine paths of `features/choix-pile/results/`, three glossary terms (Ratio, Collection, Update; "judge" is only the name of a step), the tree of `lessons/README.md`, Q4 closed
  - Cause: the rule on the outputs of the commands was written on 2026-12-30, with lesson 02; the text of lesson 01 (2026-12-27) was never checked against it, and `plot.py` draws next to the log it reads when `--out` is not given; no test read the commands of the pages.
  - Plan (validated by Antoine on 2027-01-01):
    - [x] 1. Failing tests: `tests/test_lesson_commands.py` (8 commands found, in the pages and the script messages of lessons 01 and 02); in lesson 02, `plot.py --out` into a missing folder, and the help and message of `biped.py` naming `--preset walk`
    - [x] 2. The fixes: commands into `checkpoints/`, where the pictures of the pages come from said in words; `plot.py` of lesson 02 makes the folder of `--out`; `biped.py`; `rules.md`; each command run again in a copy without `checkpoints/`
    - [x] 3. The weights of `glide/seed1` copied into lesson 02 as `policies/foot-behind.npz` and `.json` (not `failures/`: only `policies/` sends the outputs of a command to `checkpoints/` by itself), the same bytes as the gallery; the two commands of the page use them; `test_the_policies_of_the_lesson_can_be_read` reads them. Replayed in a copy without `checkpoints/`: the PNG equal to `results/foot-behind.png` but for its title (the name of the weights, rows 4 to 22 of 700); the GIF differs from `results/foot-behind.gif` by 167 pixels of 6.75 million, as the GIF made from the gallery's own file (270) and two GIFs made one after the other: the drawing of the GIF is not the same to the bit from one run to the next, with or without the copy
    - [x] Validation (2027-01-01, `kit:critique`): `plot.py --log results/training.csv --out checkpoints/training.png` of lesson 01 failed alone in a fresh clone (no folder made; step 2 had run `draw_angles.py` first in the same copy, which made it): fixed in `plot.py` with its test; `test_lesson_commands.py` also reports a path outside the lesson (`../`, `/`, D-009) and `./results/`, and `tests/README.md` says what it cannot see. Replayed, each alone in a fresh copy of its lesson, the 25 commands of the pages of lessons 01 and 02 but the trainings, the windows and the helps: every command that writes wrote into `checkpoints/`, no lesson folder changed; those that stop say why (a training to do first, `<name>` to replace, `check_setup.py` from the root)
    - [x] 4. The paths of `choix-pile/results/` (`<repository>`, noted in `choix-pile.md`), the tree of `lessons/README.md` (`policy.npz`, `policies/`, `presets/`, `checkpoints/`), Q4 closed with the thresholds of `--behaviour walk`, the glossary (Collection, Ratio, Update: 83 → 86 terms)

## 🔵 Backlog (prioritized)

### Milestone 3 — Lessons 01 and 02 (first version)
- [x] Review of lessons 00, 01 and 02 by people outside the project, before they are frozen (cadrage, "Readable lessons", confirmed on 2026-12-17); done by Antoine: the review is good (2027-01-01) — milestone: 3
- [ ] `v1.0` delivery (`/kit:livrer`), lessons frozen; the repository becomes public (D-032): new security audit just before (pillow 13.0.0 kept with `CVE-2026-137940`, risk accepted on 2026-12-31, D-054: read the advisory itself; take a fixed version if one exists, otherwise one sentence in `INSTALL.md` says why the tutorial is not affected), then the clone command of the guide tried without a GitHub account; `--branch v0.1` of `INSTALL.md` (step 3) moved to `v1.0`, since `v0.1` has neither lesson 01 nor lesson 02, which the section *Setup* sends to — depends on: the outside review (done) — milestone: 3

### Milestone 4 — x86 PCs (`v1.1`, after the opening)
- [ ] x86 compatibility (PC Ryzen 7 7700X + RTX 4070 Ti): installation, `check_setup.py`, evaluation and short training of each lesson, x86/WSL2 guide — EQ-11 — milestone: 4 — D-018, D-034

### Milestone 5 — Exploring MuJoCo 4 (`v1.2`)
- [ ] Evaluate MuJoCo 4.x and MuJoCo Warp 4.x (MuJoCo 4.1.0, `mujoco-core`, `mujoco-studio` found 2026-12-15 in a `--upgrade brax` dry run): changes, effect on the pinned versions of the lessons — milestone: 5 — D-036, D-011

### Milestones 6 to 10 — Lessons 03 to 07 (after `v1.2`, D-044; one sheet each, made with `/kit:feature` when the milestone opens)
- [ ] Lesson 03: RSL-RL on the 2D biped, compared with the hand-written PPO — milestone: 6 — EF-11
- [ ] Lesson 04: the biped in 3D (more joints and motors, free to fall sideways), straight then turning — milestone: 7 — EF-12
- [ ] Lesson 05: the jump of the 3D biped, in place, forward, onto an object — milestone: 8 — EF-13
- [ ] Lesson 06: an arm with a two-finger gripper fixed to a table grabs simple objects; check the gripper contacts first — milestone: 9 — EF-14
- [ ] Lesson 07: the 3D biped on uneven ground of many kinds; check height fields in MuJoCo Warp first — milestone: 10 — EF-15

## ✅ Recently done (Terminées récemment)

| Date | Task |
|---|---|
| 2026-12-19 | Reward and fall settings of the biped as options of `train`, kept in `policy.json`; three terms of the walk, off by default: steps, lifted feet, alike steps (D-042) |
| 2026-12-19 | Evaluation of the biped: protocol RM-03 in MuJoCo Warp in 10 s, every measure of the walk (steps of each foot), `--native`, `--compare`, curves and GIF without a screen (D-043) |
| 2026-12-22 | Gallery of behaviours of lesson 02: fall, stand, limp, walk, run, each from a named preset, judged by `evaluate.py --behaviour` (D-045, D-046) |
| 2026-12-22 | JAX training of the biped moved from `scripts/` to `jax-examples/biped/`, with its policy; `scripts/` removed (D-047) |
| 2026-12-23 | Optional section *References* in the lesson template, `lessons/README.md` and the structure test, at the end of a lesson (RM-01, D-049) |
| 2026-12-27 | Lesson 01, the text: introduction to reinforcement learning, PPO explained on the pendulum, results, two real failures, *References*; 23 glossary terms; lesson 01 "Available" (D-051, D-052) |
| 2026-12-30 | Lesson 02, the text: the biped learns to walk; five policies given in `policies/` (D-041 lifted), the reward and the loss term by term, the mirror loss, five failures with pictures and GIFs, reproducibility measured; 11 glossary terms; lesson 02 "Available" |
| 2026-12-31 | A section *Setup* in every lesson, right after *Goal* (RM-01 revised): the commands, and whether the environment is that of other lessons; lessons 00, 01, 02 and the template; D-053 withdrawn, a light test kept |
| 2026-12-31 | Check on the Jetson (EF-07, EQ-10): lessons 00, 01 and 02 run again as a reader would, in a clean copy; lesson 01 gives its weights to the bit, the walk of lesson 02 within EQ-10; lesson 00 keeps its outputs in `results/` (exception), its example of Stable-Baselines3 completed |
| 2026-12-31 | Pinned versions checked (EQ-03): a new environment made with the commands of *Setup* runs the three lessons; their lock files made again there (Pygments 2.21.1); audit: `CVE-2026-137940` of pillow 13.0.0, no fix, risk accepted (D-054) |
