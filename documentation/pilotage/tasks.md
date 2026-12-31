# Tasks

> SHORT file (< 150 lines), reread at every session. The details of finished tasks and bugs go to the `features/` sheet or to `archive/YYYY.md` during `/kit:finish`.

## 🟡 In progress (En cours)

<!-- One task at a time. Format:
- <Title> — see `documentation/features/<name>.md`
  - [ ] Step 1 — …
-->
- Check on the Jetson: full training, EQ-10 reproducibility — see `documentation/features/verification-jetson.md`
  - [x] Step 1 — The copy and lesson 00: commands of the page, quick and heavy tests
  - [x] Step 2 — Lesson 01: two trainings, evaluations, heavy tests
  - [x] Step 3 — Lesson 02: the walk trained and evaluated, heavy tests
  - [x] Step 4 — End: reference files unchanged, gaps noted, criteria proven

## 🐛 Open bugs (Bugs ouverts)

<!-- Format:
- [ ] 🐛 <short title> — found on YYYY-MM-DD — priority: high|normal|low
  - Symptom:
  - Likely files:
  - Plan: 1. … 2. …
-->

## 🔵 Backlog (prioritized)

### Milestone 3 — Lessons 01 and 02 (first version)
- [ ] Check the pinned versions before freezing the lessons: vulnerabilities and broken installs only (D-036); try lesson 01 in a new environment and make its lock file there; the commands of the sections *Setup* run in a new environment, copied as they are, before `v1.0` (by Antoine, once everything is written); in a new environment too, the command of the example of Stable-Baselines3 of lesson 00 (`pip install stable-baselines3==2.9.2 gymnasium==1.4.0`), what it adds or changes, and `check_setup.py` after it — milestone: 3
- [ ] `v1.0` delivery (`/kit:livrer`), lessons frozen; the repository becomes public (D-032): new security audit just before, then the clone command of the guide tried without a GitHub account; `--branch v0.1` of `INSTALL.md` (step 3) moved to `v1.0`, since `v0.1` has neither lesson 01 nor lesson 02, which the section *Setup* sends to — milestone: 3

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
| 2026-12-17 | PPO written by hand in PyTorch: the motorized pendulum swings up and stays upright, 100 % of the episodes with 3 training seeds (D-038, D-039) |
| 2026-12-18 | Port of the biped to MuJoCo Warp and PyTorch with the hand-written PPO: no fall in 30 episodes, mean return 2 060 (RSL-RL 1 960), 5.5 min per training; time limit separated from the fall (D-040) |
| 2026-12-19 | Reward and fall settings of the biped as options of `train`, kept in `policy.json`; three terms of the walk, off by default: steps, lifted feet, alike steps (D-042) |
| 2026-12-19 | Evaluation of the biped: protocol RM-03 in MuJoCo Warp in 10 s, every measure of the walk (steps of each foot), `--native`, `--compare`, curves and GIF without a screen (D-043) |
| 2026-12-22 | Gallery of behaviours of lesson 02: fall, stand, limp, walk, run, each from a named preset, judged by `evaluate.py --behaviour` (D-045, D-046) |
| 2026-12-22 | JAX training of the biped moved from `scripts/` to `jax-examples/biped/`, with its policy; `scripts/` removed (D-047) |
| 2026-12-23 | Optional section *References* in the lesson template, `lessons/README.md` and the structure test, at the end of a lesson (RM-01, D-049) |
| 2026-12-27 | Lesson 01, the text: introduction to reinforcement learning, PPO explained on the pendulum, results, two real failures, *References*; 23 glossary terms; lesson 01 "Available" (D-051, D-052) |
| 2026-12-30 | Lesson 02, the text: the biped learns to walk; five policies given in `policies/` (D-041 lifted), the reward and the loss term by term, the mirror loss, five failures with pictures and GIFs, reproducibility measured; 11 glossary terms; lesson 02 "Available" |
| 2026-12-31 | A section *Setup* in every lesson, right after *Goal* (RM-01 revised): the commands, and whether the environment is that of other lessons; lessons 00, 01, 02 and the template; D-053 withdrawn, a light test kept |
