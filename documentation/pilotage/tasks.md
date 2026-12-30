# Tasks

> SHORT file (< 150 lines), reread at every session. The details of finished tasks and bugs go to the `features/` sheet or to `archive/YYYY.md` during `/kit:finish`.

## 🟡 In progress (En cours)

<!-- One task at a time. Format:
- <Title> — see `documentation/features/<name>.md`
  - [ ] Step 1 — …
-->
- Lesson 02, the text — see `documentation/features/lecon-02.md`
  - [x] Step 1 — Policies of the lesson in `policies/`, used by default; evaluations, GIFs, curve
  - [x] Step 2 — Reproducibility: each preset trained twice again
  - [x] Step 3 — Test of the pieces of code of the page
  - [x] Step 4 — The five new papers read in full
  - [x] Step 5 — Text: Goal, Concepts, The robot, The environment, Training
  - [x] Step 6 — Text: Results, What went wrong, Going further, References
  - [x] Step 7 — Glossary
  - [x] Step 8 — Each command of the page run; numbers and notions listed
  - [x] Step 9 — `dev.md`, `architecture.md`, ruff, all the tests
  - [x] Step 10 — Antoine's review and approval; root README "Available"

## 🐛 Open bugs (Bugs ouverts)

<!-- Format:
- [ ] 🐛 <short title> — found on YYYY-MM-DD — priority: high|normal|low
  - Symptom:
  - Likely files:
  - Plan: 1. … 2. …
-->

## 🔵 Backlog (prioritized)

### Milestone 3 — Lessons 01 and 02 (first version)
- [ ] Each lesson: a short section to set up its environment (the commands to install it; whether it is the same environment as another lesson); lesson template, `lessons/README.md` and the structure test — milestone: 3 — after lesson 02 — sheet to write with `/kit:feature` (asked by Antoine, 2026-12-28)
- [ ] Check on the Jetson: full training, EQ-10 reproducibility (for lesson 02, the rate of D-050 is measured in the task of lesson 02) — milestone: 3 — EF-07
- [ ] Check the pinned versions before freezing the lessons: vulnerabilities and broken installs only (D-036); try lesson 01 in a new environment and make its lock file there — milestone: 3
- [ ] `v1.0` delivery (`/kit:livrer`), lessons frozen; the repository becomes public (D-032): new security audit just before, then the clone command of the guide tried without a GitHub account — milestone: 3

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
| 2026-12-17 | Ruff and the quick tests before each commit, in a git hook (D-028) |
| 2026-12-17 | `v0.1` delivery: milestone 1 done, first published version (`features/livraison-v0.1.md`) |
| 2026-12-17 | PPO written by hand in PyTorch: the motorized pendulum swings up and stays upright, 100 % of the episodes with 3 training seeds (D-038, D-039) |
| 2026-12-18 | Port of the biped to MuJoCo Warp and PyTorch with the hand-written PPO: no fall in 30 episodes, mean return 2 060 (RSL-RL 1 960), 5.5 min per training; time limit separated from the fall (D-040) |
| 2026-12-19 | Reward and fall settings of the biped as options of `train`, kept in `policy.json`; three terms of the walk, off by default: steps, lifted feet, alike steps (D-042) |
| 2026-12-19 | Evaluation of the biped: protocol RM-03 in MuJoCo Warp in 10 s, every measure of the walk (steps of each foot), `--native`, `--compare`, curves and GIF without a screen (D-043) |
| 2026-12-22 | Gallery of behaviours of lesson 02: fall, stand, limp, walk, run, each from a named preset, judged by `evaluate.py --behaviour` (D-045, D-046) |
| 2026-12-22 | JAX training of the biped moved from `scripts/` to `jax-examples/biped/`, with its policy; `scripts/` removed (D-047) |
| 2026-12-23 | Optional section *References* in the lesson template, `lessons/README.md` and the structure test, at the end of a lesson (RM-01, D-049) |
| 2026-12-27 | Lesson 01, the text: introduction to reinforcement learning, PPO explained on the pendulum, results, two real failures, *References*; 23 glossary terms; lesson 01 "Available" (D-051, D-052) |
