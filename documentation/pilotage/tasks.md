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
| 2026-12-19 | Evaluation of the biped: protocol RM-03 in MuJoCo Warp in 10 s, every measure of the walk (steps of each foot), `--native`, `--compare`, curves and GIF without a screen (D-043) |
| 2026-12-22 | Gallery of behaviours of lesson 02: fall, stand, limp, walk, run, each from a named preset, judged by `evaluate.py --behaviour` (D-045, D-046) |
| 2026-12-22 | JAX training of the biped moved from `scripts/` to `jax-examples/biped/`, with its policy; `scripts/` removed (D-047) |
| 2026-12-23 | Optional section *References* in the lesson template, `lessons/README.md` and the structure test, at the end of a lesson (RM-01, D-049) |
| 2026-12-27 | Lesson 01, the text: introduction to reinforcement learning, PPO explained on the pendulum, results, two real failures, *References*; 23 glossary terms; lesson 01 "Available" (D-051, D-052) |
| 2026-12-30 | Lesson 02, the text: the biped learns to walk; five policies given in `policies/` (D-041 lifted), the reward and the loss term by term, the mirror loss, five failures with pictures and GIFs, reproducibility measured; 11 glossary terms; lesson 02 "Available" |
| 2026-12-31 | A section *Setup* in every lesson, right after *Goal* (RM-01 revised): the commands, and whether the environment is that of other lessons; lessons 00, 01, 02 and the template; D-053 withdrawn, a light test kept |
| 2026-12-31 | Check on the Jetson (EF-07, EQ-10): lessons 00, 01 and 02 run again as a reader would, in a clean copy; lesson 01 gives its weights to the bit, the walk of lesson 02 within EQ-10; lesson 00 keeps its outputs in `results/` (exception), its example of Stable-Baselines3 completed |
| 2026-12-31 | Pinned versions checked (EQ-03): a new environment made with the commands of *Setup* runs the three lessons; their lock files made again there (Pygments 2.21.1); audit: `CVE-2026-137940` of pillow 13.0.0, no fix, risk accepted (D-054) |
| 2027-01-01 | 🐛 Fixed: the commands of lessons 01 and 02 write into `checkpoints/`, not `results/`; `biped.py -h` names `--preset walk`; the first failure of lesson 02 given in its `policies/`; `tests/test_lesson_commands.py` |
