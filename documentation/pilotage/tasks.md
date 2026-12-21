# Tasks

> SHORT file (< 150 lines), reread at every session. The details of finished tasks and bugs go to the `features/` sheet or to `archive/YYYY.md` during `/kit:finish`.

## 🟡 In progress (En cours)

<!-- One task at a time. Format:
- <Title> — see `documentation/features/<name>.md`
  - [ ] Step 1 — …
-->
- 4. Gallery of behaviours: fall, stand, limp, walk, run, each from a named preset (milestone 2, EF-10) — see `documentation/features/galerie-comportements.md`
  - [x] 1. Presets: `train --preset`, one checked reading for the six parts
  - [x] 2. `--save-at`: weights at chosen percents of the training
  - [x] 3. Target speed in the reward, off by default
  - [x] 4. Sliding, baseline, `--behaviour`; numbers approved by Antoine
  - [x] 5. `walk`
  - [ ] 6. `fall`
  - [ ] 7. `stand`
  - [ ] 8. `limp`
  - [ ] 9. `run`
  - [ ] 10. Three final seeds of each preset, GIFs
  - [ ] 11. Documentation and checks

## 🐛 Open bugs (Bugs ouverts)

<!-- Format:
- [ ] 🐛 <short title> — found on YYYY-MM-DD — priority: high|normal|low
  - Symptom:
  - Likely files:
  - Plan: 1. … 2. …
-->

## 🔵 Backlog (prioritized)

### Milestone 2 — The biped walks (in this order, D-033)
- [ ] 5. Move the JAX training of the biped (`scripts/train_biped.py`, its policy and its root test lines) to `jax-examples/` once the port is done, with its versions and a short README entry; update the README and `rules.md`, which name the script and its policy — milestone: 2 — depends on: 2 — D-026
- [ ] Only if the simulation is too slow: limit collisions to contacts with the ground — milestone: 2 — priority: low

### Milestone 3 — Lessons 01 and 02 (first version)
- [ ] Lesson 01: introduction to reinforcement learning, motorized pendulum learned with PPO written by hand in PyTorch on MuJoCo Warp (D-022); the code, the results and the GIF are ready (`features/ppo-pendule.md`, with two real failures for "What went wrong"), the text, the glossary and the learning curve remain; first draft by Claude, review by Antoine — milestone: 3 — EF-04
- [ ] Lesson 02: the biped's walk (PPO by hand in PyTorch, D-022; RSL-RL comes in lesson 03, after the first version), protocol results, GIF, curve, its reference `policy.npz` (EQ-12, ends the exception of D-041) — milestone: 3 — EF-05, EF-06
- [ ] Check on the Jetson: full training, EQ-10 reproducibility — milestone: 3 — EF-07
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
| 2026-12-16 | Install guide and `check_setup.py` for MuJoCo Warp + PyTorch (torch from its own index, JAX check kept in `jax-examples/`, D-026) |
| 2026-12-16 | Lesson 00: MuJoCo, MuJoCo Warp and PyTorch basics on the pendulum (approved, content final) |
| 2026-12-17 | README: short front page with the table of the lessons, credits, MIT license confirmed (D-016) |
| 2026-12-17 | Dependency files per lesson (direct packages and full list) and security audit before each public version (D-027) |
| 2026-12-17 | Ruff and the quick tests before each commit, in a git hook (D-028) |
| 2026-12-17 | `v0.1` delivery: milestone 1 done, first published version (`features/livraison-v0.1.md`) |
| 2026-12-17 | PPO written by hand in PyTorch: the motorized pendulum swings up and stays upright, 100 % of the episodes with 3 training seeds (D-038, D-039) |
| 2026-12-18 | Port of the biped to MuJoCo Warp and PyTorch with the hand-written PPO: no fall in 30 episodes, mean return 2 060 (RSL-RL 1 960), 5.5 min per training; time limit separated from the fall (D-040) |
| 2026-12-19 | Reward and fall settings of the biped as options of `train`, kept in `policy.json`; three terms of the walk, off by default: steps, lifted feet, alike steps (D-042) |
| 2026-12-19 | Evaluation of the biped: protocol RM-03 in MuJoCo Warp in 10 s, every measure of the walk (steps of each foot), `--native`, `--compare`, curves and GIF without a screen (D-043) |
