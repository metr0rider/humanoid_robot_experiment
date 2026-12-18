# Tasks

> SHORT file (< 150 lines), reread at every session. The details of finished tasks and bugs go to the `features/` sheet or to `archive/YYYY.md` during `/kit:finish`.

## 🟡 In progress (En cours)

<!-- One task at a time. Format:
- <Title> — see `documentation/features/<name>.md`
  - [ ] Step 1 — …
-->

- Port of the biped to MuJoCo Warp and PyTorch, with the hand-written PPO, then time limit separated from the fall (milestone 2, tasks 2 and 2b, D-033) — see `documentation/features/portage-bipede.md`
  - [x] Step 1 — Folder of lesson 02: `biped.xml` (copy with the solver settings of D-003 written in it), `pytest.ini`, dependency files, `README.md` ("being written"), state in the root README (criterion 1)
  - [x] Step 2 — `biped_env.py`: observation, reward, fall, ends, complete restart recorded as a CUDA graph, count of the diverged simulations; compared with the JAX recording and with native MuJoCo (criteria 2 to 7)
  - [x] Step 3 — `ppo.py` (copy, size of the networks, version c as an option) and `biped.py train`; short training, speed and memory with 1 024 and 256 environments (criteria 8, 12, 13)
  - [x] Step 4 — Comparison of the three versions of the PPO, 9 trainings of 20 M steps, choice by the rule of Q4; what is not kept is removed from the code (criterion 9; about 1 h of computation)
  - [x] Step 5 — The exact port measured: 3 trainings of 50 M steps, goal of Q3 (criterion 10; about 45 min)
  - [x] Step 6 — Time limit separated from the fall: one change in the environment, its test, 3 trainings of 50 M steps (criterion 11; about 45 min)
  - [x] Step 7 — `biped.py render`; Antoine trains if they wish, and watches (criterion 14)
  - [x] Step 8 — Documentation: D-039 completed with the result of step 4, note on `reset_data` corrected, `rules.md` and `AGENTS.md`; ruff, all the tests quick and heavy (criterion 15)

## 🐛 Open bugs (Bugs ouverts)

<!-- Format:
- [ ] 🐛 <short title> — found on YYYY-MM-DD — priority: high|normal|low
  - Symptom:
  - Likely files:
  - Plan: 1. … 2. …
-->

## 🔵 Backlog (prioritized)

### Milestone 2 — The biped walks (in this order, D-033)
- [ ] 3. Evaluation in MuJoCo Warp (RM-03 protocol: all the measures of `cadrage.md` → Success, plus 100 other episodes), curves (CSV + matplotlib) and headless GIF (native MuJoCo, ≤ 2 MB); compare a few MuJoCo Warp / native episodes — milestone: 2 — depends on: 2 — EF-08, EF-09, EQ-09 — D-023
- [ ] 4. Baseline measurement of the ported policy (current reward), gait and time with both feet in the air included; then thresholds of the walk and speed of the run set with Antoine (Q4) — milestone: 2 — depends on: 3 — EQ-05, RM-05, D-035
- [ ] 5. Reward that follows a target speed (0.5 to 1.0 m/s): an upright walk with alternating feet, until the criterion is passed — milestone: 2 — depends on: 4 — RM-05, EQ-05
- [ ] 6. Move the JAX training of the biped (`scripts/train_biped.py`, its policy and its root test lines) to `jax-examples/` once the port is done, with its versions and a short README entry; update the README and `rules.md`, which name the script and its policy — milestone: 2 — depends on: 2 — D-026
- [ ] 7. Optional: running, by a second training with other settings of the reward, three at most; does not hold back `v0.2` — milestone: 2 — depends on: 5 — EF-10, D-035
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

## ✅ Recently done (Terminées récemment)

| Date | Task |
|---|---|
| 2026-12-15 | Lessons structure and glossary (`lessons/`, template, `GLOSSARY.md`, one pytest process per lesson) |
| 2026-12-15 | Choice of the simulation and learning stack: MuJoCo Warp + PyTorch + RSL-RL, measured against all JAX on the biped (D-021 to D-023) |
| 2026-12-16 | Scoping revision for the new stack (MuJoCo Warp + PyTorch; RSL-RL in lesson 03; D-024, D-025) |
| 2026-12-16 | Install guide and `check_setup.py` for MuJoCo Warp + PyTorch (torch from its own index, JAX check kept in `jax-examples/`, D-026) |
| 2026-12-16 | Lesson 00: MuJoCo, MuJoCo Warp and PyTorch basics on the pendulum (approved, content final) |
| 2026-12-17 | README: short front page with the table of the lessons, credits, MIT license confirmed (D-016) |
| 2026-12-17 | Dependency files per lesson (direct packages and full list) and security audit before each public version (D-027) |
| 2026-12-17 | Ruff and the quick tests before each commit, in a git hook (D-028) |
| 2026-12-17 | `v0.1` delivery: milestone 1 done, first published version (`features/livraison-v0.1.md`) |
| 2026-12-17 | PPO written by hand in PyTorch: the motorized pendulum swings up and stays upright, 100 % of the episodes with 3 training seeds (D-038, D-039) |
