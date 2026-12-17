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

### Milestone 2 — The biped walks (in this order, D-033)
- [ ] 2. Port the biped to MuJoCo Warp + PyTorch from the `choix-pile` prototype (`biped_warp.py`), with PyTorch's default initialization (the He-like initialization of `train_biped.py` was the cause of its slow, seed-dependent learning), tests that cross a reset and the 800-step limit, zero-copy check in the training setup (own stream + CUDA graph), full `.npz` export (actor, critic, `log_std`, D-005), update of `rules.md` and of the "Source de vérité" of `AGENTS.md` (they name `MjxBiped`, `NativeBiped` and the constants of `train_biped.py`); uses the PPO of task 1; cost of `mujoco_warp.reset_data` at each step measured (6.4 ms on the pendulum, more than the physics); critic trained or not on the batches skipped for the actor, compared before and after (D-039); reward, fall and time limit unchanged, so that a gap has a single cause; speed and learning compared with the RSL-RL numbers of `choix-pile.md` — milestone: 2 — depends on: 1 — EQ-01, EQ-05 — D-021, D-022
- [ ] 2b. End by time limit separated from the end by fall in the GAE (the PPO of task 1 already does it, D-038: the environment of the biped has to return its time limit in `timed_out`), measured before and after; options checked, no policy overwritten by accident, option to reduce the number of environments documented — milestone: 2 — depends on: 2 — EF-07, EQ-05, EQ-07
- [ ] 3. Evaluation in MuJoCo Warp (RM-03 protocol: all the measures of `cadrage.md` → Success, plus 100 other episodes), curves (CSV + matplotlib) and headless GIF (native MuJoCo, ≤ 2 MB); compare a few MuJoCo Warp / native episodes — milestone: 2 — depends on: 2b — EF-08, EF-09, EQ-09 — D-023
- [ ] 4. Baseline measurement of the ported policy (current reward), gait and time with both feet in the air included; then thresholds of the walk and speed of the run set with Antoine (Q4) — milestone: 2 — depends on: 3 — EQ-05, RM-05, D-035
- [ ] 5. Reward that follows a target speed (0.5 to 1.0 m/s): an upright walk with alternating feet, until the criterion is passed — milestone: 2 — depends on: 4 — RM-05, EQ-05
- [ ] 6. Move the JAX training of the biped (`scripts/train_biped.py`, its policy and its root test lines) to `jax-examples/` once the port is done, with its versions and a short README entry; update the README and `rules.md`, which name the script and its policy — milestone: 2 — depends on: 2 — D-026
- [ ] 7. Optional: running, by a second training with other settings of the reward, three at most; does not hold back `v0.2` — milestone: 2 — depends on: 5 — EF-10, D-035
- [ ] Only if the simulation is too slow: limit collisions to contacts with the ground — milestone: 2 — priority: low

### Milestone 3 — Lessons 01 and 02 (first version)
- [ ] Lesson 01: introduction to reinforcement learning, motorized pendulum learned with PPO written by hand in PyTorch on MuJoCo Warp (D-022); the code, the results and the GIF are ready (`features/ppo-pendule.md`, with two real failures for "What went wrong"), the text, the glossary and the learning curve remain; first draft by Claude, review by Antoine — milestone: 3 — EF-04
- [ ] Lesson 02: the biped's walk (PPO by hand in PyTorch, D-022; RSL-RL comes in lesson 03, after the first version), protocol results, GIF, curve — milestone: 3 — EF-05, EF-06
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
