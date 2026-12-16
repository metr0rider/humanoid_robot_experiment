# Tasks

> SHORT file (< 150 lines), reread at every session. The details of finished tasks and bugs go to the `features/` sheet or to `archive/YYYY.md` during `/kit:finish`.

## 🟡 In progress (En cours)

- Install guide and `check_setup.py` for the new stack (plan approved 2026-12-16, folder `jax-examples/`) — see `documentation/features/install-guide.md` (revision)
  - [x] Step 1 — `jax-examples/`: JAX `check_setup.py`, README, requirements; D-026; cadrage line; backlog task for `train_biped.py`
  - [x] Step 2 — New `check_setup.py` (PyTorch, Warp, MuJoCo Warp with zero copy and CUDA graph, rendering)
  - [x] Step 3 — Tests: `test_check_setup.py`, `test_install_guide.py` (`ast`, torch index), sabotage check, `tests/README.md`
  - [x] Step 4 — `INSTALL.md` rewritten
  - [x] Step 5 — README (intro, Requirements, steps 1 and 2), `dev.md`, pointers, links, `grep` JAX
  - [ ] Step 6 — Antoine: guide word for word, lesson 00 heavy tests, `pip-audit`
  - [ ] Step 7 — `/kit:validate`, links clicked on GitHub

- Lesson 00: MuJoCo, MuJoCo Warp and PyTorch basics on the pendulum — see `documentation/features/lecon-00.md`
  - [x] Steps 1 to 6 — JAX version written and run (2026-12-15, commit `ff9172b`)
  - [x] Step 8 — Sheet revised for the new stack: criteria, plan (approved 2026-12-16)
  - [x] Step 9 — Code: folder `00-mujoco-warp-pytorch-basics`, `pendulum.py`, scripts `03` to `07`, requirements
  - [x] Step 10 — Quick and heavy tests on the GPU (zero copy, MuJoCo Warp versus native)
  - [x] Step 11 — Runs on the Jetson, MJX measured side by side, outputs in the sheet
  - [x] Step 12 — Lesson text, glossary, README step 3, pointers
  - [ ] Then: the install guide task (in progress above), needed by criterion 8
  - [ ] Step 7 — Antoine: fresh venv with the new `INSTALL.md`, review, links, approval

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

### Milestone 1 — Foundations + lesson 00
- [ ] README in English: presentation, status, table of contents, link to the latest version, credits (Claude), license (D-016) — milestone: 1 — EF-01
- [ ] Lessons index (Antoine's idea, 2026-12-15): one entry per lesson saying in a few lines what it does (discovering a tool, an algorithm, an exercise…) with a link to the lesson; to place with the README table of contents (EF-01) or in `lessons/README.md` — milestone: 1 — depends on: lessons structure, lesson 00
- [ ] Dependency files per lesson and per platform, exact versions, `pip-audit` — milestone: 1 — D-011, EQ-03
- [ ] pytest (quick tests) + ruff, then `avant_commit` sensors (to be added by hand in `capteurs.json`) — milestone: 1 — EQ-01

### Milestone 2 — The biped walks
- [ ] Port the biped to MuJoCo Warp + PyTorch from the `choix-pile` prototype (`biped_warp.py`), with PyTorch's default initialization (the He-like initialization of `train_biped.py` was the cause of its slow, seed-dependent learning), tests that cross a reset and the 800-step limit, zero-copy check in the training setup (own stream + CUDA graph), full `.npz` export (actor, critic, `log_std`, D-005), update of `rules.md` and of the "Source de vérité" of `AGENTS.md` (they name `MjxBiped`, `NativeBiped` and the constants of `train_biped.py`) — milestone: 2 — priority: high — D-021, D-022
- [ ] Move the JAX training of the biped (`scripts/train_biped.py`, its policy and its root test lines) to `jax-examples/` once the port is done, with its versions and a short README entry — milestone: 2 — depends on: port of the biped — D-026
- [ ] Evaluation tool in MuJoCo Warp (D-023): RM-03 protocol, speed, falls, alternating feet (contacts) — milestone: 2 — EF-08
- [ ] Headless GIF rendering (native MuJoCo, ≤ 2 MB) and curves (CSV + matplotlib); compare a few MuJoCo Warp / native episodes — milestone: 2 — EF-09, EQ-09 — D-023
- [ ] Baseline measurement of the current policy — milestone: 2 — EQ-05
- [ ] Separate the end by fall from the end by time limit in the GAE — milestone: 2
- [ ] Reward that favours alternating feet and a real walk; refine the criterion together (Q4) — milestone: 2 — RM-05
- [ ] Limit collisions to contacts with the ground (simulation speed) — milestone: 2
- [ ] Initialize the last actor layer at a small scale — milestone: 2 — priority: low (measured in choix-pile.md: the initialization explains most of the learning gap; covered by the port of the biped)
- [ ] Check the options and never overwrite a policy by accident; document an option to reduce `--num-envs` — milestone: 2 — EQ-07, EF-07

### Milestone 3 — Lessons 01 and 02 (first version)
- [ ] Lesson 01: introduction to reinforcement learning, motorized pendulum learned with PPO written by hand in PyTorch on MuJoCo Warp (`pendule_motorise.xml`, D-022); first draft by Claude, review by Antoine — milestone: 3 — EF-04
- [ ] Lesson 02: the biped's walk (PPO by hand in PyTorch, D-022; RSL-RL comes in lesson 03, after the first version), protocol results, GIF, curve — milestone: 3 — EF-05, EF-06
- [ ] Check on the Jetson: full training, EQ-10 reproducibility — milestone: 3 — EF-07
- [ ] Check the state of MuJoCo Warp, PyTorch and RSL-RL before freezing the lessons — milestone: 3 — D-021
- [ ] Evaluate MuJoCo 4.x and MuJoCo Warp 4.x (MuJoCo 4.1.0, `mujoco-core`, `mujoco-studio` found 2026-12-15 in a `--upgrade brax` dry run): changes, effect on the pinned versions of the lessons — milestone: 3 — D-021, D-011
- [ ] `v1.0` delivery (`/kit:livrer`), lessons frozen — milestone: 3

### Outside the first version
- [ ] x86 compatibility (PC Ryzen 7 7700X + RTX 4070 Ti): installation, `check_setup.py`, evaluation and short training of each lesson, x86/WSL2 guide — EQ-11 — D-018, Q5
- [ ] Confirm the license (D-016)
- [ ] The author's personal metrics, once Q3 is answered

## ✅ Recently done (Terminées récemment)

| Date | Task |
|---|---|
| 2026-12-12 | Planar biped and PPO in JAX, native MuJoCo physics |
| 2026-12-13 | Biped training converted to MJX |
| 2026-12-13 | Project management set up (kit-projet) |
| 2026-12-13 | Project scoping (10 phases) |
| 2026-12-13 | Checking JAX and MJX on the GPU (`check_setup.py`, tests, README step 1, documentation in English) |
| 2026-12-14 | Installation guide for the Jetson (`INSTALL.md`, troubleshooting test, README step 1) |
| 2026-12-14 | Headless rendering (EGL) on the Jetson: offscreen check in `check_setup.py` |
| 2026-12-15 | Lessons structure and glossary (`lessons/`, template, `GLOSSARY.md`, one pytest process per lesson) |
| 2026-12-15 | Choice of the simulation and learning stack: MuJoCo Warp + PyTorch + RSL-RL, measured against all JAX on the biped (D-021 to D-023) |
| 2026-12-16 | Scoping revision for the new stack (MuJoCo Warp + PyTorch; RSL-RL in lesson 03; D-024, D-025) |
