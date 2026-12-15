# Tasks

> SHORT file (< 150 lines), reread at every session. The details of finished tasks and bugs go to the `features/` sheet or to `archive/YYYY.md` during `/kit:finish`.

## 🟡 In progress (En cours)

- Lesson 00: MuJoCo and JAX basics on the pendulum — see `documentation/features/lecon-00.md`
  - [x] Step 1 — Lesson folder: model, `pytest.ini`, requirements, README skeleton
  - [x] Step 2 — Scripts `01` to `06`, curve
  - [x] Step 3 — Quick and heavy tests
  - [x] Step 4 — Run everything on the Jetson, outputs in the sheet
  - [x] Step 5 — Lesson text and glossary
  - [x] Step 6 — Remove old scripts, README step 3, docs
  - [ ] Step 7 — Antoine: fresh venv, review, approval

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
- [ ] Install guide follow-ups from `/kit:validate`: derive the `FAILED` causes from `check_setup.py` with `ast`, pin `INSTALL_HINT`, `pip-audit` on the guide's versions, minor wording fixes; click the README links on GitHub — milestone: 1 — see documentation/features/install-guide.md (Notes)
- [ ] Dependency files per lesson and per platform, exact versions, `pip-audit` — milestone: 1 — D-011, EQ-03
- [ ] pytest (quick tests) + ruff, then `avant_commit` sensors (to be added by hand in `capteurs.json`) — milestone: 1 — EQ-01

### Milestone 2 — The biped walks
- [ ] Evaluation tool in MJX: RM-03 protocol, speed, falls, alternating feet (contacts) — milestone: 2 — EF-08 — D-015
- [ ] Headless GIF rendering (native MuJoCo, ≤ 2 MB) and curves (CSV + matplotlib); compare a few MJX / native episodes — milestone: 2 — EF-09, EQ-09 — D-015
- [ ] Baseline measurement of the current policy — milestone: 2 — EQ-05
- [ ] Separate the end by fall from the end by time limit in the GAE — milestone: 2
- [ ] Reward that favours alternating feet and a real walk; refine the criterion together (Q4) — milestone: 2 — RM-05
- [ ] Limit collisions to contacts with the ground (MJX speed) — milestone: 2
- [ ] Initialize the last actor layer at a small scale — milestone: 2 — priority: low
- [ ] Check the options and never overwrite a policy by accident; document an option to reduce `--num-envs` — milestone: 2 — EQ-07, EF-07

### Milestone 3 — Lessons 01 and 02 (first version)
- [ ] Lesson 01: introduction to reinforcement learning, motorized pendulum learned with PPO (`pendule_motorise.xml`); first draft by Claude, review by Antoine — milestone: 3 — EF-04
- [ ] Lesson 02: the biped's walk, protocol results, GIF, curve — milestone: 3 — EF-05, EF-06
- [ ] Check on the Jetson: full training, EQ-10 reproducibility — milestone: 3 — EF-07
- [ ] Check the state of MJX and MuJoCo Warp before freezing the lessons — milestone: 3 — D-008
- [ ] `v1.0` delivery (`/kit:livrer`), lessons frozen — milestone: 3

### Outside the first version
- [ ] x86 compatibility (PC Ryzen 7 7700X + RTX 4070 Ti): installation, `check_setup.py`, evaluation and short training of each lesson, x86/WSL2 guide — EQ-11 — D-018, Q5
- [ ] Choose the reinforcement learning library for later (D-014)
- [ ] Confirm the license (D-016)
- [ ] The author's personal metrics, once Q3 is answered

## ✅ Recently done (Terminées récemment)

| Date | Task |
|---|---|
| 2026-12-12 | Discovering MuJoCo with a pendulum (CPU then GPU) |
| 2026-12-12 | Planar biped and PPO in JAX, native MuJoCo physics |
| 2026-12-13 | Biped training converted to MJX |
| 2026-12-13 | Project management set up (kit-projet) |
| 2026-12-13 | Project scoping (10 phases) |
| 2026-12-13 | Checking JAX and MJX on the GPU (`check_setup.py`, tests, README step 1, documentation in English) |
| 2026-12-14 | Installation guide for the Jetson (`INSTALL.md`, troubleshooting test, README step 1) |
| 2026-12-14 | Headless rendering (EGL) on the Jetson: offscreen check in `check_setup.py` |
| 2026-12-15 | Lessons structure and glossary (`lessons/`, template, `GLOSSARY.md`, one pytest process per lesson) |
