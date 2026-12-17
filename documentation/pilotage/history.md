# History

> One line per `/kit:finish` and per `/kit:fix`, the most recent at the bottom. No duplicates. `/kit:start` compares it with `git log` to spot a gap.

| Date | Action | Summary |
|---|---|---|
| 2026-12-12 | Task | Repository initialized (MIT license, README) — `4c1f994` |
| 2026-12-12 | Task | Discovering MuJoCo: pendulum models, CPU simulation and batched GPU simulation (MuJoCo Warp) — `941d85a` |
| 2026-12-12 | Task | Planar biped and first PPO training (native MuJoCo physics on CPU, network in JAX) — `941d85a`, `57ec295` |
| 2026-12-13 | Task | Training converted to MJX: physics, collection and PPO compiled on GPU — `9c935af` |
| 2026-12-13 | Task | Project management set up from the `kit-projet` kit (`AGENTS.md`, `documentation/`, commit hook) |
| 2026-12-13 | Task | Full scoping (10 phases, full depth) reviewed by the critical reviewer: 9 EF, 13 EQ, 8 RM, 3 milestones, decisions D-007 to D-017 |
| 2026-12-13 | Task | GPU setup check: `check_setup.py` (JAX + MJX on GPU, clear `FAILED` messages), 2 pytest tests explained in `tests/README.md`, README step 1; `documentation/` translated to English (D-019) |
| 2026-12-14 | Task | Jetson installation guide `INSTALL.md` (pinned versions, troubleshooting for every `FAILED` cause), proven in a fresh venv; test keeping guide and script in step; README step 1 — `d539a10`. Review findings accepted as is, follow-ups in the backlog |
| 2026-12-14 | Task | Headless rendering (EGL) checked on the Jetson GPU and made permanent: 5th check of `check_setup.py`, clear failures for unusable backends and broken MJX imports, 31 tests; scoping risk lifted (OSMesa kept for x86) |
| 2026-12-15 | Task | Lessons structure: `lessons/README.md`, lesson template (RM-01 sections, `pytest.ini`), `GLOSSARY.md` (11 terms), each lesson tested in its own pytest process (D-020); `.gitignore` no longer hides `lessons/_template/`; 51 tests |
| 2026-12-15 | Task | Stack choice measured on the Jetson (`features/choix-pile.md`, scripts and logs in `features/choix-pile/`): MuJoCo Warp + PyTorch + RSL-RL against MJX + PPO by hand in JAX on the biped, same results at equal initialization, 1.65 to 3.7 times faster; Antoine chose it (D-021 to D-023, D-002, D-008, D-010, D-015 replaced, D-014 settled); follow-up tasks in the backlog, lesson 00 paused to be modified |
| 2026-12-15 | Docs | Four pitfalls from the stack choice written in `context.md`: CUDA graph and default stream with Warp + PyTorch, MJX `warp` tracer error, He-like initialization of `train_biped.py`, value-loss weight in RSL-RL |
| 2026-12-16 | Scoping | Scoping revised for the stack of D-021 (`cadrage.md`, `context.md`, `AGENTS.md`): EF-03 to EF-05, RM-03, RM-04, EQ-01, exclusions, constraints, milestone 1 in progress (date kept), risks, glossary; reviewed by `kit:critique` (10 objections handled). Antoine's choices: RSL-RL in lesson 03 after v1.0, risk of the hand-written PPO accepted without trial, tests on the GPU (D-024), Linux and WSL2 only (D-025), PyTorch tensors in lesson 00 and autograd in lesson 01 |
| 2026-12-16 | Task | Install guide and `check_setup.py` for MuJoCo Warp + PyTorch: torch from PyTorch's index only, then PyPI; the check covers PyTorch, Warp, MuJoCo Warp (zero copy, CUDA graph compared with native MuJoCo) and rendering; failure causes read with `ast`, proven by sabotage; followed word for word by Antoine from a fresh clone; `pip-audit` clean after pinning setuptools 84.2.1; JAX check kept in `jax-examples/` (D-026) |
| 2026-12-16 | Task | Lesson 00 closed: MuJoCo, MuJoCo Warp and PyTorch basics on the pendulum, approved by Antoine as final. The review fixed the reason given for the shared CUDA stream (PyTorch's default stream is the null stream), aligned the speed table on `results/speed.csv`, and clarified the lesson's `pytest.ini`, its no-GPU message and its install line |
| 2026-12-17 | Task | README rewritten as a short front page (table of the lessons with their state, where to start, credits, MIT license confirmed, D-016), checked by `tests/test_readme.py`; the detail of `check_setup.py` moved to `INSTALL.md`, the README rule of `rules.md` changed, `third-party-notices.md` in English; approved by Antoine on GitHub |
| 2026-12-17 | Task | Dependency files per lesson: lesson 00 pins `setuptools` 84.2.1 (security) and gets `requirements-jetson-lock.txt`, the 54 packages of the tested environment; tests check both files; audit procedure in `dev.md`, run by Antoine before every public version, no known vulnerability (D-027) |
