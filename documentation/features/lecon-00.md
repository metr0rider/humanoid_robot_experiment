# Feature: Lesson 00 — MuJoCo basics on the pendulum (being moved from JAX to MuJoCo Warp + PyTorch)

**Status**: ✅ Done on 2026-12-16 — revised for the new stack (D-021), approved by Antoine; content final, changed only to fix reported errors
**Priority**: high
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: EF-03 (MJCF, simulation, `jit`, `vmap`, batched GPU simulation with MJX, environment and methods), EF-06 (results visible without running anything); RM-01, RM-02, RM-04, RM-06, RM-08; EQ-01, EQ-04, EQ-06, EQ-12, EQ-13; decisions D-007/D-019 (English), D-008 (MJX only), D-009, D-011, D-012, D-013, D-015, D-020
**Depends on**: `structure-lecons.md`, `rendu-sans-ecran-egl.md`, `install-guide.md` (done)

## Description

The first lesson of the tutorial, in `lessons/00-mujoco-jax-basics/`. On a simple pendulum, the reader learns how a robot is described for MuJoCo (MJCF), how a simulation advances step by step on the CPU, what JAX brings (`jit`, `vmap`), and how MJX runs the same physics on the GPU for thousands of pendulums at once. The lesson ends with a GIF of the pendulum made without a display. It replaces the three discovery scripts of `scripts/` (D-013), the MuJoCo Warp one becoming MJX (D-008).

## Goal

A beginner (no MuJoCo, no JAX, no reinforcement learning) understands, by reading only, the tools that lessons 01 and 02 build on, and sees real results: numbers, a curve, a GIF. A reader with a Jetson can run every script and get the same numbers.

## State observed (2026-12-15)

Probe from the JAX virtual environment on the Jetson (read-only, nothing written to the project), with `models/pendule.xml`:

| Measure | Value |
|---|---|
| Model | 1 hinge joint, 1 degree of freedom, bar 0.524 kg + ball 1.437 kg, timestep 0.002 s, Euler integrator |
| Period on CPU, start at 0.6 rad | 1.418 s (from zero crossings over 5 s) |
| MJX on the GPU versus native MuJoCo on the CPU, 2 500 steps from 0.6 rad | largest difference 1.1 × 10⁻⁶ rad: same physics |
| MJX, 1 pendulum, first run (compilation included) | 1.6 s |
| MJX, 4 096 pendulums × 2 500 steps | 2.1 s with compilation, 0.36 s after: about 29 million steps per second |
| GIF frames, 320×240, 125 frames over 5 s (EGL) | 0.2 s to render; **images almost black** (mean 2.4 / 255): the model has no camera or light suited to rendering, to fix in the lesson's model |

Existing material: `scripts/01_verifier_modele.py` (load and print sizes), `02_simulation_cpu.py` (5 s on CPU), `03_mjwarp_batch.py` (256 pendulums with MuJoCo Warp), all with French messages and paths built from the current folder; `models/pendule.xml` with French comments. The sheet `decouverte-mujoco-pendule.md` describes them.

Pillow (GIF) and matplotlib (curves) are present in the old venv but are not installed by `INSTALL.md`.

## Impacted files

- `lessons/00-mujoco-jax-basics/` (new): `README.md` (the lesson), `pendulum.xml`, numbered scripts, `results/`, `requirements-jetson.txt`, `pytest.ini`, `tests/`
- `scripts/01_verifier_modele.py`, `02_simulation_cpu.py`, `03_mjwarp_batch.py`, `models/pendule.xml`: removed (question 4)
- `GLOSSARY.md` (new terms), `README.md` (step for lesson 00, "Earlier experiments"), `INSTALL.md` (question 6)
- `documentation/architecture.md`, `documentation/dev.md`, `documentation/features/decouverte-mujoco-pendule.md` (pointer to the lesson)

## Expected behaviour

1. Each script of the lesson runs alone from any folder (paths relative to the script, not to the current folder), prints what it does in English, and its output is quoted in the lesson.
2. The lesson follows the template (RM-01): *Goal*, *Concepts*, *Results*, *Going further*, plus *The robot* (the pendulum model).
3. *Concepts* covers, in order: how this tutorial works; the tools (MuJoCo and MJX, JAX, PyTorch, Stable-Baselines3: what each does, which ones the tutorial uses, link to the documentation); the MJCF model; `MjModel` / `MjData` and the simulation step on the CPU; JAX arrays, `jit` and `vmap` on a tiny function; MJX: the same pendulum on the GPU, checked against the CPU; thousands of pendulums at once; rendering images without a display.
4. Every number, curve and GIF comes from a real run, with its command, versions, hardware and duration (RM-04, RM-08, EQ-12).
5. Every new technical term is defined where it first appears and added to `GLOSSARY.md` (RM-06).

### Edge cases

- Script run from another folder: still finds `pendulum.xml`.
- No display (SSH): the GIF script works (EGL).
- Model file missing or invalid: clear message naming the file (EQ-06).
- No GPU: the MJX scripts fail with a clear message pointing to `check_setup.py` (EQ-06).
- First MJX run slow because of compilation: the lesson says so and shows both times.

## Design (Conception)

Not needed: one lesson folder, standalone by construction (D-009), easy to undo; no interface shared with other parts. The removal of `scripts/01`–`03` is planned by D-013.

## Open questions (Questions ouvertes)

- [x] 1. One sheet, with a review point: code, tests and results first, then the text, then Antoine's review (RM-08).
- [x] 2. "Methods of the tutorial": a short subsection "How this tutorial works" at the start of *Concepts*, pointing to `lessons/README.md`.
- [x] 3. Small numbered scripts, each runnable alone, output quoted in the lesson; no notebook.
- [x] 4. `scripts/01`–`03` and `models/pendule.xml` removed (the model moves into the lesson, translated); `models/pendule_motorise.xml` kept for lesson 01; `models/bipede.xml`, `scripts/train_biped.py`, `scripts/biped_policy.npz` kept until lesson 02.
- [x] 5. Results: the GIF, the angle curve (native MuJoCo and MJX on top of each other), the speed table (1 to 16 384 pendulums, compilation shown apart).
- [x] 6. The lesson's own `requirements-jetson.txt` with the exact versions of what it imports (Pillow 13.0.0, matplotlib 3.11.2 added); one line in `INSTALL.md`; locking sub-dependencies stays in the D-011 backlog task.
- [x] 7. A check against theory: the computed period, in *Concepts* and as a quick test.
- [x] 8. README "Step 3 — Lesson 00"; "Earlier experiments" no longer lists the removed scripts; the lessons index stays a separate task.
- [x] 9. Added by Antoine on 2026-12-15: a presentation of the tools of the field, **MuJoCo, JAX, PyTorch and Stable-Baselines3**, each with a link to its online documentation. PyTorch and Stable-Baselines3 are not used by lessons 00 to 02 (PPO is written by hand in JAX, D-004, D-010); the presentation says so, and says where they may come later (D-014, to decide). MJX is presented with MuJoCo.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | Each script runs from the root and from another folder, without display, and prints its result in English | Manual check on the Jetson: run each script from the root and from `/tmp`, with `DISPLAY` unset; outputs pasted in this sheet | ✅ proven on 2026-12-15 (all six from the root and from another folder, no display, exit 0; outputs in Notes) |
| 2 | The lesson passes the structure test (RM-01 sections, `pytest.ini`) and contains *The robot* | `tests/test_lessons_structure.py` (full suite) | ✅ proven on 2026-12-15 (51 passed, 1 deselected at the root) |
| 3 | Quick tests: the model loads with the expected sizes; the simulated period matches the computed one within 2 %; a missing model gives a clear message | `lessons/00-mujoco-jax-basics/tests/` (quick) | ✅ proven on 2026-12-15 (7 quick tests; simulated period 0.1 % from theory; a wrong formula makes the root suite fail) |
| 4 | Heavy tests: MJX on the GPU follows native MuJoCo within 10⁻⁵ rad over 5 s; a batch of pendulums gives one different result per start angle | Same folder, marked `heavy` | ✅ proven on 2026-12-15 (2 heavy tests passed; largest gap measured 1.1 × 10⁻⁶ rad) |
| 5 | Every number, curve and GIF of the lesson comes from a run recorded in this sheet, with command, versions, hardware and duration | Review: each value of the lesson found in the Notes of this sheet | ✅ 2026-12-15: every value of the lesson checked against the reference run in Notes |
| 6 | The GIF shows the pendulum (not a black image), and every image has an alt text; the important results are also written as text (EQ-13) | Review of the GIF and of the lesson | ✅ 2026-12-15: GIF looked at (pendulum on a sky background); alt text on the GIF and the curve; results also written as text |
| 7 | Every new technical term is defined in the lesson where it first appears and is in `GLOSSARY.md` | Review with a list of the terms; glossary test | ✅ 2026-12-15: 14 terms added (Batch, Body, Degree of freedom, Geom, Joint, MJCF, MjData, MjModel, Period, PyTorch, qpos, Reinforcement learning, Stable-Baselines3, Timestep), each defined in the lesson; glossary test passes |
| 8 | `requirements-jetson.txt` lists the exact versions; installed in a fresh venv with `INSTALL.md`, every script and test of the lesson runs | Manual check by Antoine in a new venv (as for the install guide) | ✅ proven on 2026-12-15 by Antoine (new venv `~/venvs/lesson00`, requirements installed, 6 scripts exit 0, 51 passed at the root, 2 heavy passed; log in Notes) |
| 9 | The old scripts and model are removed and no file points to them any more; README step 3 exists | `grep` on the repository; review | ✅ 2026-12-15: files removed, `grep` finds no reference outside history and finished sheets; README step 3 added |
| 10 | The tools subsection presents MuJoCo (with MJX), JAX, PyTorch and Stable-Baselines3, says which ones the lessons use and why, and each link to the official documentation opens | Review; links clicked by Antoine at the review | 🟡 links checked by Antoine on 2026-12-15 ("the hyperlinks are right"); presentation rewritten at his request, to be reread |
| 11 | Antoine has read the lesson and approved it for publication (RM-08) | Approval written in this sheet, with the date | ➖ superseded by revised criterion 11 (new stack), ✅ 2026-12-16 |

Requirements not applicable to this sheet: EQ-02 (no secret), EQ-05/EQ-07/EQ-08/EQ-09/EQ-10 (no training, no policy in this lesson), RM-03/RM-05 (evaluation protocol and success criterion: no policy), EQ-11 (x86 later, D-018).

## Implementation plan (Plan d'implémentation)

Part A — code, tests, results

- [x] Step 1 — Lesson folder: `pendulum.xml` (translated from `models/pendule.xml`, with a camera and a light so the GIF shows the pendulum), `pytest.ini` from the template, `requirements-jetson.txt` (exact versions), README skeleton with the RM-01 sections (criterion 2).
- [x] Step 2 — Scripts `01_model.py` to `06_render_gif.py`: paths relative to the script, English messages, clear errors (missing model, no GPU); `05` measures 1 to 16 384 pendulums with compilation apart; `06` writes `results/pendulum.gif`; a small script or option writes the angle curve (CSV + PNG, native and MJX) (criteria 1, 6).
- [x] Step 3 — Tests in `lessons/00-mujoco-jax-basics/tests/`: quick (model sizes, period versus theory within 2 %, missing model message), heavy (MJX versus native within 10⁻⁵ rad, batch); run the root suite and `-m heavy` (criteria 3, 4).
- [x] Step 4 — Run every script on the Jetson from the root and from another folder, without display; paste every output, versions, hardware and duration in Notes; look at the GIF (criteria 1, 5, 6).

Part B — text

- [x] Step 5 — Write the lesson `README.md` (English, beginner level): *Goal*; *Concepts* (how this tutorial works, the tools with their documentation links, MJCF, CPU simulation, the theory check, JAX `jit` and `vmap`, MJX and the comparison with the CPU, thousands of pendulums, rendering without a display); *The robot*; *Results* (GIF with alt text, curve, speed table, all from step 4, also written as text); *Going further*. New terms in `GLOSSARY.md` (criteria 5, 6, 7, 10).
- [x] Step 6 — Clean up and point to the lesson: remove `scripts/01`–`03` and `models/pendule.xml`; README "Step 3 — Lesson 00" and "Earlier experiments"; `INSTALL.md` line on the lesson's requirements; `architecture.md`, `dev.md`, `decouverte-mujoco-pendule.md`; `grep` for leftover references; full test suite (criterion 9).

Part C — review

- [x] Step 7 (superseded by the revised step 7 below) — Antoine installs the lesson's requirements in a fresh venv and runs its scripts and tests (criterion 8), reads the lesson, clicks the documentation links, and writes his approval in this sheet (criteria 10, 11).

## Notes / Decisions

### Reference run (step 4), 2026-12-15

Source of every number, curve and GIF of the lesson (RM-04, RM-08, EQ-12).

- **Hardware**: NVIDIA Jetson AGX Thor, JetPack 7.2.2 (L4T R39.2.2), CUDA 13.2, driver 595.113, kernel 6.8.12-1029-tegra.
- **Software**: Python 3.12.3, jax / jaxlib / jax-cuda13-plugin 0.12.0.1, mujoco and mujoco-mjx 3.17.0, numpy 2.5.4, pillow 13.0.0, matplotlib 3.11.2 (the versions of `requirements-jetson.txt`).
- **How**: each script run from the root of the repository, `DISPLAY` and `WAYLAND_DISPLAY` unset (no display). Before it, all six were run from another folder (the session's scratch folder), also without display: all exit 0, and nothing was written outside the lesson's `results/`.
- **Results written**: `results/angle_mujoco_vs_mjx.csv` and `.png`, `results/speed.csv`, `results/pendulum.gif` (125 frames, 320×240, 271 KB). The GIF and the curve were looked at: the pendulum is visible on a sky background, the two curves are on top of each other.
- No seed: nothing in this lesson is random (fixed start angles).

```
$ python lessons/00-mujoco-jax-basics/01_model.py
Model loaded from pendulum.xml
  bodies:             3  (the world, the bar, the ball)
  joints:             1  (the pivot)
  degrees of freedom: 1  (one angle is enough to describe the pendulum)
  geoms:              3  (floor, rod, ball: the shapes that are drawn)
  timestep:           0.002 s
  mass of 'bar': 0.524 kg
  mass of 'ball': 1.437 kg
[exit 0, 0.2 s wall clock]

$ python lessons/00-mujoco-jax-basics/02_simulate_cpu.py
Simulating 5.0 s (2500 steps of 0.002 s), start at 0.6 rad
  t = 0.50 s   angle = -0.355 rad
  t = 1.00 s   angle = -0.168 rad
  t = 1.50 s   angle = +0.543 rad
  t = 2.00 s   angle = -0.480 rad
  t = 2.50 s   angle = +0.041 rad
  t = 3.00 s   angle = +0.420 rad
  t = 3.50 s   angle = -0.538 rad
  t = 4.00 s   angle = +0.234 rad
  t = 4.50 s   angle = +0.248 rad
  t = 5.00 s   angle = -0.522 rad
Period measured in the simulation: 1.417 s
Period computed by hand:           1.418 s
Difference: 0.1%
[exit 0, 0.3 s wall clock]

$ python lessons/00-mujoco-jax-basics/03_jax_basics.py
JAX runs on: cuda:0
jit, first call (compiles): 0.0873 m in 1036.8 ms
jit, second call (reuses): 0.0873 m in 0.4 ms
vmap on 5 angles at once:
  angle 0.00 rad -> height 0.0000 m
  angle 0.25 rad -> height 0.0155 m
  angle 0.50 rad -> height 0.0612 m
  angle 0.75 rad -> height 0.1342 m
  angle 1.00 rad -> height 0.2298 m
[exit 0, 4.9 s wall clock]

$ python lessons/00-mujoco-jax-basics/04_mjx_one_pendulum.py
MJX simulation of 2500 steps: 5.0 s (compilation included)
Largest difference between MuJoCo (CPU) and MJX (GPU): 1.1e-06 rad
Curve written to results/angle_mujoco_vs_mjx.png
[exit 0, 9.4 s wall clock]

$ python lessons/00-mujoco-jax-basics/05_mjx_many_pendulums.py
Each pendulum is simulated for 2500 steps (5 s)
 pendulums  compile + run      run  steps per second
         1         1.82 s   0.18 s            14,092
        64         1.61 s   0.15 s         1,077,579
      1024         1.81 s   0.22 s        11,472,866
      4096         2.07 s   0.36 s        28,639,094
     16384         2.97 s   1.08 s        37,872,329
Final angle of the first pendulum: -0.149 rad, of the last one: -0.720 rad
Table written to results/speed.csv
[exit 0, 19.9 s wall clock]

$ python lessons/00-mujoco-jax-basics/06_render_gif.py
125 frames of 320x240 drawn with MUJOCO_GL=egl
GIF written to results/pendulum.gif (271 KB)
[exit 0, 1.4 s wall clock]
```

### Fresh install and new reference run (step 7, first part), 2026-12-15

Antoine created a new virtual environment, installed `requirements-jetson.txt` only, and ran the six scripts and the tests (pip installed exactly the pinned versions). Everything passed. This run **replaces the run above as the reference** of the lesson: it uses exactly the published versions, and its files are the ones now in `results/`. The angles, periods and the MuJoCo/MJX gap are identical; only the times differ slightly (for example 16 384 pendulums: 1.07 s instead of 1.08 s). The two lines `Failed to import warp…` appear in a fresh venv (MuJoCo Warp is not installed): the lesson now explains them.

```
== lessons/00-mujoco-jax-basics/01_model.py
Model loaded from pendulum.xml
  bodies:             3  (the world, the bar, the ball)
  joints:             1  (the pivot)
  degrees of freedom: 1  (one angle is enough to describe the pendulum)
  geoms:              3  (floor, rod, ball: the shapes that are drawn)
  timestep:           0.002 s
  mass of 'bar': 0.524 kg
  mass of 'ball': 1.437 kg
== lessons/00-mujoco-jax-basics/02_simulate_cpu.py
Simulating 5.0 s (2500 steps of 0.002 s), start at 0.6 rad
  t = 0.50 s   angle = -0.355 rad
  t = 1.00 s   angle = -0.168 rad
  t = 1.50 s   angle = +0.543 rad
  t = 2.00 s   angle = -0.480 rad
  t = 2.50 s   angle = +0.041 rad
  t = 3.00 s   angle = +0.420 rad
  t = 3.50 s   angle = -0.538 rad
  t = 4.00 s   angle = +0.234 rad
  t = 4.50 s   angle = +0.248 rad
  t = 5.00 s   angle = -0.522 rad
Period measured in the simulation: 1.417 s
Period computed by hand:           1.418 s
Difference: 0.1%
== lessons/00-mujoco-jax-basics/03_jax_basics.py
JAX runs on: cuda:0
jit, first call (compiles): 0.0873 m in 1030.9 ms
jit, second call (reuses): 0.0873 m in 0.6 ms
vmap on 5 angles at once:
  angle 0.00 rad -> height 0.0000 m
  angle 0.25 rad -> height 0.0155 m
  angle 0.50 rad -> height 0.0612 m
  angle 0.75 rad -> height 0.1342 m
  angle 1.00 rad -> height 0.2298 m
== lessons/00-mujoco-jax-basics/04_mjx_one_pendulum.py
Failed to import warp: No module named 'warp'
Failed to import mujoco_warp: No module named 'warp'
MJX simulation of 2500 steps: 3.6 s (compilation included)
Largest difference between MuJoCo (CPU) and MJX (GPU): 1.1e-06 rad
Curve written to results/angle_mujoco_vs_mjx.png
== lessons/00-mujoco-jax-basics/05_mjx_many_pendulums.py
Each pendulum is simulated for 2500 steps (5 s)
 pendulums  compile + run      run  steps per second
Failed to import warp: No module named 'warp'
Failed to import mujoco_warp: No module named 'warp'
         1         1.69 s   0.18 s            14,170
        64         1.58 s   0.15 s         1,077,360
      1024         1.96 s   0.22 s        11,448,401
      4096         2.12 s   0.35 s        29,079,020
     16384         2.72 s   1.07 s        38,273,642
Final angle of the first pendulum: -0.149 rad, of the last one: -0.720 rad
Table written to results/speed.csv
== lessons/00-mujoco-jax-basics/06_render_gif.py
125 frames of 320x240 drawn with MUJOCO_GL=egl
GIF written to results/pendulum.gif (271 KB)
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-9.2.0, pluggy-1.7.0
rootdir: <repository>
configfile: pytest.ini
testpaths: tests
collected 52 items / 1 deselected / 51 selected

tests/test_check_setup.py ....                                           [  7%]
tests/test_install_guide.py ...........................                  [ 60%]
tests/test_lessons_run.py .                                              [ 62%]
tests/test_lessons_structure.py ................                         [ 94%]
tests/test_pytest_config.py ...                                          [100%]

====================== 51 passed, 1 deselected in 16.02s =======================
============================= test session starts ==============================
platform linux -- Python 3.12.3, pytest-9.2.0, pluggy-1.7.0
rootdir: <repository>/lessons/00-mujoco-jax-basics
configfile: pytest.ini
testpaths: tests
collected 9 items / 7 deselected / 2 selected

tests/test_pendulum.py ..                                                [100%]

======================= 2 passed, 7 deselected in 6.13s ========================
```

### Antoine's review, round 1 (2026-12-15)

1. **Tools**: much more detailed presentation of each package, so that a reader understands it without opening the link: what it does, how, an example of use, and "First used in: lesson NN" only when a lesson already uses it. Done: one subsection each for MuJoCo, MJX, JAX, PyTorch and Stable-Baselines3, plus why the tutorial uses JAX, and the helpers (NumPy, matplotlib, Pillow). The MuJoCo, MJX and JAX examples were run (`jax.grad` of the height at 0.6 rad: 0.2823); the PyTorch and Stable-Baselines3 examples are marked as not run (not installed, and the AI may not install packages). The five documentation links are unchanged.
2. **"Does the simulator tell the truth?"**: the opening now explains that the simulation is only as true as the MJCF file; the more precise the file, the closer to reality; then the period as a check of the model.
3. **Going further**: open questions replaced by what can be done next (explore the pendulum, build other models, then the opening to lesson 01).
4. New glossary terms from these texts: grad, Gymnasium, Moment of inertia, Neural network, PPO.

### Antoine's review, round 2 (2026-12-15)

Round 1 changes approved. Antoine asked why PyTorch and Stable-Baselines3 cannot be used efficiently with JAX and MuJoCo (could the network be in PyTorch and trained with JAX?), and for a detailed presentation of the JAX equivalents of PyTorch's networks and optimizers and of Stable-Baselines3, then why the tutorial prefers JAX and MuJoCo. Done in *The tools*:

- "Neural networks and their optimizers": PyTorch (`torch.nn`, `torch.optim`) and Flax with Optax, the same network and learning step in both. **Both run** on the Jetson in the `jax_thor_test` venv (PyTorch 2.15.0+cu132 with CUDA, Flax 0.12.12, Optax 0.2.8): Flax loss 0.335 → 0.288 → 0.245 over three steps.
- "Ready-made reinforcement learning": Stable-Baselines3 with Gymnasium (not installed: example not run, said so) and Brax with MuJoCo Playground. **Brax tried and failed**: Brax 0.14.2 calls `jax.device_put_replicated`, removed in JAX 0.12.0.1 (`AttributeError`); said so in the lesson, noted in `context.md` for D-014.
- "The two families side by side" (table), "Can the two be mixed?" (autodiff of each library is separate; the mix breaks the single compiled loop; DLPack sharing **checked**: a JAX array read by PyTorch on `cuda:0` and back), the three options table, and "Why the rest of the tutorial uses JAX and MuJoCo" (speed, one library, understanding before using, MJX part of MuJoCo, and the honest price).
- "First used in" kept only for MuJoCo, MJX, JAX and the helpers; none for PyTorch, Flax, Optax, Stable-Baselines3, Brax (D-010: lessons 01 and 02 write the network and Adam by hand).
- New links to check by Antoine: Flax, Optax, Brax, MuJoCo Playground.
- Glossary: Adam, Brax, DLPack, Flax, MuJoCo Playground, Optax, Optimizer.

### Antoine's review, round 3 (2026-12-15)

Round 2 approved; all links checked by Antoine and working.

1. "A robot does not see, it senses": the lesson now speaks of sensors and observation (joint angles and speeds, forces, inertial unit, sometimes a camera); "what the robot sees" replaced in three places of the lesson and in the glossary; new glossary terms Observation and Sensor.
2. **Brax example debugged.** Cause: Brax 0.14.2 calls `jax.device_put_replicated`, removed in JAX 0.12.0.1. Fix without changing Brax (the AI may not install another version): a stand-in `device_put_replicated` built from `jax.device_put` with a `NamedSharding` (one stacked copy per device), assigned to `jax.device_put_replicated` before importing Brax. Runs in the `jax_thor_test` venv (Brax 0.14.2, MuJoCo Playground 0.2.0 installed from source).
   - Short tries: 200 000 steps (1 024 envs, own settings) in 28 s, reward 0.4; 5 million steps with own settings in 51 s, reward stuck near 1: own settings did not learn.
   - With Playground's recommended settings (`dm_control_suite_params.brax_ppo_config("PendulumSwingup")`: 2 048 envs, 60 million steps requested, batch 1 024, 32 minibatches, unroll 30, 16 updates per batch, learning rate 1e-3, entropy 0.01, discount 0.995, reward scaling 10, normalized observations), seed 0: 88 473 600 steps in 414 s; evaluation reward 0.9 → 31.2 → 7.8 → 54.6 → 46.4 → 54.6 → 54.2 → 38.9 → 69.2 → 108.9 (std 310.8). The task (read in Playground's source): random start angle in [0, π), reward 1 per step within 8° of upright, episodes of 1 000 steps.
   - Lesson updated with the repaired code and these numbers.

### Stable-Baselines3 installed and tried (2026-12-15)

Antoine installed, himself, `stable-baselines3==2.9.2`, `gymnasium==1.4.0`, `farama-notifications==0.0.6` in the `jax_thor_test` venv with `--no-deps` (a dry run showed pip would otherwise reinstall `nvidia-cusparselt-cu13`, a PyTorch CUDA library). Checked after: PyTorch 2.15.0+cu132 still sees the GPU (NVIDIA Thor), JAX 0.12.0.1 and MuJoCo 3.17.0 unchanged. A dry run of `--upgrade brax` showed Brax 0.14.2 is the latest release (no fixed version), and that upgrading would pull JAX 0.12.1 and MuJoCo 4.1.0: not done.

- The lesson's example as first written (`PPO("MlpPolicy", env)` on `Pendulum-v1`, 100 000 steps, seed 0, GPU by default): 171 s, mean score over 10 episodes −980.2 (std 323.7) before, −1 178.3 (std 214.9) after: did not learn. SB3 warns that PPO with a small network is meant for the CPU.
- With 4 environments on the CPU and settings from memory of RL Zoo for this task (n_steps 1024, gae_lambda 0.95, gamma 0.9, n_epochs 10, ent_coef 0, learning_rate 1e-3, clip_range 0.2, use_sde with sde_sample_freq 4), seed 0: 100 000 steps in 99 s, −1 114.7 (std 349.1) before, −234.5 (std 107.3) after. The lesson now shows this version and both results.
- `Pendulum-v1` read in Gymnasium's source: random start angle in [−π, π], cost θ² + 0.1 θ̇² + 0.001 u² per step, 200 steps per episode.

### Stack change (2026-12-15)

Step 7 (Antoine's approval) paused: Antoine chose MuJoCo Warp + PyTorch + RSL-RL for the rest of the tutorial (D-021, `choix-pile.md`). This task stays in progress: the lesson is modified, not replaced (step 8 in `tasks.md`): renamed folder, JAX / MJX parts (scripts 03 to 05, *Concepts*) rewritten for the new stack; the model, scripts 01, 02, 06, tests, results, tools presentation and glossary are kept and adapted. The modification waits for the scoping revision (EF-03).

## Revision for the new stack (2026-12-16)

The scoping revision (2026-12-16) rewrote EF-03: lesson 00 teaches MuJoCo, MuJoCo Warp and PyTorch (MJCF, CPU simulation, batched GPU simulation with MuJoCo Warp, PyTorch tensors on the GPU, arrays shared without copy, CUDA graph); JAX and MJX are presented as the alternative, with the reasons of the choice. Autograd, networks and the optimizer move to lesson 01. Tests run on the GPU (D-024); Linux and WSL2 only (D-025).

### State observed (2026-12-16, `~/venvs/warp_torch`: MuJoCo 3.17.0, MuJoCo Warp 3.17.0, Warp 1.18.0, PyTorch 2.15.0+cu132)

Probe from the scratchpad, read-only on the project, with the lesson's `pendulum.xml`:

| Measure | Value |
|---|---|
| MuJoCo Warp (float32) versus native MuJoCo, 2 500 steps from 0.6 rad | largest difference 6.9 × 10⁻⁷ rad: criterion 4 (10⁻⁵ rad) still holds |
| Zero copy | `wp.to_torch(d.qpos)` is the same GPU buffer as MuJoCo Warp's (same address before and after the steps) |
| Python loop of `mjw.step`, 2 500 steps | about 8.2 to 9.2 s whatever the batch size (1 to 16 384): the cost is the kernel launches, 3.3 to 3.7 ms per step |
| Same, replayed as a CUDA graph (one step per graph) | 1: 5 190 steps/s; 64: 0.32 M; 1 024: 3.6 M; 4 096: 8.6 M; 16 384: 11.9 M; 65 536: 12.5 M steps/s |
| Several steps per graph (50 or 2 500) | no gain (2 500 steps per graph is slower): the GPU work per step dominates once the graph is used |
| Earlier MJX measure (2026-12-15, `jax_thor_test`, a whole rollout compiled with `lax.scan`) | 4 096 pendulums × 2 500 steps in 0.36 s: about 29 M steps/s |

So on this tiny model (one joint, no contact), MJX was faster than MuJoCo Warp; on the biped with contacts, MuJoCo Warp was 7 times faster than MJX (`choix-pile.md`, 1 024 environments). The two MJX and Warp numbers come from different venvs and runs: to measure again side by side before writing it in the lesson.

### Open questions of the revision

- [x] 10. Folder name: `00-mujoco-warp-pytorch-basics` (README and lesson links updated)?
- [x] 11. Scripts: `03_pytorch_tensors.py` (tensors on the GPU, a batched computation instead of `jit`/`vmap`), `04_warp_one_pendulum.py` (MuJoCo Warp versus native, curve), `05_warp_many_pendulums.py` (speed table, Python loop versus CUDA graph), `06_zero_copy.py` (reading the batch's angles as a PyTorch tensor without copy), `07_render_gif.py` (renamed): seven scripts, or zero copy folded into `05`?
- [x] 12. The pendulum speed comparison with MJX (MJX faster on this tiny model, MuJoCo Warp faster on the biped): measure both side by side and show it in the lesson?
- [x] 13. *The tools*: keep the runnable JAX examples (Flax/Optax, Brax with its patch) as the alternative, or shorten them to a description and a link? "Why the rest of the tutorial uses JAX and MuJoCo" becomes "Why MuJoCo Warp and PyTorch", with the measured comparison of `choix-pile.md`; RSL-RL and mjlab added as what comes later.
- [x] 14. Order with the install guide task: criterion 8 (fresh venv with `INSTALL.md`) needs the new guide. Code and text of the lesson first, then the install guide task, then step 7 of this lesson?
- [x] 15. The JAX version of the lesson: kept in git history only, or in a tag before the change?

Answers (Antoine, 2026-12-16): 10, `00-mujoco-warp-pytorch-basics`; 11, seven scripts, one idea each; 12, measure MJX and MuJoCo Warp side by side on the pendulum and explain it with the biped's number (the speed depends on the model); 13, shorten the JAX part (description, side-by-side table, links; the long Flax and Brax code examples go), keep the PyTorch example and Stable-Baselines3 with its limits; 14, lesson code and text first, then the install guide task, then step 7; 15, the JAX version stays in git history (`ff9172b`), no tag.

Plan approved by Antoine on 2026-12-16, with the side-by-side measure kept, and one request for the text: say clearly that the tutorial goes with MuJoCo Warp because that is the direction MuJoCo seems to take, while MJX, even if maintained, no longer seems to have a maintained dedicated reinforcement learning library (criterion 10).

### Revised acceptance criteria (new stack)

They replace criteria 1 to 11 above, whose proofs were for the JAX version; criterion 12 is new.

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | Each of the seven scripts runs from the root and from another folder, without display, and prints its result in English | Run on the Jetson in `~/venvs/warp_torch`, from the root and from another folder, `DISPLAY` unset; outputs in Notes | ✅ proven on 2026-12-16 (seven scripts, root and other folder, no display, exit 0) |
| 2 | The lesson passes the structure test (RM-01 sections, `pytest.ini`) and contains *The robot* | `tests/test_lessons_structure.py` | ✅ proven on 2026-12-16 (root suite 47 passed) |
| 3 | Quick tests: model sizes, period within 2 % of theory, clear message for a missing or invalid model; no GPU gives a clear message pointing to `check_setup.py` (EQ-06) | `lessons/00-…/tests/` (quick, on the GPU, D-024) | ✅ proven on 2026-12-16 (8 quick passed, including the no-GPU message) |
| 4 | Heavy tests: MuJoCo Warp on the GPU follows native MuJoCo within 10⁻⁵ rad over 5 s; a batch gives one different result per start angle; a PyTorch tensor from `wp.to_torch` is the same memory as MuJoCo Warp's and sees the steps without copy | Same folder, marked `heavy` | ✅ proven on 2026-12-16 (3 heavy passed; gap 6.9 × 10⁻⁷ rad; they fail if the view is a copy) |
| 5 | Every number, curve and GIF of the lesson comes from a run recorded in this sheet, with command, versions, hardware and duration | Review against Notes | ✅ 2026-12-16: every value of the lesson's text and *Results* taken from the Notes of this sheet |
| 6 | The GIF shows the pendulum, every image has an alt text, important results are also written as text (EQ-13) | Review | ✅ 2026-12-16: GIF frame and curve looked at; alt texts on both; results also as text |
| 7 | Every new term (for example MuJoCo Warp, Warp, tensor, kernel, CUDA graph, CUDA stream, zero copy) is defined where it first appears and is in `GLOSSARY.md`; terms no longer used by any lesson are checked | Review with the list of terms; glossary test | ✅ 2026-12-16: 11 terms added, 4 rewritten, DLPack removed; glossary tests pass |
| 8 | `requirements-jetson.txt` lists the exact versions (PyTorch from its CUDA index only); in a fresh venv installed with the new `INSTALL.md`, every script and test runs | Manual check by Antoine, after the install guide task | ✅ proven on 2026-12-16 by Antoine (guide followed word for word in `~/venvs/humanoid` from a fresh clone; 47 root tests and the heavy ones passed; the 7 scripts ran correctly) |
| 9 | The old folder name and the JAX scripts are referenced nowhere outside history and finished sheets; README step 3 and its biped line describe the new stack | `grep`; review | ✅ 2026-12-16: `grep` clean outside history and finished sheets; README step 3 rewritten |
| 10 | *The tools* presents MuJoCo, MuJoCo Warp and PyTorch (used), MJX and JAX as the alternative (shortened), Stable-Baselines3 with its limits, RSL-RL and mjlab as what comes later, and why this stack with the measured numbers of `choix-pile.md`; the text stresses the main reason asked by Antoine: MuJoCo itself seems to be heading towards MuJoCo Warp, while MJX, still maintained, no longer seems to have a maintained reinforcement learning library made for it (Brax lags behind JAX, seen 2026-12-15); each such claim backed by a source or an observation; every link opens | Review; links clicked by Antoine | ✅ proven on 2026-12-16 (text reviewed; every external link clicked by Antoine and working; two labels renamed) |
| 11 | Antoine has read the lesson and approved it (RM-08) | Approval in this sheet, dated | ✅ approved by Antoine on 2026-12-16: "oui, j'approuve la leçon 00, elle ne recevra des modifications uniquement si des erreurs viennent à être remontés, son contenu est normalement définitif" |
| 12 | The lesson shows MJX and MuJoCo Warp measured side by side on the pendulum (same machine, same day, compilation and capture shown apart) and explains why the result differs on the biped | Measure in Notes (both venvs), review | ✅ 2026-12-16: measured side by side (Notes) and explained in the lesson |

Not applicable: as above (no training, no policy, x86 later).
### Revised plan

- [x] Step 8 — Revise this sheet: state observed, questions 10 to 15, criteria, plan; approved by Antoine on 2026-12-16.
- [x] Step 9 — Code: rename the folder to `00-mujoco-warp-pytorch-basics`; `pendulum.py` helpers for MuJoCo Warp (one pendulum, a batch, the CUDA-graph replay on a dedicated stream, a clear no-GPU message); scripts `03_pytorch_tensors.py`, `04_warp_one_pendulum.py` (curve native versus MuJoCo Warp), `05_warp_many_pendulums.py` (speed table, Python loop and CUDA graph, capture apart), `06_zero_copy.py`, `07_render_gif.py`; `requirements-jetson.txt` (criteria 1, 4).
- [x] Step 10 — Tests: quick and heavy adapted (MuJoCo Warp versus native, batch, zero copy, no-GPU message); root suite and `-m heavy` in `warp_torch` (criteria 2, 3, 4).
- [x] Step 11 — Runs on the Jetson: the seven scripts from the root and another folder, no display; MJX measured side by side in `jax_thor_test` with a scratchpad script on the same pendulum and sizes; outputs, versions, durations in Notes; look at the GIF and the curve (criteria 1, 5, 6, 12).
- [x] Step 12 — Text: *Concepts* for the new stack (tensors, MuJoCo Warp, zero copy, CUDA graph, speed and why it depends on the model), *The tools* shortened and "Why MuJoCo Warp and PyTorch", *Results*, glossary; README step 3 and biped line; pointers in `architecture.md`, `dev.md`, `AGENTS.md`; `grep` for leftovers (criteria 5, 6, 7, 9, 10, 12).
- [x] Then: the install guide task (backlog, milestone 1), which this lesson's criterion 8 needs (done 2026-12-16).
- [x] Step 7 — Antoine: fresh venv with the new `INSTALL.md`, review, links, approval (criteria 8, 10, 11), done 2026-12-16.

### Reference run for the new stack (steps 9 to 11), 2026-12-16

Hardware: NVIDIA Jetson AGX Thor (JetPack 7.2.2, CUDA 13.2 driver, NVIDIA Thor GPU). Venv `~/venvs/warp_torch`: PyTorch 2.15.0+cu132, Warp 1.18.0, MuJoCo 3.17.0, MuJoCo Warp 3.17.0, NumPy 2.5.4, Pillow 13.0.0, matplotlib 3.11.2.

Code (step 9): folder renamed `lessons/00-mujoco-warp-pytorch-basics/`; `pendulum.py` keeps the CPU part and replaces the MJX part with `start_gpu` (GPU check with a message pointing to `check_setup.py`, one CUDA stream shared by PyTorch and Warp, Warp's information messages hidden with `wp.config.log_level = wp.LOG_WARNING`), `warp_batch`, `warp_trajectory`, `record_step`, `replay`; scripts `03_pytorch_tensors.py`, `04_warp_one_pendulum.py`, `05_warp_many_pendulums.py`, `06_zero_copy.py`, `07_render_gif.py` (the former `06`, unchanged); `requirements-jetson.txt` without JAX. The template's `pytest.ini` and the examples of `tests/test_lessons_structure.py` no longer name MJX or the old folder.

Tests (step 10), in `warp_torch`: lesson folder, 8 quick passed (new: no GPU gives a clear message) and 3 heavy passed (MuJoCo Warp versus native within 10⁻⁵ rad; batch of 8 with one result each, the first one equal to a lone CPU pendulum within 10⁻⁵ rad; zero copy: same address, the view changes after a step, a value written by PyTorch is read by Warp). Sabotage check: with `warp_batch` returning a copy (`.clone()`) instead of the view, the 3 heavy tests fail. Root suite: 47 passed, 1 skipped (`test_check_setup.py`, which still imports JAX: install guide task), 1 deselected.

Runs (step 11): the seven scripts from the root (`python lessons/00-mujoco-warp-pytorch-basics/NN_….py`) and from `documentation/features/` (`python ../../lessons/…`), `DISPLAY` unset: all exit 0. Durations from the root: 01 0.3 s, 02 0.3 s, 03 3.0 s, 04 13.7 s, 05 56.5 s, 06 4.4 s, 07 1.3 s. `01` and `02` print the same as on 2026-12-15 (period 1.417 s simulated, 1.418 s by hand, 0.1 %).

`03_pytorch_tensors.py`:
```
PyTorch runs on: NVIDIA Thor
One angle: 0.0873 m
5 angles at once:
  angle 0.00 rad -> height 0.0000 m
  angle 0.25 rad -> height 0.0155 m
  angle 0.50 rad -> height 0.0612 m
  angle 0.75 rad -> height 0.1342 m
  angle 1.00 rad -> height 0.2298 m
10 million angles, first call (loads the GPU code): 2.7 ms
10 million angles, second call: 1.2 ms
```

`04_warp_one_pendulum.py`:
```
GPU: NVIDIA Thor
MuJoCo Warp simulation of 2500 steps: 10.0 s (loading the GPU code included)
Largest difference between MuJoCo (CPU) and MuJoCo Warp (GPU): 6.9e-07 rad
Curve written to results/angle_mujoco_vs_warp.png
```
The curve was looked at: the two curves lie on each other over the 5 s.

`05_warp_many_pendulums.py`, reference run (from `documentation/features/`; the run from the root gave the same within 3 %). Note added on 2026-12-16 after review: `results/speed.csv` was rewritten by a later run of the script during review round 4. Its numbers are within 1 % of these: 16 384 pendulums, 9.22 s loop, 3.48 s graph, 11 777 700 steps/s. The lesson's table now quotes that file:
```
GPU: NVIDIA Thor
Each pendulum is simulated for 2500 steps (5 s)
 pendulums  Python loop   record  CUDA graph   steps/s, loop  steps/s, graph
         1       8.28 s   0.05 s      0.48 s             302           5,245
        64       8.30 s   0.01 s      0.51 s          19,274         316,018
      1024       8.39 s   0.01 s      0.72 s         305,088       3,546,825
      4096       8.75 s   0.01 s      1.19 s       1,169,730       8,632,495
     16384       9.17 s   0.01 s      3.48 s       4,467,258      11,779,282
Final angle of the first pendulum: +0.060 rad, of the last one: +0.461 rad
Table written to results/speed.csv
```

`06_zero_copy.py` (after a label alignment fix, rerun from the lesson folder):
```
GPU: NVIDIA Thor
PyTorch tensor and MuJoCo Warp array at the same GPU address: True
Angles at the start (rad):       [0.2, 0.4, 0.6, 0.8]
Angles after 0.5 s (rad):        [-0.125, -0.245, -0.355, -0.45]
Heights computed by PyTorch (m): [0.004, 0.015, 0.031, 0.05]
Speeds before the push (rad/s):  [-0.69, -1.388, -2.101, -2.833]
Speeds one step after the push:  [1.315, 0.622, -0.087, -0.815]
```

`07_render_gif.py`: 125 frames of 320×240 with EGL, `results/pendulum.gif` 271 KB; frame 10 looked at (blue bar, red ball, sky and floor).

**MJX side by side (criterion 12)**, same day, same machine, same `pendulum.xml`, same sizes and 2 500 steps: the former script `05_mjx_many_pendulums.py` and MJX helpers of commit `ff9172b`, run from the scratchpad in `~/venvs/jax_thor_test` (JAX 0.12.0.1, MuJoCo/MJX 3.17.0), 23 s in all:
```
 pendulums  compile + run      run  steps per second
         1         1.97 s   0.18 s            14,169
        64         1.62 s   0.15 s         1,094,930
      1024         1.91 s   0.22 s        11,431,932
      4096         2.01 s   0.36 s        28,631,664
     16384         2.78 s   1.08 s        37,879,216
```
On this pendulum (one joint, no contact), MJX with its whole rollout compiled is about 3 times faster than MuJoCo Warp replayed as a CUDA graph (37.9 M against 11.8 M steps/s at 16 384), and MuJoCo Warp needs no compilation wait (a few hundredths of a second to record the graph, against about 2 s). On the biped with contacts, 1 024 environments, MuJoCo Warp did 1.27 M physics steps/s against 0.18 M for MJX (`choix-pile.md`): 7 times faster. Several steps in one CUDA graph bring nothing on the pendulum (measured on 2026-12-16 with 50 and 2 500 steps per graph).

### Text (step 12), 2026-12-16

- Lesson `README.md` rewritten for the new stack: *Goal*; *The tools* with MuJoCo, MuJoCo Warp (with Warp, kernels, worlds), PyTorch (tensors, autograd for lesson 01, zero copy), networks and optimizers (PyTorch example kept, Flax/Optax code removed), Stable-Baselines3 (example and its limits kept) and RSL-RL / mjlab, "The other way: JAX, MJX and Brax" (description and links, no code), the two families table, and "Why the rest of the tutorial uses MuJoCo Warp and PyTorch"; *Concepts* sections for scripts 03 to 07; *Results* from the run of 2026-12-16; *Going further* pointing to lesson 01 in PyTorch.
- Antoine's requested reason (criterion 10) is reason 1 and 2 of that part, backed by: the MuJoCo documentation (MuJoCo Warp developed by Google DeepMind and NVIDIA, in beta; MJX can run on MuJoCo Warp, whose backend removes MJX-JAX's bottlenecks on contacts and constraints, the JAX one staying good for small scenes: https://mujoco.readthedocs.io/en/stable/mjwarp/ and https://mujoco.readthedocs.io/en/stable/mjx.html); Brax's README (only `brax/training` actively maintained since 0.13.0; physics pointed to MJX or MuJoCo Warp, environments to MuJoCo Playground: https://github.com/google/brax); MuJoCo Playground's announcement that it works with MuJoCo Warp (https://github.com/google-deepmind/mujoco_playground/discussions/197); and our own observation of Brax 0.14.2 failing with JAX 0.12 (2026-12-15). Wording kept careful: Brax's training part *is* still maintained, so the text says "in maintenance mode, only its training part maintained" rather than "no maintained library".
- The biped comparison is quoted at equal budget (rewards per step at 20 M steps, 2.19 to 2.31 for A with PyTorch's initialization and 2.20 to 2.22 for B, no fall), not as "1 960 against 1 924", which compared 20 M and 50 M steps (limit written in `choix-pile.md`).
- `GLOSSARY.md`: new terms Autograd, CUDA graph, CUDA stream, Kernel, mjlab, MuJoCo Warp, RSL-RL, Tensor, Warp, World, Zero copy; JAX, MJX, PyTorch and CUDA rewritten for the new stack; DLPack removed (no lesson uses it any more); every "First used in" link points to the new folder. 49 entries; glossary tests pass.
- Pointers: root `README.md` step 3 and the biped line; `architecture.md` (structure and roles), `dev.md`, `AGENTS.md`, `context.md`, `lessons/README.md`, `decouverte-mujoco-pendule.md`. `grep` for the old folder and script names: only in history, finished sheets and this sheet's notes. Left to the install guide task: the `check_setup.py` part of the root README (steps 1 and 2), `INSTALL.md`, `dev.md`'s environment line, `tests/test_check_setup.py`.
- Local links of the root README, the lesson and the glossary checked by a script: all exist. New external links for Antoine to click: MuJoCo Warp documentation, Warp, PyTorch (docs.pytorch.org), RSL-RL, mjlab, JAX, MJX, Brax, MuJoCo Playground.
- Root suite in `warp_torch`: 47 passed, 1 skipped (`test_check_setup.py`, JAX), 1 deselected.

### Antoine's review, round 4 (2026-12-16)

- **MuJoCo Playground moved to PyTorch** (Antoine's observation, checked by web search): the Playground site's "What's New in 1.0" compares 0.2 (JAX; MJX with JAX or Warp backends) with 1.0 (PyTorch; MuJoCo or MuJoCo Warp), and its training commands use RSL-RL (`mujoco_playground.rl.rsl_rl.train`); the old JAX code is kept apart. Sources: https://playground.mujoco.org/ and https://github.com/google-deepmind/mujoco_playground. The lesson (JAX part, families table, reason 1 of "Why the rest of the tutorial uses MuJoCo Warp and PyTorch") and the glossary entry now say so; the Brax example is tied to Playground 0.2, the version it ran with. Third-party pages also give release dates and later MuJoCo Warp versions (4.x), not checked on an official page, so not written in the lesson.
- **Code commented extensively** for readers who open the files: every script has a docstring saying what it shows and how to run it, and comments explain each non-obvious line (Python syntax included, for beginners), in `pendulum.py`, scripts `01` to `07` and `tests/test_pendulum.py`. Behaviour unchanged: the 7 scripts rerun (same outputs: gap 6.9e-07 rad, 11.7 M steps/s with the graph at 16 384 pendulums, same address True, +2 rad/s push), lesson tests 8 quick + 3 heavy passed, root suite 47 passed, 1 skipped, 1 deselected. One fact checked while commenting: MuJoCo Warp stores the state in 32-bit floats (`data.qpos.dtype` is `float32`), native MuJoCo in 64-bit, which explains the gap of step 4.
- **Rule exception approved by Antoine**: `rules.md` ("Comments explain why, not what") now says that lesson code also explains what it does, for learners.
- **`requirements-jetson.txt`**: `pyopengl==3.1.10` added, for the fresh venv test. It was pinned in `warp_torch`, where the resolver had chosen 4.0.0 and EGL rendering had been checked with 3.1.10.
- **Fresh venv by Antoine (2026-12-16)**, `~/venvs/lesson00_fresh` (53 packages), made in two installs, each run as a dry run first:
  - torch from PyTorch's index alone: `--index-url https://download.pytorch.org/whl/cu132 torch==2.15.0`, with no extra index;
  - then `requirements-jetson.txt` from PyPI. torch stayed `2.15.0+cu132`.
  - Versions installed: mujoco 3.17.0, mujoco-warp 3.17.0, warp-lang 1.18.0, numpy 2.5.4, pillow 13.0.0, matplotlib 3.11.2, pytest 9.2.0, pyopengl 3.1.10.
  - Antoine ran the 7 scripts: all ran correctly. Lesson tests: 8 quick passed, 3 heavy passed.
  - This does not yet cover step 7, which needs the new `INSTALL.md` from the install guide task. It does show that the requirements file and the two-step install work.
- Antoine's step 7 (2026-12-16): every link works; two were labelled only "Documentation" although they point to MuJoCo and MuJoCo Warp. They are renamed "MuJoCo documentation" and "MuJoCo Warp documentation", and the PyTorch one, labelled the same way, becomes "PyTorch documentation".
- **Approval (RM-08), 2026-12-16**: Antoine approves lesson 00. Its content is final; it changes only to fix errors that are reported.

### `/kit:validate` (2026-12-16)

My own checks:
- `py_compile` passes on every Python file of the lesson and on `check_setup.py`;
- the lesson's tests: 8 quick passed, 3 heavy passed;
- the root suite: 47 passed;
- `check_setup.py` prints `OK`;
- without a GPU, `start_gpu()` prints its new message;
- every revised criterion is ✅.

Critical reviewer (`kit:critique`): no security flaw, nothing blocking. Antoine had approved the lesson as final, but its rule allows fixing reported errors, so the 7 points below were all fixed with his agreement:

| No. | Objection | Answer |
|---|---|---|
| 1 | `results/speed.csv` holds a later run than the table of the lesson (11 777 700 against 11 779 282 steps/s, under 1 %), while this sheet said the file held the reference run | **Fixed** (Antoine's choice: align on the file). The table, the MJX comparison, the summary and the ratio (2.7 times) now quote the file; the note on the run says where the file comes from |
| 2 | Wrong reason for the dedicated stream: the lesson said a CUDA graph cannot be recorded on "the default stream". Warp alone records fine on its own default stream; the one that fails is **PyTorch's** default stream, the null stream | **Fixed** in the lesson, `start_gpu`, `GLOSSARY.md`, `check_setup.py` and `context.md`: the streams are shared to keep the work in order, and the stream is a new one because PyTorch's default one cannot record. Checked on 2026-12-16: Warp's own stream records, PyTorch's null stream fails with `Warp error: unknown stream` |
| 3 | The lesson's `pytest.ini` spoke of an `env.py` and of "short training" (text copied from the template) | **Fixed**: it now says `import pendulum` and "MuJoCo Warp on the GPU" |
| 4 | The no-GPU message said `Run: python check_setup.py`, which fails from the lesson's folder | **Fixed**: "From the root of the repository, run: python check_setup.py" (the test still matches). The case where PyTorch is missing is left to `check_setup.py` |
| 5 | The lesson's README made the reader install `requirements-jetson.txt` without saying that PyTorch comes first from its own index | **Fixed**: it points to the venv of `INSTALL.md` |
| 6 | "Recording takes a hundredth of a second" (the table says up to 0.03 s), and the `record` column also counts the warm-up step | **Fixed**: "preparing it (one warm-up step, then the recording) takes one to three hundredths of a second", and the comment in `05` says what is timed |
| 7 | A machine path (`/home/antoine/...`) in two old outputs of this sheet | **Fixed**: replaced by `<repository>` |
