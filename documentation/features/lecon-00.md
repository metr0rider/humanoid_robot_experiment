# Feature: Lesson 00 — MuJoCo and JAX basics on the pendulum

**Status**: 🟡 In progress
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
| 11 | Antoine has read the lesson and approved it for publication (RM-08) | Approval written in this sheet, with the date | ⬜ to prove |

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

- [ ] Step 7 — Antoine installs the lesson's requirements in a fresh venv and runs its scripts and tests (criterion 8), reads the lesson, clicks the documentation links, and writes his approval in this sheet (criteria 10, 11).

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
rootdir: /home/antoine/Documents/mujoco/mujoco-apprentissage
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
rootdir: /home/antoine/Documents/mujoco/mujoco-apprentissage/lessons/00-mujoco-jax-basics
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
