# Architecture

## Structure

Target structure (D-009); moving `scripts/` into `lessons/` is in the backlog.

```
README.md                    presentation, status, table of contents, link to the latest version
INSTALL.md                   installation guide for JAX + CUDA, Jetson and x86, Linux or WSL2
GLOSSARY.md                  tutorial glossary
check_setup.py               checks that JAX and MJX run on the GPU
tests/                       tests of the root scripts (see tests/README.md)
lessons/
  00-mujoco-jax-basics/      README.md (the lesson), code, models, requirements-*.txt, tests/
  01-reinforcement-learning/ README.md, motorized pendulum + PPO, requirements-*.txt, tests/
  02-biped-walking/          README.md, model, env, train.py, evaluate.py, policy.npz,
                             results/ (curve, GIF, CSV), requirements-*.txt, tests/
documentation/               project management
checkpoints/, logs/, videos/ local, outside git
```

Current structure:

```
check_setup.py           checks that JAX and MJX run on the GPU
GLOSSARY.md              tutorial glossary (RM-06)
pytest.ini               root test settings: tests/ only, "heavy" marker skipped by default
tests/                   tests of the root files and of the lesson rules (see tests/README.md)
lessons/
  README.md              layout and rules of a lesson folder
  _template/             lesson template: README.md (RM-01 sections), pytest.ini
  00-mujoco-jax-basics/  lesson 00: README.md, pendulum.xml, pendulum.py, 01_ to 06_ scripts,
                         results/, requirements-jetson.txt, pytest.ini, tests/
models/                  MJCF physical models
  pendule_motorise.xml   pendulum with a motor (for lesson 01)
  bipede.xml             planar biped, 6 actuators
scripts/
  train_biped.py         PPO training of the biped (MJX + JAX) and visualization
  biped_policy.npz       latest trained policy
documentation/           project management and documentation
```

## Role of each part

| Part | Does | Does not |
|---|---|---|
| `models/` | Describes the bodies, joints, contacts, actuators and simulation options | No learning logic; the GPU solver settings are in `load_model()` |
| `lessons/00-mujoco-jax-basics/` | Lesson 00: MuJoCo, JAX and MJX basics on the pendulum; `pendulum.py` holds the code shared by its scripts and tested by its tests | Depends on no other folder (D-009); no learning |
| `train_biped.py` — `MjxBiped` | Environment as pure JAX functions: reset, simulation step, reward, fall, automatic reset | Keeps no state outside `EnvState` |
| `train_biped.py` — network and PPO | Actor/critic MLP, Adam, GAE, PPO loss, compiled collection | No external RL library |
| `train_biped.py` — `NativeBiped` / `play` | Replays the policy in native MuJoCo with the viewer | Does not train; must stay identical to `MjxBiped` for the observation, the reset and the fall |
| `check_setup.py` | Checks the setup: GPU seen by JAX, compiled computation and MJX simulation on the GPU, offscreen rendering with EGL; ends with `OK` or `FAILED` | Installs nothing; with the default EGL backend, writes no file and opens no window |

## Recurring procedures

### Change the robot (`models/bipede.xml`)
1. Edit the XML, then check that it loads (command in `rules.md`, Source of truth).
2. If the joints or actuators change: update `JOINT_NAMES`, `ACTION_DIM`, `OBS_DIM`, `RESET_JOINTS` and `TARGET_HEIGHT` in `train_biped.py`.
3. Train again: the old policy is no longer valid.

### Change the reward or the observation
1. Change `MjxBiped` **and** `NativeBiped` the same way (observation, reset, fall).
2. Record the experiment in its `features/` sheet: settings, duration, results.

## Decisions (Décisions)

> One line per decision that commits the future, numbered and never renumbered. A decision that changes becomes "Replaced by D-0nn"; the new one says why.

| No. | Date | Decision | Reason | Rejected | Status |
|---|---|---|---|---|---|
| D-001 | 2026-12-12 | First robot: a biped constrained to the sagittal plane (3 base DOF, 6 joints) | Learn walking without handling lateral balance | A full 3D humanoid from the start | Approved |
| D-002 | 2026-12-13 | Training physics on GPU with MJX; collection, GAE and PPO compiled by JAX | Thousands of environments in parallel, with no CPU/GPU round trip | Native MuJoCo on CPU (first version), MuJoCo Warp (tried on the pendulum) | Approved |
| D-003 | 2026-12-13 | `implicitfast` integrator and 10 solver iterations, set in `load_model()` | RK4 costs 4 evaluations per step, too expensive on GPU | RK4 from the XML | Approved |
| D-004 | 2026-12-12 | PPO written by hand in JAX, without an RL library, for the first explanation of reinforcement learning (lessons 01 and 02) | Understand the algorithm by writing it, and show all of it to the reader | Brax, Stable-Baselines, etc. | Approved (2026-12-13, scoping) |
| D-005 | 2026-12-13 | Policy saved as `.npz`, in the same format for MJX and native MuJoCo | Replay in the native viewer what was learned on GPU | A JAX-specific format | Approved |
| D-006 | 2026-12-13 | Project managed with the method of the `kit-projet` kit (`AGENTS.md`, `documentation/`) | Document each experiment and resume work from one session to the next | Free notes in the README | Approved |
| D-007 | 2026-12-13 | Public content in English (README, lessons, comments, script messages, commits); AI configuration and project management in French | The repository is a tutorial open to everyone; the owner works with Claude in French | All in French; all in English | Replaced by D-019 |
| D-008 | 2026-12-13 | GPU simulation with MJX only, including for the pendulum (the MuJoCo Warp script will be converted) | A single GPU engine to learn and to explain to readers | Keep MuJoCo Warp as a comparison | Approved |
| D-009 | 2026-12-13 | One standalone folder per lesson (`lessons/NN-name/`), numbered 00, 01, 02…: the lesson's code, model, policy and results are all there | A frozen lesson (RM-02) cannot be broken by the evolution of the robot; the reader has everything in one place. Code duplication is accepted, and the lesson says what changes | Shared common code + git tags per lesson | Approved |
| D-010 | 2026-12-13 | Network and optimizer in pure JAX (MLP and Adam written by hand) for lessons 01 and 02 | The reader sees what an optimizer does; the code already exists | Flax and Optax (later, with a reinforcement learning library) | Approved |
| D-011 | 2026-12-13 | Dependency files per lesson with exact versions, one per platform if needed (`requirements-jetson.txt`, `requirements-x86.txt`); one common guide to install JAX with CUDA on Jetson and on x86 | A frozen lesson must stay installable while JAX and MuJoCo evolve fast | A single dependency file for the whole repository | Approved |
| D-012 | 2026-12-13 | Tools: headless rendering with `mujoco.Renderer` and `MUJOCO_GL=egl`, GIFs with Pillow, curves as CSV + matplotlib, tests with pytest (JAX on CPU, quick ones before commit, heavy ones at the end of a milestone, in `lessons/NN/tests/`), style with ruff | Few dependencies, widely used, working on ARM and x86 | imageio/ffmpeg for GIFs, TensorBoard for curves | Approved (EGL rendering confirmed on the Jetson GPU, 2026-12-14) |
| D-013 | 2026-12-13 | The `scripts/` folder is moved into `lessons/` then deleted; the current `biped_policy.npz` policy is not published as is | A single organization; the published policy is the one that passes the evaluation protocol (RM-03) | Keep `scripts/` alongside | Approved |
| D-014 | to decide | Reinforcement learning library after the pure-JAX lessons: Brax PPO (JAX, plugs directly into MJX) or PyTorch / Stable-Baselines3 (needs to pass the data from JAX to PyTorch at every step, which loses the all-GPU benefit of MJX) | To be studied when the lesson needs it | — | To be confirmed |
| D-015 | 2026-12-13 | Training and evaluation protocol in MJX; GIF and visualization with native MuJoCo | Keep MJX (fast, on GPU) and the MuJoCo display; the physics gap between the two is accepted and monitored (risk) | A single reference engine (native MuJoCo on CPU) for the numbers and the GIF | Approved (critical reviewer's objection set aside by Antoine) |
| D-016 | 2026-12-13 | MIT license for the whole repository, including the lesson text, the images and the policies | A single, simple license | CC BY 4.0 for text and images (better suited to non-software content) | To be confirmed |
| D-017 | 2026-12-13 | Milestones kept as they are (milestone 2 not split); effort concentrated at the start of the project | Antoine plans many hours at the start | Split milestone 2 into tools / criterion reached (critical reviewer's objection) | Approved |
| D-018 | 2026-12-13 | The three lessons of the first version are made to work on the Jetson AGX Thor first; x86 compatibility (EQ-11) is handled later | Antoine's priority: lessons that work before porting; the x86 PC is not set up yet | Check both machines at every milestone | Approved (date and milestone of x86 compatibility to be set, Q5) |
| D-019 | 2026-12-13 | Everything in the repository is in English, `documentation/` included; only the AI configuration (`AGENTS.md`, `CLAUDE.md`, `.claude/`, `garde-fous.json`, `capteurs.json`) stays in French, like the conversations with Claude. Headings keep the French keywords the kit plugin looks for, in parentheses | `documentation/` is public on GitHub and read by the tutorial's readers | Keep `documentation/` in French (D-007); translate the headings fully (would break the kit plugin) | Approved |
| D-020 | 2026-12-15 | Each lesson is tested in its own pytest process, with its own `pytest.ini` (`pythonpath = .`, `heavy` marker skipped by default); from the root, `python -m pytest` runs the root tests, and `tests/test_lessons_run.py` starts each lesson's pytest one after the other | Lessons copy code from each other on purpose (D-009): in a single process, two `env.py` would clash and a lesson's tests could silently test another lesson's code | One pytest run with `--import-mode=importlib` (collects test files of the same name, but not modules of the same name); modules loaded by path under a unique name; module names prefixed by the lesson | Approved |
