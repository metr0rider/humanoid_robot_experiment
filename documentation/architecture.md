# Architecture

## Structure

Target structure (D-009); moving `scripts/` into `lessons/` is in the backlog.

```
README.md                    presentation, status, table of contents, link to the latest version
INSTALL.md                   installation guide for MuJoCo Warp + PyTorch with CUDA, Jetson (x86 Linux and WSL2 later, D-018, D-025)
GLOSSARY.md                  tutorial glossary
check_setup.py               checks that PyTorch, Warp and MuJoCo Warp run on the GPU
jax-examples/                JAX code kept as examples, not maintained (D-026)
tests/                       tests of the root scripts (see tests/README.md)
lessons/
  00-mujoco-warp-pytorch-basics/ README.md (the lesson), code, models, requirements-*.txt, tests/
  01-reinforcement-learning-pendulum/ README.md, motorized pendulum + PPO, policy.npz, results/,
                             requirements-*.txt, tests/
  02-biped-walking/          README.md, model, env, train.py, evaluate.py, policy.npz,
                             results/ (curve, GIF, CSV), requirements-*.txt, tests/
documentation/               project management
checkpoints/, logs/, videos/ local, outside git
```

Current structure:

```
check_setup.py           checks that PyTorch, Warp and MuJoCo Warp run on the GPU
jax-examples/            JAX code kept as examples, not maintained (D-026): check_setup.py of the JAX period,
                         README.md, requirements-jetson.txt
GLOSSARY.md              tutorial glossary (RM-06)
pytest.ini               root test settings: tests/ only, "heavy" marker skipped by default
ruff.toml                settings of ruff (common mistakes in the Python code)
tests/                   tests of the root files and of the lesson rules (see tests/README.md)
lessons/
  README.md              layout and rules of a lesson folder
  _template/             lesson template: README.md (RM-01 sections), pytest.ini
  00-mujoco-warp-pytorch-basics/  lesson 00: README.md, pendulum.xml, pendulum.py, 01_ to 07_ scripts,
                         results/, requirements-jetson.txt, requirements-jetson-lock.txt, pytest.ini, tests/
  01-reinforcement-learning-pendulum/  lesson 01, code ready, text to be written (milestone 3): README.md,
                         motorized_pendulum.xml, pendulum.py (train, render), pendulum_env.py, ppo.py, evaluate.py,
                         make_gif.py, policy.npz (reference weights), results/, requirements-*.txt, pytest.ini, tests/;
                         checkpoints/ (what the reader trains) is outside git
  02-biped-walking/      lesson 02, code being written (milestone 2): README.md, biped.xml, biped.py (train, render),
                         biped_env.py, ppo.py (the one of lesson 01, larger networks), requirements-*.txt,
                         pytest.ini, tests/; no reference weights yet (D-041); checkpoints/ is outside git
models/                  MJCF physical models
  pendule_motorise.xml   pendulum with a motor (the first model; lesson 01 has its own copy)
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
| `lessons/00-mujoco-warp-pytorch-basics/` | Lesson 00: MuJoCo, MuJoCo Warp and PyTorch basics on the pendulum (JAX and MJX presented as the alternative); `pendulum.py` holds the code shared by its scripts and tested by its tests | Depends on no other folder (D-009); no learning |
| `lessons/01-…/pendulum_env.py` | The exercise of the motorized pendulum: observation, reward, starts, ends; the batch on the GPU (`PendulumEnv`), and one pendulum in native MuJoCo for the window and the GIF | Knows nothing about the learning |
| `lessons/01-…/ppo.py` | PPO by hand in PyTorch: networks, collection, GAE, losses, update, training loop, `.npz` files | Knows nothing about the pendulum: only the contract of the environment (D-038) |
| `lessons/01-…/pendulum.py`, `evaluate.py`, `make_gif.py` | Commands: `train` and `render`; RM-03 protocol, on the GPU or in native MuJoCo (`--native`); GIF without a screen | Never write the reference files of the lesson (`policy.npz`, `results/`) by default |
| `lessons/02-…/biped_env.py` | The exercise of the biped: observation, reward, fall, starts, ends (rules of `MjxBiped`); the batch on the GPU (`BipedEnv`), and one biped in native MuJoCo for the window. The same rule functions serve both | Knows nothing about the learning |
| `lessons/02-…/ppo.py`, `biped.py` | The PPO of lesson 01, the same code (root test `test_the_lessons_share_the_same_ppo`) with 128 neurons; commands `train` and `render`, the settings of the biped in `biped.SETTINGS` | No reference weights written by default |
| `train_biped.py` — `MjxBiped` | Environment as pure JAX functions: reset, simulation step, reward, fall, automatic reset | Keeps no state outside `EnvState` |
| `train_biped.py` — network and PPO | Actor/critic MLP, Adam, GAE, PPO loss, compiled collection | No external RL library |
| `train_biped.py` — `NativeBiped` / `play` | Replays the policy in native MuJoCo with the viewer | Does not train; must stay identical to `MjxBiped` for the observation, the reset and the fall |
| `check_setup.py` | Checks the setup: versions, PyTorch on the GPU, Warp sees the GPU, MuJoCo Warp simulates on the GPU (read by PyTorch without copy, replayed as a CUDA graph, compared with native MuJoCo), offscreen rendering with EGL; ends with `OK` or `FAILED` | Installs nothing; with the default EGL backend, opens no window and writes only Warp's cache of compiled GPU code (`~/.cache/warp`) |
| `jax-examples/` | Keeps the JAX code of the tutorial's JAX period as examples, with the versions it last ran with (D-026) | Not maintained, not run by the root tests; nothing in the lessons imports it |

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
| D-002 | 2026-12-13 | Training physics on GPU with MJX; collection, GAE and PPO compiled by JAX | Thousands of environments in parallel, with no CPU/GPU round trip | Native MuJoCo on CPU (first version), MuJoCo Warp (tried on the pendulum) | Replaced by D-021 (2026-12-15) |
| D-003 | 2026-12-13 | `implicitfast` integrator and 10 solver iterations, set in `load_model()` | RK4 costs 4 evaluations per step, too expensive on GPU | RK4 from the XML | Approved |
| D-004 | 2026-12-12 | PPO written by hand in JAX, without an RL library, for the first explanation of reinforcement learning (lessons 01 and 02) | Understand the algorithm by writing it, and show all of it to the reader | Brax, Stable-Baselines, etc. | Approved; language changed by D-022 (2026-12-15): PPO by hand in PyTorch |
| D-005 | 2026-12-13 | Policy saved as `.npz`, in the same format for MJX and native MuJoCo | Replay in the native viewer what was learned on GPU | A JAX-specific format | Approved; for D-021, PyTorch policies are exported to `.npz` with the same key names, actor only for now (full export with critic and `log_std`: port of the biped) |
| D-006 | 2026-12-13 | Project managed with the method of the `kit-projet` kit (`AGENTS.md`, `documentation/`) | Document each experiment and resume work from one session to the next | Free notes in the README | Approved |
| D-007 | 2026-12-13 | Public content in English (README, lessons, comments, script messages, commits); AI configuration and project management in French | The repository is a tutorial open to everyone; the owner works with Claude in French | All in French; all in English | Replaced by D-019 |
| D-008 | 2026-12-13 | GPU simulation with MJX only, including for the pendulum (the MuJoCo Warp script will be converted) | A single GPU engine to learn and to explain to readers | Keep MuJoCo Warp as a comparison | Replaced by D-021 (2026-12-15) |
| D-009 | 2026-12-13 | One standalone folder per lesson (`lessons/NN-name/`), numbered 00, 01, 02…: the lesson's code, model, policy and results are all there | A frozen lesson (RM-02) cannot be broken by the evolution of the robot; the reader has everything in one place. Code duplication is accepted, and the lesson says what changes | Shared common code + git tags per lesson | Approved |
| D-010 | 2026-12-13 | Network and optimizer in pure JAX (MLP and Adam written by hand) for lessons 01 and 02 | The reader sees what an optimizer does; the code already exists | Flax and Optax (later, with a reinforcement learning library) | Replaced by D-022 (2026-12-15) |
| D-011 | 2026-12-13 | Dependency files per lesson with exact versions, one per platform if needed (`requirements-jetson.txt`, `requirements-x86.txt`); one common guide to install JAX with CUDA on Jetson and on x86 | A frozen lesson must stay installable while JAX and MuJoCo evolve fast | A single dependency file for the whole repository | Approved; the common guide now installs the stack of D-021 (PyTorch, Warp, MuJoCo Warp), not JAX (2026-12-16) |
| D-012 | 2026-12-13 | Tools: headless rendering with `mujoco.Renderer` and `MUJOCO_GL=egl`, GIFs with Pillow, curves as CSV + matplotlib, tests with pytest (JAX on CPU, quick ones before commit, heavy ones at the end of a milestone, in `lessons/NN/tests/`), style with ruff | Few dependencies, widely used, working on ARM and x86 | imageio/ffmpeg for GIFs, TensorBoard for curves | Approved (EGL rendering confirmed on the Jetson GPU, 2026-12-14); test device changed by D-024 (2026-12-16) |
| D-013 | 2026-12-13 | The `scripts/` folder is moved into `lessons/` then deleted; the current `biped_policy.npz` policy is not published as is | A single organization; the published policy is the one that passes the evaluation protocol (RM-03) | Keep `scripts/` alongside | Approved; revised on 2026-12-17 (D-029): until the port, the policy stays in the repository with its measured result |
| D-014 | 2026-12-15 (settled) | Reinforcement learning library after the pure-JAX lessons: Brax PPO (JAX, plugs directly into MJX) or PyTorch / Stable-Baselines3 (needs to pass the data from JAX to PyTorch at every step, which loses the all-GPU benefit of MJX) | To be studied when the lesson needs it | — | Settled by D-022 (2026-12-15) |
| D-015 | 2026-12-13 | Training and evaluation protocol in MJX; GIF and visualization with native MuJoCo | Keep MJX (fast, on GPU) and the MuJoCo display; the physics gap between the two is accepted and monitored (risk) | A single reference engine (native MuJoCo on CPU) for the numbers and the GIF | Replaced by D-023 (2026-12-15) |
| D-016 | 2026-12-13 | MIT license for the whole repository, including the lesson text, the images and the policies | A single, simple license | CC BY 4.0 for text and images (better suited to non-software content) | Confirmed by Antoine on 2026-12-16; files taken from other projects keep their own license (`third-party-notices.md`) |
| D-017 | 2026-12-13 | Milestones kept as they are (milestone 2 not split); effort concentrated at the start of the project | Antoine plans many hours at the start | Split milestone 2 into tools / criterion reached (critical reviewer's objection) | Approved |
| D-018 | 2026-12-13 | The three lessons of the first version are made to work on the Jetson AGX Thor first; x86 compatibility (EQ-11) is handled later | Antoine's priority: lessons that work before porting; the x86 PC is not set up yet | Check both machines at every milestone | Approved ; x86 compatibility is milestone 4, `v1.1` (D-034) |
| D-019 | 2026-12-13 | Everything in the repository is in English, `documentation/` included; only the AI configuration (`AGENTS.md`, `CLAUDE.md`, `.claude/`, `garde-fous.json`, `capteurs.json`) stays in French, like the conversations with Claude. Headings keep the French keywords the kit plugin looks for, in parentheses | `documentation/` is public on GitHub and read by the tutorial's readers | Keep `documentation/` in French (D-007); translate the headings fully (would break the kit plugin) | Approved |
| D-020 | 2026-12-15 | Each lesson is tested in its own pytest process, with its own `pytest.ini` (`pythonpath = .`, `heavy` marker skipped by default); from the root, `python -m pytest` runs the root tests, and `tests/test_lessons_run.py` starts each lesson's pytest one after the other | Lessons copy code from each other on purpose (D-009): in a single process, two `env.py` would clash and a lesson's tests could silently test another lesson's code | One pytest run with `--import-mode=importlib` (collects test files of the same name, but not modules of the same name); modules loaded by path under a unique name; module names prefixed by the lesson | Approved |
| D-021 | 2026-12-15 | Simulation and learning stack for the rest of the tutorial: GPU physics with MuJoCo Warp, networks and learning with PyTorch, arrays shared between them without copy (`wp.to_torch`, one CUDA stream, physics replayed as a CUDA graph). Replaces D-002 and D-008; policies exported to the `.npz` format of D-005, actor only for now (`load_policy` of `scripts/train_biped.py` cannot read them; full export in the port of the biped) | Measured on the Jetson on the biped (`features/choix-pile.md`): same learning results as the JAX stack at equal initialization (mean return 1 960 against 1 924, no falls), training 1.65 times faster at 1 024 environments and 3.7 times at 4 096, start in 1 to 2 s instead of 30 s; PyTorch and RSL-RL are the most widespread tools for GPU robot learning; the JAX ecosystem lags (Brax against JAX 0.12) | All JAX: MJX + PPO by hand in JAX (slower physics, MJX stops scaling); MJX with its Warp implementation (could match, not runnable here: tracer error); MuJoCo Warp + Stable-Baselines3 (no vectorized GPU training) | Approved by Antoine |
| D-022 | 2026-12-15 | Reinforcement learning taught by hand first, in PyTorch: PPO, network and Adam written in a few hundred lines (lessons 01 and 02); then RSL-RL, used directly with MuJoCo Warp; mjlab later. Settles D-014, replaces D-010, changes the language of D-004 | Understand before using (D-004 kept in spirit); RSL-RL is the reference PPO for thousands of GPU environments (Isaac Lab, mjlab); the stack was judged with RSL-RL, accepted by Antoine because it comes after the hand-written examples | Brax (JAX); Stable-Baselines3 (CPU environments); mjlab from the start (hides the environment) | Approved by Antoine; specified on 2026-12-16 (scoping revision): RSL-RL comes in lesson 03, after the first version, so v1.0 relies only on the PPO written by hand (risk in `cadrage.md`); specified on 2026-12-17: "by hand" covers the whole PPO (GAE, loss, training loop); the layers of the network, autograd and Adam are those of PyTorch, which EF-04 teaches |
| D-023 | 2026-12-15 | Training and evaluation protocol in MuJoCo Warp; GIF and visualization with native MuJoCo; a common evaluator in native MuJoCo can compare policies across engines. Replaces D-015 | Same split as D-015 with the new GPU engine; the gap between MuJoCo Warp and native MuJoCo was measured of the same order as MJX's (about 1e-3 after 0.1 s, 2e-2 after 1 s on the biped, float32 contacts) | MJX for the protocol | Approved by Antoine |
| D-024 | 2026-12-16 | Tests (quick before commit, heavy at the end of a milestone) run on the NVIDIA GPU; a GPU is required to run them, as for the lessons. Changes the test device of D-012 (JAX on CPU) | MuJoCo Warp and CUDA graphs need the GPU; the lessons already require an NVIDIA GPU, so a CPU-only path would be tested for nobody | Keep the tests without GPU physics (PPO, GAE, reward) on CPU | Approved by Antoine (scoping revision) |
| D-025 | 2026-12-16 | The installation guide covers Linux and WSL2 only; native Windows is excluded by choice, even though PyTorch and Warp run on it | A single guide to write and test; WSL2 will be checked with the x86 PC (D-018) | Say that native Windows may work, without support | Approved by Antoine (scoping revision) |
| D-026 | 2026-12-16 | JAX code leaves the tutorial but is kept, in a root folder `jax-examples/` of JAX code examples: the JAX `check_setup.py` now, `scripts/train_biped.py` after its port (backlog). Each file keeps the versions it last ran with (`jax-examples/requirements-jetson.txt`); not maintained, not collected by the root `pytest` (`testpaths = tests`), and outside EQ-03: its versions are not audited with `pip-audit`, as its README says | Antoine's choice: readers who use JAX keep working examples, and the comparison of D-021 stays visible | Delete the JAX code (history only); keep it in place next to the new code | Approved by Antoine |
| D-027 | 2026-12-17 | Each lesson has two dependency files per platform: `requirements-jetson.txt` (direct packages, the one to install) and `requirements-jetson-lock.txt` (full list of the tested environment). The lock files are audited with `pip-audit` before every public version, by hand (`dev.md`). Extends D-011 | 45 of the 54 installed packages were chosen by pip on the day of the install; the audit must cover them, torch included | Direct packages only; an audit script in the repository | Approved by Antoine |
| D-028 | 2026-12-17 | Ruff (version fixed in `ruff.toml`, mistakes only) and the quick tests run before each commit (automatic merge commits excepted), in the git hook `.githooks/pre-commit`; the same checks are in `capteurs.json` for the assistant. Ruff comes from `uvx` or from pip. Completes D-012 | The kit's `avant_commit` checks only run for the assistant's commits, and Antoine makes the commits here; nobody has to install uv to commit; ruff stays out of the lessons' package lists | `avant_commit` alone; uv required; automatic formatting (it would rewrite lesson 00, which is final) | Approved by Antoine |
| D-029 | 2026-12-17 | `scripts/biped_policy.npz` is published as an early experiment, with its measured result in the README (0.63 m/s, 1 fall in 10, gait not measured). Revises D-013 | Readers can replay it with `--render`, and the README says what it is worth; it is not the result of a lesson (RM-03 applies to those) | Remove it until lesson 02 | Approved by Antoine; gait measured on 2026-12-18 (`features/portage-bipede.md`, step 7): its legs move together, they never cross |
| D-030 | 2026-12-17 | The installation guide clones the latest published version (`git clone --branch v0.1`), not `main`; the number is changed in `INSTALL.md` and in the README at each version | `main` holds the work in progress: a beginner would get an unfinished state | Clone `main` with a warning | Approved by Antoine |
| D-031 | 2026-12-17 | The git history is published as it is, with Antoine's name and Gmail address in the commits | Antoine also gives this address as the contact on their GitHub page; rewriting the history would break the commit numbers quoted in the lessons | Rewrite the history before opening the repository | Approved by Antoine |
| D-032 | 2026-12-17 | The repository stays private until `v1.0`; `v0.1` and `v0.2` are tagged in private | Antoine's choice: open it with the complete first version | Open it at `v0.1` | Decided by Antoine |
| D-033 | 2026-12-17 | Order of milestone 2: PPO by hand in PyTorch on the motorized pendulum, port of the biped without any change, end by time limit separated from the fall, evaluation and GIF, baseline measurement and thresholds of the walking criterion, reward, then the old JAX code moved. The milestone is not split (D-017) | The hand-written PPO was never tried: a mistake is easier to find on a pendulum; the thresholds are set before trying to reach them. Only the code of lesson 01 is brought forward, its text stays in milestone 3 | Port the biped directly with the new PPO | Approved by Antoine |
| D-034 | 2026-12-17 | x86 PCs are covered by `v1.1` (milestone 4), after the repository is opened at `v1.0`. Settles Q5, completes D-018 | Antoine's choice: open with the lessons complete on the Jetson | Check the PC before `v1.0` (recommended by Claude: most readers with an NVIDIA GPU have a PC) | Decided by Antoine |
| D-035 | 2026-12-17 | Walking and running are defined by a target speed that the reward asks to follow, instead of going as fast as possible: 0.5 to 1.0 m/s for the walk, the running speed set after the baseline measurement. Two trainings, one policy per gait, same robot and same code. Running is optional, in lesson 02, tried once the walk passes its criterion, with three settings at most | The policies of `choix-pile.md` already move at 1.65 to 1.81 m/s: "faster than the walk" meant nothing; going from one gait to the other becomes a change of settings, which is what Antoine wants to show | One policy with a commanded speed (changes the observation, harder to train; possible later lesson); running in a later lesson | Approved by Antoine |
| D-036 | 2026-12-17 | The first version and the x86 version stay on MuJoCo 3 and its pinned versions; MuJoCo 4 is explored in `v1.2` (milestone 5). At milestone 3, only vulnerabilities and broken installs are checked | Changing version after milestone 2 would mean redoing the trainings, the thresholds and the results | Evaluate MuJoCo 4 at milestone 3 | Approved by Antoine |
| D-037 | 2026-12-17 | A frozen lesson can also change to support a new platform, if its published results stay the same (RM-02) | `v1.1` adds x86 dependency files to lessons frozen at `v1.0` | Separate lessons for PCs | Approved by Antoine |
| D-038 | 2026-12-17 | Contract between an environment and the hand-written PPO: `num_envs`, `obs_dim`, `action_dim`, `reset()`, `step(action)` that returns `(obs, reward, failed, timed_out, final_obs)`. `failed` and `timed_out` are never both true; `final_obs` is the observation from before the new start, always finite; the environment restarts finished episodes by itself and applies `tanh` to the action | The GAE needs the value of the state reached at a time limit; a pendulum only ends that way. The same `ppo.py` will serve the biped | A single `done` (wrong values at the time limit); RSL-RL's correction added to the reward (approximate, hard to explain) | Approved by Antoine with the plan of `features/ppo-pendule.md`; used unchanged by the biped of lesson 02 (D-040) |
| D-039 | 2026-12-17 | Three additions to the textbook PPO, all settings of `ppo.Settings`: a batch is skipped, for the actor and for the critic, when the estimated KL divergence from the policy that collected is above 0.02 (the next batches are still tried); rewards multiplied by 0.1 for the learning; a number of batches (8) instead of a batch size | Measured (`features/ppo-pendule.md`): without the first, a solved exercise was lost again once the noise was small; without the second, the easy case failed at 12 M actions on 3 seeds out of 3; the third lets the number of environments be lowered alone (EF-07) | Entropy bonus (no better); minimum noise (dips on the way); adaptive learning rate as RSL-RL (not tried) | Approved by Antoine on 2026-12-17; on the biped, compare with a critic that keeps learning on the skipped batches (task 2 of milestone 2); compared on the biped, 20 M steps, 3 seeds (`features/portage-bipede.md`, step 4): textbook 1 764.1, with the two additions 1 806.8, critic always learning 1 842.9, gaps smaller than the spread between seeds: lesson 02 keeps the textbook PPO (`reward_scale` 1, no limit), the critic variant is dropped |
| D-040 | 2026-12-18 | In lesson 02, the end of the 16 seconds is `timed_out`, not `failed`: the GAE keeps the value of the state reached. The exact port of `scripts/train_biped.py`, which counts it as a failure, was measured first | Same 3 seeds, 50 M steps (`features/portage-bipede.md`, steps 5 and 6): mean return 2 060.3 against 1 953.3, each seed above the best of the exact port, no fall, same speed; the noise of the actions and the error of the critic end much lower | Keep the rule of the JAX version | Approved by Antoine with the plan (rule written before the runs: kept if the goal of Q3 is still reached) |
| D-041 | 2026-12-18 | Lesson 02 gives no reference weights for now: the reader trains (about 6 min on the Jetson), and `render` asks to; the weights measured during the port stay in `features/portage-bipede/` | The reward changes at task 5 of milestone 2: weights given now would be outdated | A `policy.npz` in the lesson, as for the pendulum | Approved by Antoine (Q5 of `features/portage-bipede.md`). Temporary exception to EQ-12 (each lesson gives its pre-trained policy): lifted before `v1.0`, when lesson 02 is written with the final reward (backlog, lesson 02 of milestone 3) |
