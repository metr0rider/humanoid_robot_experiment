# Project context

## Description

Personal experimentation repository to learn physics simulation with MuJoCo and GPU reinforcement learning, with the aim of making humanoid robots walk. It moves forward in steps: a pendulum simulated on CPU, batched simulation on GPU, then a planar biped trained by PPO entirely on GPU. The stack moves from JAX + MJX to MuJoCo Warp + PyTorch (D-021, 2026-12-15): `jax-examples/biped/train_biped.py` below is still the JAX version; its port is lesson 02. Each experiment must document its goal, method, implementation and results (`features/`).

## Technologies

- Python 3 (standalone scripts, no package; tests in `tests/`).
- Native MuJoCo 3.x (`mujoco`): model loading, CPU simulation, viewer.
- Target stack (D-021, D-022): MuJoCo Warp (`mujoco_warp`) and NVIDIA Warp (`warp`) for the batched GPU physics; PyTorch with CUDA for networks, PPO by hand, then RSL-RL; arrays shared without copy (`wp.to_torch`, one CUDA stream, CUDA graphs). Prototype on the biped: `features/choix-pile/b/biped_warp.py`; versions in `features/choix-pile.md`.
- Earlier code, kept as an example: MJX (`mujoco.mjx`, the physics in JAX) and JAX with CUDA (network, PPO, XLA compilation) in `jax-examples/biped/train_biped.py` (runs in a JAX environment, not maintained, D-047); lesson 00 and `check_setup.py` moved to the new stack on 2026-12-16; the JAX check is kept in `jax-examples/` (D-026).
- Tools (D-012): Pillow (GIF), matplotlib (curves), pytest, and ruff for common mistakes in the code; ruff and the quick tests run before each commit (D-028).
- NumPy: saving the policy (`.npz`).
- Hardware: NVIDIA Jetson AGX Thor (Linux aarch64, JetPack 7.2.2, CUDA 13.2, NVIDIA Thor GPU); checks on an x86_64 PC with an NVIDIA GPU later (EQ-11, D-018).

## How it works

Biped training in JAX, the example kept from before the tutorial (`jax-examples/biped/train_biped.py --train`):
1. Load `models/bipede.xml`, tune the solver for the GPU, transfer to MJX.
2. Reset 1024 environments in parallel (`vmap`), each with a small posture perturbation.
3. Collection: 64 steps per environment (`lax.scan`), one action every 4 physics steps (50 Hz), automatic reset of finished episodes.
4. Advantages with GAE, then PPO update (5 epochs, minibatches of 8192); everything is compiled, with no CPU/GPU round trip.
5. Log every 5 updates and save the policy to `jax-examples/biped/biped_policy.npz`.

Visualization (`--render`): the policy is replayed in native MuJoCo with the viewer, because MJX displays nothing.

Motorized pendulum, lesson 01 (`lessons/01-reinforcement-learning-pendulum/`), on the new stack:
1. `python pendulum.py train`: 1 024 pendulums in MuJoCo Warp, PPO by hand in PyTorch, everything on the GPU; 20 M actions in 101 s on the Jetson. Writes `checkpoints/policy.npz` and its log, and keeps those of the training before.
2. `python evaluate.py`: 10 episodes then 100 others, against the goal set beforehand (reached: 10/10 and 100/100 with 3 training seeds).
3. `python pendulum.py render` (window) or `python make_gif.py` (no screen): the same episodes in native MuJoCo. All the options: `python pendulum.py -h`.

Biped, lesson 02 (`lessons/02-biped-walking/`), the port of the JAX training, code and text written (milestone 3):
1. `python biped.py train`: 1 024 bipeds in MuJoCo Warp, the PPO of lesson 01 with 128 neurons; 50 M actions in about 5.5 min on the Jetson (151 000 actions/s; 7.5 min with the mirror loss of the walk). Writes `checkpoints/policy.npz`, its log and `policy.json` (its settings), and keeps those of the training before. Every term of the reward and of the fall is an option (`-h`); the terms of the walk (steps, lifted feet, alike steps) are off by default (D-042).
2. `python biped.py render`: the trained biped in a window, native MuJoCo, real speed: your `checkpoints/policy.npz`, or else the walk of the lesson, `policies/walk.npz`; the five policies of the lesson are in `policies/` (D-041 lifted).
3. `python evaluate.py`: the protocol RM-03 in MuJoCo Warp (seeds 0 to 9, then 100 to 199) with every measure of the walk of `cadrage.md` → Success, plus the steps of each foot; `--behaviour` judges one of the five behaviours of the gallery (D-043, D-046). `--native` without GPU, `--compare` both engines. `python plot.py` draws a training or an episode, `python make_gif.py` an episode into a GIF, without a screen.
4. Measured on 2026-12-18, 3 seeds, native evaluator of `features/choix-pile/evaluate.py`: no fall in 30 episodes, mean return 2 060.3, 1.55 to 1.61 m/s; the robot alternates its feet (`features/portage-bipede.md`). Measured again on 2026-12-19 with `evaluate.py` (seed 1): 0/10 and 0/100 for now, every episode too fast (1.61 m/s); its left foot drags, all its counted steps are those of the right foot (`features/evaluation-bipede.md`).
5. The gallery (`features/galerie-comportements.md`, D-046): `python biped.py train --preset <name>` with `stand`, `limp`, `walk`, `run` (`presets/*.json`); `fall` is the stage at 2 % of `walk` (`--save-at 2`). Reached: stand 3/3, limp 3/3; walk 3/4 and run 3/5 counting the seeds where their settings were tuned, 2/3 each on new seeds; fall 3/3 (stage at 2 % of the walk). A seed may fail: try another (`--seed`).

## Data

| Object | Where it lives | Role |
|---|---|---|
| MJCF models | `models/pendule_motorise.xml`, `bipede.xml`; each lesson has its own copy (`lessons/00-…/pendulum.xml`, `lessons/01-…/motorized_pendulum.xml`, `lessons/02-…/biped.xml`) | Physical description of the simulated systems |
| Trained policy of the JAX example | `jax-examples/biped/biped_policy.npz` | Actor and critic weights (17→128→128→6 / →1) and `log_std`; overwritten at every save |
| Pendulum policy | `lessons/01-…/policy.npz` (reference), `checkpoints/policy.npz` next to it (yours, outside git) | Same key names as the biped's (3→64→64→1 / →1); (inputs, outputs) matrices, the transpose of PyTorch's |
| Biped policy, lesson 02 | `lessons/02-…/checkpoints/policy.npz` (yours, outside git; `<preset>.npz` after `--preset`); measured ones in `features/portage-bipede/`, `features/reglages-recompense/` and `features/galerie-comportements/` (the published seeds of the gallery in its `final/`) | Same key names, 17→128→128→6 / →1 |
| Settings of a biped training | `policy.json` next to the weights | Seed, steps, PPO, reward, fall, start and mirror settings, versions (D-042, D-045); `render` and `make_gif.py` read its `fall`, `evaluate.py` and `plot.py` its reward too |
| Results of an evaluation of the biped | next to the weights: `policy.evaluation.txt`, `.native-evaluation.txt`, `.comparison.txt`; pictures `policy.training.png`, `policy.episodeN.png`, `policy.gif` (each named as the weights) | Replaced at each run: they are computed from the weights and the log |
| Biped observation | computed in `train_biped.py` and in `lessons/02-…/biped_env.py` (`observe`) | 17 values: pelvis height, tilt and velocities, 6 joint angles and 6 joint velocities |
| MuJoCo log | `MUJOCO_LOG.TXT` (created by MuJoCo on error) | Engine errors, for example a window that cannot open |

No personal data.

## Critical points / pitfalls

- First of all, `python check_setup.py` tells whether PyTorch, Warp and MuJoCo Warp really run on the GPU: a torch installed from PyPI instead of PyTorch's index can be built for another CUDA version or for the CPU only; the check prints the CUDA version torch was built for. Its very first run takes about 30 s (Warp compiles and caches its kernels in `~/.cache/warp`).
- `bipede.xml` declares the RK4 integrator, but `load_model()` replaces it with `implicitfast` and 10 solver iterations: the simulated behaviour is the one of `load_model()`, not of the XML alone.
- The biped is constrained to the sagittal plane (x and z slides, pitch rotation): it cannot fall sideways.
- Changing the joints, actuators or observation changes `OBS_DIM`/`ACTION_DIM`: the old `biped_policy.npz` becomes incompatible.
- The first update includes the XLA compilation (about one minute): the throughput shown at the start is not representative.
- Offscreen rendering (images, GIFs, no window) uses EGL: `MUJOCO_GL=egl` must be set **before** `import mujoco`, because importing MuJoCo already loads the OpenGL backend; an unusable backend makes the import itself fail. Always open `mujoco.Renderer` with `with` (or call `close()`): otherwise EGL prints an `EGLError` traceback when Python exits. On the Jetson, EGL draws on the GPU (`NVIDIA Thor/PCIe`); OSMesa is not installed.
- Brax 0.14.2 (installed in the old `jax_thor_test` venv with MuJoCo Playground) fails with JAX 0.12.0.1: `ppo.train` calls `jax.device_put_replicated`, removed from JAX (observed 2026-12-15). One of the reasons for D-021 (the JAX ecosystem lags behind JAX itself).
- MuJoCo Warp with PyTorch: a CUDA graph cannot be captured on PyTorch's default stream, the null stream ("Warp error: unknown stream", rechecked 2026-12-16; Warp alone captures fine on its own default stream). Create one stream for both (`torch.cuda.set_stream(torch.cuda.Stream())`, then `wp.stream_from_torch(...)`), run Warp's kernels inside `wp.ScopedStream` on it, capture with `wp.ScopedCapture`, replay with `wp.capture_launch` (seen 2026-12-15, `features/choix-pile/b/biped_warp.py`).
- `pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu132 torch==…` also reinstalls torch's dependencies from PyTorch's index, which holds an old setuptools (78.1.0, known vulnerabilities): run the PyPI install of `INSTALL.md` section 5 again afterwards, it pins `setuptools==84.2.1` (found by the review of the install guide, 2026-12-16).
- `pip-audit --path <site-packages>` skips torch `+cu132` ("Dependency not found on PyPI"): audit it by name and version instead, `pip-audit --no-deps -r` on a file containing `torch==2.15.0` (2026-12-16: no known vulnerability). The full procedure, which covers torch, is in `dev.md`, section "Security audit".
- `mujoco_warp.reset_data` is slow when called directly at each step (6.4 ms for 1 024 pendulums, more than 10 physics steps), but almost free when recorded as a CUDA graph (0.02 ms against 6.3 ms on the biped, 2026-12-17). It is needed by a robot that touches something (remembered contacts): `BipedEnv` records it, as the physics.
- PPO by hand: once the noise of the actions is small, an update can move the policy very far and lose a solved exercise; and a critic that must predict large scores (gamma 0.995, 1 point per step: up to 200) learns very slowly. Look at `noise`, `batches_used` and `critic_loss` in the CSV log (D-039).
- The window of `mujoco.viewer.launch_passive` draws in its own thread, and `close()` does not wait for it: a program that ends right after can freeze (`GLXBadDrawable`, seen 2026-12-17). Wait for the thread, as `render` of lesson 01 does.
- A reward is gamed: in the gallery the biped trotted in place, made uneven steps, stopped feet together between steps, stood still, dived forward, crouched still, walked fast instead of running, made quick scissor steps; each time the reward paid it. Look at the GIF and the measures, not at the return alone; a strict rule from the start can also stop all learning (a robot that stands still), and a setting found on one seed may fail on another: try it on several (`features/galerie-comportements.md`).
- `0 × nan` is `nan`: to ignore a value after a failure, use `torch.where`, not a multiplication by a mask.
- MJX with `impl="warp"` in a `vmap`ped environment with automatic reset inside `step` (the structure of `jax-examples/biped/train_biped.py`) fails with `jax.errors.UnexpectedTracerError` (a contact-sized array escapes the transformation); building the data outside, reusing it at reset and unrolling the physics loop did not help (2026-12-15, `features/choix-pile/results/a_mjx_warp_error.txt`). MuJoCo Playground runs MJX `warp` with a different structure (Brax wrappers).
- The He-like initialization of `jax-examples/biped/train_biped.py` (Gaussian √(2/fan_in), also on the output layers) makes the biped learn slowly and very differently from one seed to the next; PyTorch's default initialization (uniform ±1/√fan_in) reached the same reward in 2 to 5 times fewer steps, steadily over 3 seeds (`features/choix-pile.md`, initialization test).
- RSL-RL weighs the value loss as `value_loss_coef × squared error`, while `jax-examples/biped/train_biped.py` uses `vf_coef × 0.5 × squared error`: with the same coefficient 0.5, RSL-RL's value loss weighs twice as much. Halve `value_loss_coef` to reproduce the JAX script exactly.
- A `.gitignore` rule without a leading `/` matches folders of that name at any depth: `_template/`, meant for the kit clone at the root, also hid `lessons/_template/`. Anchor root-only rules (`/_template/`) and check new folders with `git check-ignore -v <path>`.
- A test of how a lesson imports its own code must run pytest from **outside** the lesson folder (`python -m pytest lessons/NN-name`): run from inside, `python -m` already makes the current folder importable, so the test passes even without `pythonpath = .` in the lesson's `pytest.ini` and proves nothing (D-020).
- The `avant_commit` checks of the kit start on any shell command of the assistant with a line that holds the word "git" and then "commit", even inside a text to write; they use the `python` Claude Code was started with. Without the active environment, such a command is refused because of PyTorch missing, not because of the code (seen 2026-12-17). Start Claude Code from the active environment.
- `--render` opens a window: without a display (SSH session), MuJoCo fails with "could not create window" (see `MUJOCO_LOG.TXT`).
- Running `train_biped.py` without an option while a policy exists does nothing.
- In `jax-examples/biped/train_biped.py`, the end of an episode by time limit (800 steps) is treated as a fall in the GAE (no estimate of what comes next). Lesson 02 separates them (D-040): +5.5 % of mean return.
