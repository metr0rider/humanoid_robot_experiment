# Project context

## Description

Personal experimentation repository to learn physics simulation with MuJoCo and reinforcement learning with JAX, with the aim of making humanoid robots walk. It moves forward in steps: a pendulum simulated on CPU, batched simulation on GPU, then a planar biped trained by PPO entirely on GPU (MJX). Each experiment must document its goal, method, implementation and results (`features/`).

## Technologies

- Python 3 (standalone scripts, no package; tests in `tests/`).
- Native MuJoCo 3.x (`mujoco`): model loading, CPU simulation, viewer.
- MJX (`mujoco.mjx`): the same physics written in JAX, vectorized on GPU, used for training.
- JAX with CUDA: neural network, PPO, XLA compilation.
- MuJoCo Warp (`mujoco_warp`, `warp`): a trial of batched GPU simulation (pendulum only), to be replaced by MJX (D-008).
- Planned (D-012): Pillow (GIF), matplotlib (curves), ruff (style). pytest is in use.
- NumPy: saving the policy (`.npz`).
- Hardware: NVIDIA Jetson AGX Thor (Linux aarch64, JetPack 7.2.2, CUDA 13.2, NVIDIA Thor GPU); checks on an x86_64 PC with an NVIDIA GPU later (EQ-11, D-018).

## How it works

Biped training (`scripts/train_biped.py --train`):
1. Load `models/bipede.xml`, tune the solver for the GPU, transfer to MJX.
2. Reset 1024 environments in parallel (`vmap`), each with a small posture perturbation.
3. Collection: 64 steps per environment (`lax.scan`), one action every 4 physics steps (50 Hz), automatic reset of finished episodes.
4. Advantages with GAE, then PPO update (5 epochs, minibatches of 8192); everything is compiled, with no CPU/GPU round trip.
5. Log every 5 updates and save the policy to `scripts/biped_policy.npz`.

Visualization (`--render`): the policy is replayed in native MuJoCo with the viewer, because MJX displays nothing.

## Data

| Object | Where it lives | Role |
|---|---|---|
| MJCF models | `models/pendule_motorise.xml`, `bipede.xml`; each lesson has its own copy (`lessons/00-…/pendulum.xml`) | Physical description of the simulated systems |
| Trained policy | `scripts/biped_policy.npz` | Actor and critic weights (17→128→128→6 / →1) and `log_std`; overwritten at every save |
| Biped observation | computed in `train_biped.py` | 17 values: pelvis height, tilt and velocities, 6 joint angles and 6 joint velocities |
| MuJoCo log | `MUJOCO_LOG.TXT` (created by MuJoCo on error) | Engine errors, for example a window that cannot open |

No personal data.

## Critical points / pitfalls

- First of all, `python check_setup.py` tells whether JAX and MJX really run on the GPU: without the CUDA plugin, JAX falls back to the CPU **without any error**, and everything becomes very slow.
- Scripts `01_` to `03_` build the model path from the current folder (`os.getcwd()`): run them **from the root of the repository**. `train_biped.py` finds the models from its own location.
- `bipede.xml` declares the RK4 integrator, but `load_model()` replaces it with `implicitfast` and 10 solver iterations: the simulated behaviour is the one of `load_model()`, not of the XML alone.
- The biped is constrained to the sagittal plane (x and z slides, pitch rotation): it cannot fall sideways.
- Changing the joints, actuators or observation changes `OBS_DIM`/`ACTION_DIM`: the old `biped_policy.npz` becomes incompatible.
- The first update includes the XLA compilation (about one minute): the throughput shown at the start is not representative.
- Offscreen rendering (images, GIFs, no window) uses EGL: `MUJOCO_GL=egl` must be set **before** `import mujoco`, because importing MuJoCo already loads the OpenGL backend; an unusable backend makes the import itself fail. Always open `mujoco.Renderer` with `with` (or call `close()`): otherwise EGL prints an `EGLError` traceback when Python exits. On the Jetson, EGL draws on the GPU (`NVIDIA Thor/PCIe`); OSMesa is not installed.
- Brax 0.14.2 (installed in the old `jax_thor_test` venv with MuJoCo Playground) fails with JAX 0.12.0.1: `ppo.train` calls `jax.device_put_replicated`, removed from JAX (observed 2026-12-15). To keep in mind for D-014 (Brax PPO versus Stable-Baselines3).
- MuJoCo Warp with PyTorch: a CUDA graph cannot be captured on the default CUDA stream ("Warp error: unknown stream"). Create one stream for both (`torch.cuda.set_stream(torch.cuda.Stream())`, then `wp.stream_from_torch(...)`), run Warp's kernels inside `wp.ScopedStream` on it, capture with `wp.ScopedCapture`, replay with `wp.capture_launch` (seen 2026-12-15, `features/choix-pile/b/biped_warp.py`).
- MJX with `impl="warp"` in a `vmap`ped environment with automatic reset inside `step` (the structure of `scripts/train_biped.py`) fails with `jax.errors.UnexpectedTracerError` (a contact-sized array escapes the transformation); building the data outside, reusing it at reset and unrolling the physics loop did not help (2026-12-15, `features/choix-pile/results/a_mjx_warp_error.txt`). MuJoCo Playground runs MJX `warp` with a different structure (Brax wrappers).
- The He-like initialization of `scripts/train_biped.py` (Gaussian √(2/fan_in), also on the output layers) makes the biped learn slowly and very differently from one seed to the next; PyTorch's default initialization (uniform ±1/√fan_in) reached the same reward in 2 to 5 times fewer steps, steadily over 3 seeds (`features/choix-pile.md`, initialization test).
- RSL-RL weighs the value loss as `value_loss_coef × squared error`, while `scripts/train_biped.py` uses `vf_coef × 0.5 × squared error`: with the same coefficient 0.5, RSL-RL's value loss weighs twice as much. Halve `value_loss_coef` to reproduce the JAX script exactly.
- A `.gitignore` rule without a leading `/` matches folders of that name at any depth: `_template/`, meant for the kit clone at the root, also hid `lessons/_template/`. Anchor root-only rules (`/_template/`) and check new folders with `git check-ignore -v <path>`.
- A test of how a lesson imports its own code must run pytest from **outside** the lesson folder (`python -m pytest lessons/NN-name`): run from inside, `python -m` already makes the current folder importable, so the test passes even without `pythonpath = .` in the lesson's `pytest.ini` and proves nothing (D-020).
- `--render` opens a window: without a display (SSH session), MuJoCo fails with "could not create window" (see `MUJOCO_LOG.TXT`).
- Running `train_biped.py` without an option while a policy exists does nothing.
- The end of an episode by time limit (800 steps) is treated as a fall in the GAE (no estimate of what comes next).
