# Development environment

## Requirements

- Linux with an NVIDIA GPU and CUDA (developed on an NVIDIA Jetson, aarch64).
- A Python virtual environment with JAX installed for CUDA (the JAX CUDA plugin must match the CUDA version of the machine).
- `mujoco` and `mujoco-mjx`. Configuration noted by hand (JetPack, L4T, CUDA, driver) and by `check_setup.py` (Python, packages, GPU) on 2026-12-13: Jetson AGX Thor, JetPack 7.2.2 (L4T R39.2.2), CUDA 13.2, driver 595.113, Python 3.12.3, JAX/jaxlib 0.12.0.1 with `jax-cuda13-plugin`, MuJoCo and MJX 3.17.0, NumPy 2.5.4. Each lesson lists its own exact versions in its `requirements-jetson.txt`.
- A graphical display for `--render` (local desktop, X11 forwarding or remote desktop).

## Environment variables

None.

## Common commands

All commands are run **from the root of the repository**, with the Python of the JAX virtual environment (written `python`).

```bash
# Install: follow INSTALL.md (virtual environment, JAX CUDA, MuJoCo, MJX, pinned versions)

# Check the setup (JAX sees the GPU, MJX simulates on the GPU); ends with OK or FAILED
python check_setup.py

# Enable the project git hook (once per clone)
git config core.hooksPath .githooks

# Lesson 00 (pendulum): seven scripts, run in order, from any folder
python lessons/00-mujoco-warp-pytorch-basics/01_model.py   # ... to 07_render_gif.py

# Train the biped (overwrites scripts/biped_policy.npz)
python scripts/train_biped.py --train --steps 20000000

# Watch the trained policy
python scripts/train_biped.py --render
```

Training options: `--num-envs` (1024), `--rollout` (64), `--minibatch` (8192), `--epochs` (5), `--learning-rate` (3e-4), `--gamma` (0.99), `--gae-lambda` (0.95), `--log-interval` (5), `--seed` (1).

## Claude Code plugin "kit"

Optional, for the `/kit:…` commands of `CLAUDE.md` (once per machine):

```bash
git clone https://github.com/Moise-ALI/kit-projet <folder>
claude plugin marketplace add <folder>
claude plugin install kit@kit-projet --scope user
```

## Checks

Declared in `documentation/capteurs.json`:

```bash
# Syntax of a changed Python file
python3 -m py_compile scripts/train_biped.py
```

## Tests

```bash
# From the root, with the Python of the venv that contains JAX (pytest must be installed there)
python -m pytest              # root tests, then each lesson's quick tests in its own process (D-020)
python -m pytest -m heavy     # heavy tests (MJX compilation, short training), end of milestone
```

`tests/test_check_setup.py` checks that `check_setup.py` fails cleanly without a GPU or when the GPU backend cannot start; the tests are skipped if JAX is missing. Each test is explained in `tests/README.md`. `tests/test_lessons_structure.py` checks the lesson rules (RM-01 sections, `NN-name` folders) and the glossary format; `tests/test_pytest_config.py` checks the pytest settings (root and lesson template); `tests/test_lessons_run.py` runs each lesson's tests. Lesson tests go in `lessons/NN-name/tests/` (see `lessons/README.md`). The rest is checked by running the scripts and reading their output (mean reward, episode length). Adding `ruff` is in the backlog.
