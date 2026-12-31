# Development environment

## Requirements

- Linux with an NVIDIA GPU and CUDA (developed on an NVIDIA Jetson, aarch64).
- A Python virtual environment with PyTorch built for CUDA, from PyTorch's own index (the build must match the CUDA version of the machine): see `INSTALL.md`.
- `mujoco`, `mujoco-warp`, `warp-lang`. Configuration on 2026-12-16 (by hand for JetPack, L4T, CUDA, driver; by `check_setup.py` for Python and packages): Jetson AGX Thor, JetPack 7.2.2 (L4T R39.2.2), CUDA 13.2, driver 595.113, Python 3.12.3, torch 2.15.0+cu132, warp-lang 1.18.0, MuJoCo and MuJoCo Warp 3.17.0, NumPy 2.5.4, PyOpenGL 3.1.10. Each lesson lists its own exact versions in its `requirements-jetson.txt`.
- `jax-examples/biped/train_biped.py`, the first training of the biped, is in JAX + MJX (its port is lesson 02; not maintained, D-047): it runs in a separate JAX environment (`jax-examples/requirements-jetson.txt`, D-026).
- To commit: `ruff`, from pip or uv (section "Checks").
- A graphical display for `--render` (local desktop, X11 forwarding or remote desktop).

## Environment variables

None.

## Common commands

All commands are run **from the root of the repository**, with the Python of the tutorial's virtual environment (written `python`); `jax-examples/biped/train_biped.py`, with the Python of a JAX environment.

```bash
# Install: follow INSTALL.md (virtual environment, PyTorch from its CUDA index, MuJoCo, MuJoCo Warp, Warp, pinned versions)

# Check the setup (PyTorch and Warp see the GPU, MuJoCo Warp simulates on it, zero copy, CUDA graph, offscreen rendering); ends with OK or FAILED
python check_setup.py

# Enable the project git hooks (once per clone; see "Checks")
git config core.hooksPath .githooks

# Lesson 00 (pendulum): seven scripts, run in order, from any folder
python lessons/00-mujoco-warp-pytorch-basics/01_model.py   # ... to 07_render_gif.py

# Lesson 01 (motorized pendulum, PPO by hand): train, watch, measure; all the options with -h
python lessons/01-reinforcement-learning-pendulum/pendulum.py train     # 101 s on the Jetson
python lessons/01-reinforcement-learning-pendulum/pendulum.py render    # needs a screen; otherwise make_gif.py
python lessons/01-reinforcement-learning-pendulum/evaluate.py           # --native: without GPU
python lessons/01-reinforcement-learning-pendulum/plot.py               # learning curve of your training, next to its log; --log lessons/01-reinforcement-learning-pendulum/results/training.csv: the lesson's
python lessons/01-reinforcement-learning-pendulum/draw_angles.py        # picture of the observed angles, checkpoints/angles.png; no screen needed

# Lesson 02 (biped, PPO by hand): train, watch, measure; all the options with -h
python lessons/02-biped-walking/biped.py train      # about 5.5 min on the Jetson; the default reward: one leg
python lessons/02-biped-walking/biped.py render     # needs a screen; your checkpoints/policy.npz, or else the walk
                                                    # of the lesson, policies/walk.npz (also stand, limp, run, fall)
python lessons/02-biped-walking/biped.py train --step-points 0.5 --symmetry-cost 0.2   # a reward setting changed;
                                                    # all the settings are kept in checkpoints/policy.json (D-042)
python lessons/02-biped-walking/biped.py train --preset walk    # the gallery: fall (stage at 2 % of walk), stand,
                                                    # limp, walk, run; presets/*.json, options still win (D-046);
                                                    # about 7.5 min; writes checkpoints/walk.npz: give it with --weights
python lessons/02-biped-walking/biped.py train --preset walk --save-at 2,10   # weights kept at 2 % and 10 % too
python lessons/02-biped-walking/evaluate.py         # protocol RM-03 in MuJoCo Warp, about 10 s (D-043); the same weights as render
python lessons/02-biped-walking/evaluate.py --weights lessons/02-biped-walking/policies/run.npz --behaviour run  # as fall, stand, limp, walk or run
python lessons/02-biped-walking/evaluate.py --native    # the same without GPU, about 2 min; --compare: both engines
python lessons/02-biped-walking/plot.py             # curves of your training; --log lessons/02-biped-walking/results/walk.csv: the lesson's; --episode 0: one episode
python lessons/02-biped-walking/make_gif.py         # no screen needed: a GIF in checkpoints/ (named as the weights), 8 s, under 2 MB

# The first biped, in a JAX environment, not maintained (overwrites jax-examples/biped/biped_policy.npz)
python jax-examples/biped/train_biped.py --train --steps 20000000

# Watch the trained policy
python jax-examples/biped/train_biped.py --render
```

Options of the JAX training (`jax-examples/biped/train_biped.py`, not maintained): `--num-envs` (1024), `--rollout` (64), `--minibatch` (8192), `--epochs` (5), `--learning-rate` (3e-4), `--gamma` (0.99), `--gae-lambda` (0.95), `--log-interval` (5), `--seed` (1).

## Claude Code plugin "kit"

Optional, for the `/kit:…` commands of `CLAUDE.md` (once per machine):

```bash
git clone https://github.com/Moise-ALI/kit-projet <folder>
claude plugin marketplace add <folder>
claude plugin install kit@kit-projet --scope user
```

## Checks

Two checks must pass before every commit, from the root of the repository, with the environment of the tutorial active:

```bash
ruff check                # common mistakes in the Python code (settings: ruff.toml)
python -m pytest -q       # quick tests, about 90 s (lesson 02: about 45 s of it)
```

**Getting ruff**, in the version written in `ruff.toml` (it refuses to check with another one). Choose one:

- with pip, in the environment of the tutorial: `python -m pip install ruff==0.17.7`. It is a tool of the project, not a package of the lessons: leave it out of the `requirements-*.txt` files;
- with [uv](https://docs.astral.sh/uv/), nothing to install: write `uvx ruff@0.17.7 check` instead of `ruff check`. The first run downloads ruff.

The two checks run by themselves in two places:

- **At every commit, for everyone**: the git hook `.githooks/pre-commit` runs them and refuses the commit if one fails; `.githooks/commit-msg` checks the message. Both are enabled once per clone, with the command of "Common commands" above. To run the checks without a commit: `git hook run pre-commit`.
- **With Claude Code**: `documentation/capteurs.json` runs `py_compile` and ruff on each Python file the assistant edits, and the two checks before a commit made by the assistant. It needs uv.

**If a commit is refused**

- *ruff found the mistakes listed above*: fix the line it names. For a false alarm, add `# noqa: <code>` at the end of the line, with the reason in a comment.
- *ruff was not found*: install it, see "Getting ruff" above.
- *ruff could not start*: usually no network on the first run with uv. Connect, then commit again.
- *ruff stopped on an error*: the code is not the cause. Either ruff has another version than the one of `ruff.toml`, or `ruff.toml` has a mistake; the lines above say which.
- *the environment of the tutorial is not active, or a package is missing*: `source <environment>/bin/activate`, then commit again. If it is already active, `python check_setup.py` says what is wrong.
- *the quick tests failed*: run `python -m pytest` and read the first failure.

**Good to know**

- **The quick tests do not check MuJoCo Warp on the GPU.** Only the heavy tests do (`python -m pytest -m heavy`, end of milestone): run them by hand after changing GPU code.
- The checks read the files of the folder, not only those added with `git add`. A new file that was not added goes unnoticed here and is missing for everyone else: look at `git status` before committing.
- Git does not run `pre-commit` when it creates a merge commit by itself, for example during a `git pull`: run `git hook run pre-commit` afterwards.
- To change the version of ruff, change it in `ruff.toml`, in `capteurs.json` (by hand) and in "Getting ruff" above, then check that nothing new is reported.
- `jax-examples/` and `documentation/` are not checked by ruff (reasons in `ruff.toml`).
- Start Claude Code from a terminal where the environment is active. Otherwise its `python` is the one of the system, without PyTorch, and the quick tests of `capteurs.json` fail whatever the code is worth.

## Security audit (before each version)

Goal: no package of a lesson has a known vulnerability when a version of the tutorial is published (EQ-03). Run it before every tagged version (`v0.1`, `v1.0`…), and again just before the repository becomes public (D-032). It needs the network and [uv](https://docs.astral.sh/uv/), whose `uvx` command runs `pip-audit` without installing it in the environment of the tutorial.

**1. Audit the lock file of each lesson**, from the root of the repository:

```bash
for lock in lessons/*/requirements-jetson-lock.txt; do
  echo "== $lock"
  list=$(mktemp)
  sed 's/+cu[0-9]*$//' "$lock" > "$list"
  uvx pip-audit --strict --disable-pip --no-deps -r "$list"
done
```

- `sed` removes the `+cu132` ending of torch: PyPI knows `2.15.0`, not `2.15.0+cu132`.
- `--disable-pip --no-deps` checks the list as it is written: nothing is installed or resolved. The warning about hashes is expected.
- `--strict` stops the audit of a lesson, with an error naming the package, when PyPI does not know one of the packages. Without it, that package would be skipped.

**2. Read the result.** Expected under the name of each lesson: `No known vulnerabilities found`. If the audit stopped on a package that PyPI does not know, this package was **not** checked: read the security advisories of its publisher (for example NVIDIA), and Antoine decides. Do not rely on `pip-audit -s osv` for it: that database answers "no known vulnerabilities" for a package it does not know. Remove the package from a copy of the list to audit the others.

**3. If a vulnerability is found**

- **A fixed version exists**: change the version in `requirements-jetson.txt` (add the package if it is an indirect one) and in `INSTALL.md` if it is there. Install in a new virtual environment, run `check_setup.py`, the quick tests and the heavy tests. Make the lock file again in that environment with `pip list --format=freeze`, keep its header but update its date, and audit again. Report the change in the lesson, under "Changes since the first version" (RM-02).
- **No fixed version, or the fix breaks the lesson**: Antoine decides (wait, replace the package, or accept the risk). The decision is written down with the identifier of the vulnerability, the reason and the date.

**4. Write down the result** in the sheet of the version being prepared: date, version of `pip-audit` (`uvx pip-audit --version`), number of packages, output, decisions.

`jax-examples/` is not audited (D-026).

## Publishing a version

The version number is written in three places, changed together in the last commit before the tag: `CHANGELOG.md` (new entry at the top), `README.md` (link to the release) and `INSTALL.md` (`git clone --branch …`, D-030). Between that commit and the tag, the clone command of the guide does not work yet: create the tag right after. Then follow the guide's clone command once, to check it.

## Tests

```bash
# From the root, with the Python of the tutorial's venv (pytest must be installed there)
python -m pytest              # root tests, then each lesson's quick tests in its own process (D-020)
python -m pytest -m heavy     # heavy tests (MuJoCo Warp on the GPU, short training), end of milestone
```

`tests/test_check_setup.py` checks that `check_setup.py` fails cleanly without a GPU, without its packages and when offscreen rendering cannot load or draw; the tests are skipped if PyTorch is missing. `tests/test_install_guide.py` reads every failure cause from the code of `check_setup.py` and checks its troubleshooting entry in `INSTALL.md`, and that torch comes from PyTorch's index only. Each test is explained in `tests/README.md`. `tests/test_lessons_structure.py` checks the lesson rules (RM-01 sections, `NN-name` folders, dependency files with exact versions) and the glossary format; `tests/test_readme.py` checks the README (lessons table, local links, alt texts); `tests/test_pytest_config.py` checks the pytest settings (root and lesson template); `tests/test_lesson_models.py` compares the copies of the pendulum (lesson 01) and of the biped (lesson 02) with the models of `models/`; `tests/test_lesson_ppo.py` checks that lessons 01 and 02 share the same `ppo.py`; `tests/test_lesson_results.py` reads the settings of the gallery kept in `documentation/` with the code of lesson 02; `tests/test_lesson_setup.py` checks the sentence of the section *Setup* of each lesson against the requirements files of the lessons, and that it installs its own (its other commands are checked by hand against `INSTALL.md`); `tests/test_lessons_run.py` runs each lesson's tests. Lesson tests go in `lessons/NN-name/tests/` (see `lessons/README.md`). The rest is checked by running the scripts and reading their output (mean reward, episode length). `ruff` checks the code itself (section "Checks").
