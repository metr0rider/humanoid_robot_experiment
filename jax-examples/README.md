# JAX examples

Until 2026-12-16 the tutorial used **JAX** and **MJX**, MuJoCo rewritten in JAX. It then moved to **MuJoCo Warp and PyTorch** (decision D-021 in [`documentation/architecture.md`](../documentation/architecture.md)). Lesson 00 explains why, in its section "Why the rest of the tutorial uses MuJoCo Warp and PyTorch": [`lessons/00-mujoco-warp-pytorch-basics/README.md`](../lessons/00-mujoco-warp-pytorch-basics/README.md).

The JAX code is not thrown away: it is kept in this folder as **examples of JAX code**, for readers who want to compare or who work with JAX.

- **Not maintained.** These files ran with the versions of [`requirements-jetson.txt`](requirements-jetson.txt). They are not updated when JAX or MuJoCo change, the tests of the repository do not run them, and their versions are **not checked for known vulnerabilities** (the tutorial's own packages are, with `pip-audit`). Install them at your own risk.
- **A separate environment.** Install them in their own virtual environment, apart from the tutorial's one.

## What is here

| File | What it shows |
|---|---|
| [`check_setup.py`](check_setup.py) | The tutorial's setup check from the JAX period. It finds the GPU with JAX, compiles a batched computation (`jit` + `vmap`), simulates 64 pendulums with MJX in a single compiled loop (`fori_loop`), and draws an image without a window (EGL). |
| [`biped/train_biped.py`](biped/train_biped.py) | The first training of the biped, from before the tutorial: PPO written by hand in JAX, thousands of bipeds simulated with MJX on the GPU, everything compiled (`jit`, `vmap`, `lax.scan`); `--render` replays the policy in native MuJoCo. Its comments and messages are in French. It reads the model `models/bipede.xml`. Its port to MuJoCo Warp and PyTorch is lesson 02. |
| [`biped/biped_policy.npz`](biped/biped_policy.npz) | Its trained policy: over 10 trials of 16 s, 0.63 m/s on average, one fall; its legs move together, they never cross (measured on 2026-12-18). A new training overwrites it. |

Older JAX code also stays in the git history:
- the JAX version of lesson 00 is in commit `ff9172b`, folder `lessons/00-mujoco-jax-basics/`;
- the PPO written by hand in JAX, used to choose the stack, is in [`documentation/features/choix-pile/`](../documentation/features/choix-pile/).

## Install and run

On an NVIDIA Jetson with JetPack 7.x (CUDA 13), from the root of the repository:

```bash
python3 -m venv ~/venvs/jax-examples
source ~/venvs/jax-examples/bin/activate
pip install -r jax-examples/requirements-jetson.txt
python jax-examples/check_setup.py
python jax-examples/biped/train_biped.py --render                     # needs a screen
python jax-examples/biped/train_biped.py --train --steps 20000000     # overwrites biped_policy.npz
```

The check ends with a line starting with `OK`, or with `FAILED` and the cause. The installation guide of the JAX period, with one troubleshooting entry for each `FAILED` cause, is kept in the git history. To read it:

```bash
git show 5249554:INSTALL.md
```
