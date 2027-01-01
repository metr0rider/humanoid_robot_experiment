# Installation guide

This guide takes you from a freshly set up NVIDIA Jetson to a Python environment where PyTorch, Warp and MuJoCo Warp run on the GPU. Follow it from top to bottom; each step says what you should see.

**Machines covered**: NVIDIA Jetson with **JetPack 7.x** (CUDA 13), tested on a Jetson AGX Thor with JetPack 7.2.2. Regular x86 PCs with an NVIDIA GPU (Linux or WSL2 on Windows) will be covered later; native Windows is not covered (section 8).

You do not need to install anything to *read* the tutorial: every lesson shows its explanations and results. This guide is only for running the code yourself.

## 1. Before you start

You need:

- an NVIDIA Jetson already flashed with **JetPack 7.x** (CUDA 13). Flashing is not covered here: follow [NVIDIA's JetPack documentation](https://developer.nvidia.com/embedded/jetpack);
- internet access during the installation (the packages are downloaded; an offline install is not covered);
- about 12 GB of free disk space, to be safe: PyTorch ships its own CUDA libraries, the environment takes about 6 GB, and `pip` also keeps a copy of what it downloads (`pip cache purge` deletes it afterwards);
- a terminal on the Jetson (directly or over SSH).

**JetPack 6 or older (CUDA 12)**: the commands below install packages built for CUDA 13 and will not work. Upgrade JetPack first.

## 2. Check the system

```bash
cat /etc/nv_tegra_release
nvidia-smi
python3 --version
```

What you should see (your numbers can be slightly different):

- `# R39 (release), REVISION: 2.2, …` : L4T release 39. R38 and R39 are JetPack 7.x (this guide was only tested on R39). R36 or lower means JetPack 6 or older;
- in the header of `nvidia-smi`: `CUDA Version: 13.2` (13.x is what matters);
- `Python 3.12.3` (3.12 or newer).

## 3. Get the code and create a virtual environment

A **virtual environment** is a private folder of Python packages for one project. It keeps this tutorial's exact versions apart from the rest of your system, and you can delete it at any time without breaking anything.

```bash
git clone --branch v1.0 https://github.com/metr0rider/humanoid_robot_experiment.git
cd humanoid_robot_experiment

python3 -m venv ~/venvs/humanoid
source ~/venvs/humanoid/bin/activate
python -m pip install --upgrade pip
```

`--branch v1.0` takes the latest published version, the one this guide was written for; without it, you would get the work in progress. Git then prints a long note about a "detached HEAD": this is expected, you are looking at a fixed version.

After `source …/activate`, your prompt starts with `(humanoid)`: from now on, `python` and `pip` are the ones of the environment. **Activate it again in every new terminal** before running the tutorial.

If `python3 -m venv` fails with `ensurepip is not available`, install the missing system package, then run the command again:

```bash
sudo apt install python3-venv
```

The environment can live anywhere; `~/venvs/humanoid` is only an example.

## 4. Install PyTorch with CUDA support

```bash
pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
```

PyTorch publishes its builds for each CUDA version on **its own package index**, `download.pytorch.org`; the torch of PyPI, the usual index of `pip`, can be built for another CUDA version. `--index-url` tells `pip` to take torch and the packages it needs (NVIDIA's CUDA libraries, among others) from that index only, for this command. The download is large (a few GB).

Check that the CUDA build was installed:

```bash
pip list | grep torch
```

Expected: `torch 2.15.0+cu132`. The `+cu132` part means "built for CUDA 13.2". Without it, you have a build of PyTorch that may not use the GPU at all, and the check of step 6 will say so.

Why not one single command for everything? Mixing PyTorch's index and PyPI in one command (`--extra-index-url`) lets a package of the same name come from either index, which is a known way to slip in a fake package. Two commands keep each package's origin clear.

## 5. Install MuJoCo, MuJoCo Warp and the other packages

```bash
pip install mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.18.0 numpy==2.5.4 pyopengl==3.1.10 pytest==9.2.0 setuptools==84.2.1
```

- `mujoco`: the physics engine, on the CPU, and its viewer;
- `mujoco-warp`: the same physics rewritten for NVIDIA GPUs, which simulates thousands of robots at once;
- `warp-lang`: NVIDIA Warp, the GPU library MuJoCo Warp is written with;
- `numpy`: arrays on the CPU;
- `pyopengl`: draws images; pinned because offscreen rendering was checked with this version;
- `pytest`: runs the automatic tests of the repository;
- `setuptools`: a packaging tool that torch needs. The version from PyTorch's index (78.1.0) has known vulnerabilities, so a fixed version from PyPI replaces it.

These packages come from PyPI. Check that torch was kept as it was:

```bash
pip list | grep torch
```

Expected: still `torch 2.15.0+cu132`.

The versions are pinned (`==`): they are the ones this guide was tested with. Newer versions may work, but MuJoCo Warp, Warp and PyTorch change fast, so results could differ.

**Packages of a lesson**: a lesson can need a few more packages (for example Pillow for GIFs and matplotlib for curves in lesson 00). Each lesson lists the exact versions it was run with in its `requirements-jetson.txt`. Before running a lesson, install them, for example:

```bash
pip install -r lessons/00-mujoco-warp-pytorch-basics/requirements-jetson.txt
```

Its `torch==2.15.0` line is already satisfied by the build of step 4 and changes nothing.

**A known vulnerability, checked**: the lessons pin Pillow 13.0.0, which has a known vulnerability with no fixed version yet on 2027-01-01 (`CVE-2026-137940`: Pillow's `ImageMath` can crash on a crafted 32-bit TIFF image). The tutorial is not affected: it never uses `ImageMath` and never opens an image from elsewhere, it only writes the GIFs and PNGs of its own robots. A vulnerability scanner (`pip-audit`, Dependabot) will still report it; the lessons will move to a fixed version once there is one.

**Alternative**: if you use [uv](https://docs.astral.sh/uv/), `uv venv` and `uv pip install …` with the same options, package names and versions do the same job, faster.

## 6. Check the setup

From the root of the repository, with the environment activated:

```bash
python check_setup.py
```

**Why this check.** A PyTorch installed from the wrong place may be built for another CUDA version, or for the CPU only, and the GPU parts of the lessons then fail with obscure errors. The check finds the problem in a few seconds, before you start a lesson, and names it. It runs five checks, in order:

1. it prints your platform and the versions of the key packages (PyTorch, Warp, MuJoCo, MuJoCo Warp, NumPy, PyOpenGL), useful when you ask for help or compare results;
2. it checks that PyTorch sees a CUDA GPU, prints the CUDA version PyTorch was built for, and computes a small batch on the GPU;
3. it checks that Warp, the NVIDIA library MuJoCo Warp is written with, sees the same GPU;
4. it simulates 64 pendulums in parallel with MuJoCo Warp for 100 steps, and checks the two links the lessons rely on: PyTorch reads the state of the simulation **without copying it**, and a physics step is **recorded once as a CUDA graph**, then replayed (both explained in lesson 00); the final angles must match native MuJoCo on the CPU, which proves that the replays really ran;
5. it draws a pendulum into a small image **without opening any window** (offscreen rendering with EGL, which also works over SSH), and checks that something was drawn. The lessons use this to make their images and GIFs.

It ends with a single line: `OK: …` (exit code 0), or `FAILED: …` with the cause and a hint (exit code 1).

The very first run takes about 30 seconds: Warp compiles the GPU code of MuJoCo Warp and keeps it in a cache, so the next runs take a few seconds. On the Jetson AGX Thor, a successful run looks like this:

```
PyTorch
  built for CUDA: 13.2
  GPU: NVIDIA Thor
  ok, batch computed on cuda:0
Warp
  ok, cuda:0: NVIDIA Thor
MuJoCo Warp (64 worlds x 100 steps; the very first run compiles the GPU code, about 30 s on a Jetson AGX Thor) ...
  ok, final angle of world 0: 0.050 rad, of world 63: 0.565 rad (read by PyTorch without copy, CUDA graph replayed, same as native MuJoCo)
Offscreen rendering (MUJOCO_GL=egl) ...
  ok, 160x120 image drawn by NVIDIA Thor/PCIe
OK: PyTorch, Warp and MuJoCo Warp run on the GPU (NVIDIA Thor) and MuJoCo renders offscreen. Your setup is ready.
```

The name in parentheses on the last line is your GPU. Above these lines, the check prints the versions of the packages; they must be those of steps 4 and 5.

Then run the tests:

```bash
python -m pytest
```

Expected: a last line such as `80 passed, 1 deselected in 15.17s`, with no `failed` and no `error`. The `deselected` test is the heavy one, skipped on purpose; run it with `python -m pytest -m heavy`: it runs the heavy tests of every lesson on the GPU.

If the check prints a line starting with `FAILED`, see the next section.

## 7. Troubleshooting

`check_setup.py` always ends with one `FAILED: …` line that gives the cause. Find it below.

### `PyTorch is not installed`, `Warp is not installed`, `MuJoCo is not installed` or `MuJoCo Warp is not installed`

Python cannot find the package. Most often, the virtual environment is not activated: run `source ~/venvs/humanoid/bin/activate` (your prompt must start with `(humanoid)`), then try again. Otherwise, redo step 4 for PyTorch, step 5 for the others.

### `PyTorch does not see any GPU`

PyTorch works, but cannot use the GPU. The message says which CUDA version PyTorch was built for.

1. If it says `CPU-only build`, or a version other than 13.2, torch did not come from PyTorch's index. Reinstall it as in step 4, replacing the installed one: `pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0` (a large download). Then run the command of section 5 again: `--force-reinstall` also reinstalls torch's dependencies from PyTorch's index, among them the old `setuptools` that section 5 replaces.
2. If it says `13.2`, the GPU is hidden or not ready: check that `echo $CUDA_VISIBLE_DEVICES` prints nothing or `0`, and that `nvidia-smi` works (step 2). A reboot often helps after a JetPack update.

### `Wrong PyTorch result on the GPU`

PyTorch runs on the GPU but computed a wrong result. This points to a broken installation: delete the environment (`rm -rf ~/venvs/humanoid`) and follow steps 3 to 6 again.

### `Warp does not see any GPU`

PyTorch sees the GPU, but Warp does not. Warp prints its own error just above the check's output (a line starting with `Warp`). Check the version with `pip list | grep warp`: `warp-lang` must be 1.18.0. Redo step 5; if it persists, recreate the environment as above.

### `MuJoCo could not be imported`

MuJoCo is installed but fails to load, for a reason other than drawing (the message would then name OpenGL or EGL). This points to a broken or incomplete installation: check `pip list | grep mujoco` (3.17.0), then reinstall it with the command of section 5. If it persists, delete the environment (`rm -rf ~/venvs/humanoid`) and follow steps 3 to 6 again.

### `MuJoCo Warp could not be imported`

MuJoCo works but MuJoCo Warp fails to load. Most often `mujoco` and `mujoco-warp` have different versions, or `warp-lang` is not the one of step 5. Check with `pip list | grep -E "mujoco|warp"`, then redo step 5 with the exact versions of this guide.

### `PyTorch does not share MuJoCo Warp's memory`, `Recording a CUDA graph of MuJoCo Warp failed`

These are the two links between MuJoCo Warp and PyTorch that the lessons rely on: PyTorch reads the simulation's memory without copying it, and a physics step is recorded once as a CUDA graph, then replayed. They depend on the exact versions of `torch` and `warp-lang`. Check them with `pip list | grep -E "torch|warp"`, then redo steps 4 and 5 with the versions of this guide.

### `The MuJoCo Warp simulation produced NaN or infinite values` or `The MuJoCo Warp simulation differs from native MuJoCo`

MuJoCo Warp ran on the GPU but its result is wrong: the check compares it with native MuJoCo on the CPU, which must give the same angles (to 0.00001 rad), and the message shows both. A CUDA graph that did not replay gives this error too. Check that `mujoco` and `mujoco-warp` have the same version (`pip list | grep mujoco`), then redo step 5. If it persists, recreate the environment as above.

### `Offscreen rendering failed`

MuJoCo could not draw an image without a window. The lessons need this to make their images and GIFs. The check uses **EGL**, which draws on the GPU with no display, so it also works over SSH. The message shows which backend was tried (`MUJOCO_GL=…`).

1. If it is not `MUJOCO_GL=egl`, you have set `MUJOCO_GL` yourself: run `unset MUJOCO_GL` and try again.
2. With `egl`, the EGL library of the NVIDIA driver is missing or not usable. On a Jetson it comes with JetPack: check that `ldconfig -p | grep libEGL_nvidia` prints a line. If it prints nothing, the JetPack installation is incomplete; reinstall JetPack.

### `Offscreen rendering gave an image of the wrong size` or `Offscreen rendering gave an empty image`

Rendering started but did not draw the model. This points to a broken OpenGL driver: check that `nvidia-smi` works (step 2), reboot, and try again. If it persists, open an issue with the complete output of `python check_setup.py`.

### `unexpected error`

Something the check did not foresee. The full Python error is printed just above the `FAILED` line: read its last lines, and recreate the environment as above. If it persists, open an issue on the repository with the complete output of `python check_setup.py`.

## 8. Other machines

- **x86 PC with an NVIDIA GPU, Linux or WSL2 on Windows**: not covered yet. The steps will be close (the PyTorch command depends on the CUDA version of the driver), and `check_setup.py` already tells you whether the setup is right.
- **Native Windows**: not covered, by choice, even though PyTorch and Warp run there: one guide is easier to write and to test. Use WSL2.
- **macOS, or no NVIDIA GPU**: MuJoCo Warp needs an NVIDIA GPU, so the lessons cannot run; you can still read them.
- **JAX**: the tutorial used JAX and MJX until 2026-12-16. That code is kept as unmaintained examples in [`jax-examples/`](jax-examples/README.md), with their own installation.
