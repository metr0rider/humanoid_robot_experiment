# Installation guide

This guide takes you from a freshly set up NVIDIA Jetson to a Python environment where JAX and MuJoCo run on the GPU. Follow it from top to bottom; each step says what you should see.

**Machines covered**: NVIDIA Jetson with **JetPack 7.x** (CUDA 13), tested on a Jetson AGX Thor with JetPack 7.2.2. Regular x86 PCs with an NVIDIA GPU (Linux or WSL2 on Windows) will be covered later.

You do not need to install anything to *read* the tutorial: every lesson shows its explanations and results. This guide is only for running the code yourself.

## 1. Before you start

You need:

- an NVIDIA Jetson already flashed with **JetPack 7.x** (CUDA 13). Flashing is not covered here: follow [NVIDIA's JetPack documentation](https://developer.nvidia.com/embedded/jetpack);
- internet access during the installation (the packages are downloaded; an offline install is not covered);
- about 5 GB of free disk space (JAX ships its own CUDA libraries);
- a terminal on the Jetson (directly or over SSH).

**JetPack 6 or older (CUDA 12)**: the commands below install packages built for CUDA 13 and will not work. Upgrade JetPack first.

## 2. Check the system

```bash
cat /etc/nv_tegra_release
nvidia-smi
python3 --version
```

What you should see (your numbers can be slightly different):

- `# R39 (release), REVISION: 2.2, …` : L4T release 39, which is JetPack 7.x. R36 or lower means JetPack 6 or older;
- in the header of `nvidia-smi`: `CUDA Version: 13.2` (13.x is what matters);
- `Python 3.12.3` (3.12 or newer).

## 3. Get the code and create a virtual environment

A **virtual environment** is a private folder of Python packages for one project. It keeps this tutorial's exact versions apart from the rest of your system, and you can delete it at any time without breaking anything.

```bash
git clone https://github.com/metr0rider/humanoid_robot_experiment.git
cd humanoid_robot_experiment

python3 -m venv ~/venvs/humanoid
source ~/venvs/humanoid/bin/activate
python -m pip install --upgrade pip
```

After `source …/activate`, your prompt starts with `(humanoid)`: from now on, `python` and `pip` are the ones of the environment. **Activate it again in every new terminal** before running the tutorial.

If `python3 -m venv` fails with `ensurepip is not available`, install the missing system package, then run the command again:

```bash
sudo apt install python3-venv
```

The environment can live anywhere; `~/venvs/humanoid` is only an example.

## 4. Install JAX with CUDA support

```bash
pip install "jax[cuda13]==0.12.0.1"
```

The `[cuda13]` part matters: it also installs the CUDA plugin of JAX and NVIDIA's CUDA libraries as Python packages. Without it, plain `jax` installs and works, but **only on the CPU**, without any warning. This is the most common mistake, and the check in step 6 catches it.

## 5. Install MuJoCo, MJX and the other packages

```bash
pip install mujoco==3.17.0 mujoco-mjx==3.17.0 numpy==2.5.4 pytest==9.2.0
```

- `mujoco`: the physics engine and its viewer;
- `mujoco-mjx`: the same physics written in JAX, which runs thousands of simulations in parallel on the GPU;
- `numpy`: arrays on the CPU, used to save trained policies;
- `pytest`: runs the automatic tests of the repository.

The versions are pinned (`==`): they are the ones this guide was tested with. Newer versions may work, but JAX and MuJoCo change fast, so results could differ.

**Packages of a lesson**: a lesson can need a few more packages (for example Pillow for GIFs and matplotlib for curves in lesson 00). Each lesson lists the exact versions it was run with in its `requirements-jetson.txt`. Before running a lesson, install them, for example:

```bash
pip install -r lessons/00-mujoco-warp-pytorch-basics/requirements-jetson.txt
```

**Alternative**: if you use [uv](https://docs.astral.sh/uv/), `uv venv` and `uv pip install …` with the same package names and versions do the same job, faster.

## 6. Check the setup

From the root of the repository, with the environment activated:

```bash
python check_setup.py
```

The first run takes a few seconds (JAX compiles for the GPU). It must end with:

```
OK: JAX and MJX run on the GPU (NVIDIA Thor) and MuJoCo renders offscreen. Your setup is ready.
```

The name in parentheses is your GPU.

Just before the MJX simulation, you may also see these two lines:

```
Failed to import warp: No module named 'warp'
Failed to import mujoco_warp: No module named 'warp'
```

They are harmless. MJX can optionally use another GPU backend, MuJoCo Warp, and only says that it is not installed. This tutorial does not use it. What counts is the last line, `OK` or `FAILED`.

Then run the tests:

```bash
python -m pytest
```

Expected: a last line such as `51 passed, 1 deselected in 19.73s`, with no `failed` and no `error`. The `deselected` tests are the heavy ones, skipped on purpose (they take minutes).

If the check prints a line starting with `FAILED`, see the next section.

## 7. Troubleshooting

`check_setup.py` always ends with one `FAILED: …` line that gives the cause. Find it below.

### `JAX is not installed`

Python cannot find JAX. Most often, the virtual environment is not activated: run `source ~/venvs/humanoid/bin/activate` (your prompt must start with `(humanoid)`), then try again. Otherwise, redo step 4.

### `MuJoCo or MJX is not installed`

Same cause as above if the environment is not activated. Otherwise, redo step 5.

### `MJX could not be imported`

MuJoCo works but its JAX version, MJX, fails to load. Most often `mujoco` and `mujoco-mjx` have different versions, or JAX is not the version of step 4. Check with `pip list | grep -E "mujoco|jax"`, then redo steps 4 and 5 with the exact versions of this guide.

### `JAX does not see any GPU`

JAX works, but only on the CPU. Either JAX was installed without CUDA support, or the environment variable `JAX_PLATFORMS` is set to `cpu`.

1. Check `echo $JAX_PLATFORMS`: if it prints `cpu`, run `unset JAX_PLATFORMS`.
2. Otherwise, reinstall with CUDA support: `pip install --force-reinstall "jax[cuda13]==0.12.0.1"`.

### `JAX could not start its GPU backend`

The CUDA plugin of JAX is installed but cannot start. Usual causes:

- the plugin was built for another CUDA version than the system: check that `pip list | grep jax` shows `jax-cuda13-plugin` with the same version as `jax`, and redo step 4;
- the GPU is hidden: check that `echo $CUDA_VISIBLE_DEVICES` is empty or `0`;
- the NVIDIA driver is not loaded: `nvidia-smi` must work (step 2); a reboot often helps after a JetPack update.

### `Wrong JAX result on the GPU` or `The JAX computation did not run on the GPU`

JAX started on the GPU but the computation failed or moved elsewhere. This points to a broken installation: delete the environment (`rm -rf ~/venvs/humanoid`) and follow steps 3 to 6 again.

### `The MJX simulation produced NaN or infinite values` or `The MJX simulation did not run on the GPU`

MJX installed but the simulation failed on the GPU. Check that `mujoco` and `mujoco-mjx` have the same version (`pip list | grep mujoco`), then redo step 5. If it persists, recreate the environment as above.

### `Offscreen rendering failed`

MuJoCo could not draw an image without a window. The lessons need this to make their images and GIFs. The check uses **EGL**, which draws on the GPU with no display, so it also works over SSH. The message shows which backend was tried (`MUJOCO_GL=…`).

1. If it is not `MUJOCO_GL=egl`, you have set `MUJOCO_GL` yourself: run `unset MUJOCO_GL` and try again.
2. With `egl`, the EGL library of the NVIDIA driver is missing or not usable. On a Jetson it comes with JetPack: check that `ldconfig -p | grep libEGL_nvidia` prints a line. If it prints nothing, the JetPack installation is incomplete; reinstall JetPack.

### `Offscreen rendering gave an image of the wrong size` or `Offscreen rendering gave an empty image`

Rendering started but did not draw the model. This points to a broken OpenGL driver: check that `nvidia-smi` works (step 2), reboot, and try again. If it persists, open an issue with the complete output of `python check_setup.py`.

### `unexpected error`

Something the check did not foresee. The full Python error is printed just above the `FAILED` line: read its last lines, and recreate the environment as above. If it persists, open an issue on the repository with the complete output of `python check_setup.py`.

## 8. Other machines

- **x86 PC with an NVIDIA GPU (Linux)**: not covered yet. The steps will be very close (`jax[cuda13]` or `jax[cuda12]` depending on the driver), and `check_setup.py` already works there to tell you whether the setup is right.
- **Windows**: JAX with CUDA does not run on native Windows; use WSL2. Not covered yet.
- **macOS, or no NVIDIA GPU**: the lessons cannot run on the GPU; you can still read them.
