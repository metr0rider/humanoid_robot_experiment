# humanoid_robot_experiment

An experimental repository where I explore the capabilities of humanoid robots using reinforcement learning. This project is built with JAX and MuJoCo. Each experiment documents its objectives, methodology, implementation, and results, explaining what I wanted to achieve and how I approached it.

The repository is also meant to become a step-by-step tutorial for complete beginners: no prior knowledge of reinforcement learning, MuJoCo or JAX is expected. Each step below explains what was done, why, and where to look in the repository.

> **Status**: work in progress. The first lessons are being written; the steps below are the ones already available.

## Requirements

- Linux (or WSL2 on Windows) with an **NVIDIA GPU** and CUDA. The project is developed on an NVIDIA Jetson AGX Thor.
- Python 3 with JAX built for CUDA, MuJoCo and MJX: see [`INSTALL.md`](INSTALL.md).

Without an NVIDIA GPU you can still read every step: explanations and results are written down, nothing has to be run to understand them.

## Steps

### Step 1 — Install the environment

**What it is.** A step-by-step guide, [`INSTALL.md`](INSTALL.md), that takes you from a freshly set up NVIDIA Jetson (JetPack 7.x) to a Python environment where JAX and MuJoCo run on the GPU. It covers:

1. checking your system (JetPack, CUDA and Python versions);
2. creating a **virtual environment**, a private folder of Python packages for this project only;
3. installing JAX with CUDA support, then MuJoCo, MJX, NumPy and pytest, with the exact versions the tutorial was tested with;
4. checking the result (step 2 below), and a troubleshooting section with one entry for each error the check can report.

**Why it is needed.** JAX and MuJoCo change fast, and the GPU version of JAX must match the CUDA version of your machine. Installing "the latest version" of everything can give a setup that silently runs on the CPU, or results that differ from the lessons. The guide pins the versions that are known to work together, and tells you how to fix each failure instead of leaving you with a Python error.

**What a successful install looks like.** The guide was followed word for word in a new, empty environment on the Jetson AGX Thor (2026-12-14, before the rendering check of step 2 was added); it ended with:

```
OK: JAX and MJX run on the GPU (NVIDIA Thor). Your setup is ready.
...
21 passed
```

**How we know the guide stays right.** An automatic test, [`tests/test_install_guide.py`](tests/test_install_guide.py), checks that every error message of the setup check has its explanation in the guide's troubleshooting section, so the two never drift apart (explained in [`tests/README.md`](tests/README.md)).

**Where to look**

| What | Where |
|---|---|
| The installation guide | [`INSTALL.md`](INSTALL.md) |
| The test that keeps it in step with the check | [`tests/test_install_guide.py`](tests/test_install_guide.py) |
| How the guide was designed and proven | [`documentation/features/install-guide.md`](documentation/features/install-guide.md) |

Other machines: x86 PCs (Linux or WSL2) will be covered later.

### Step 2 — Check that your setup really uses the GPU

**What it is.** A small script, [`check_setup.py`](check_setup.py), that you run once after installing the project (it is the last step of the installation guide):

```bash
python check_setup.py
```

It answers one question: *will the lessons actually run on your GPU?* It does so in five checks:

1. it prints your platform and the versions of the key packages (JAX, its CUDA plugin, MuJoCo, MJX, NumPy), useful when you ask for help or compare results;
2. it lists the devices JAX can see and checks that at least one is a GPU;
3. it compiles a tiny computation with `jit` and `vmap` (two core JAX tools explained in the lessons) and checks that it runs on the GPU and gives the right result;
4. it simulates 64 pendulums in parallel with MJX (MuJoCo running on the GPU) for 100 steps, and checks that nothing exploded into `nan`;
5. it draws the pendulum into a small image **without opening any window** (offscreen rendering with EGL, which also works over SSH), and checks that something was drawn. The lessons use this to make their images and GIFs.

It ends with a single clear line: `OK: …` (exit code 0), or `FAILED: …` with the cause and a hint (non-zero exit code).

**Why it is needed.** JAX has a trap for beginners: if its CUDA support is missing or broken, it **silently falls back to the CPU**. Nothing crashes, but training a robot, which takes minutes on a GPU, would take hours, and you would not know why. This check catches the problem in a few seconds, before you start a lesson.

**What a successful run looks like** (on the Jetson AGX Thor):

```
JAX devices
  cuda:0 (platform: gpu)
JAX computation (jit + vmap) ...
  ok, result computed on cuda:0
MJX simulation (64 worlds x 100 steps; the first compilation can take a few seconds) ...
  ok, final angle of world 0: 0.050 rad, of world 63: 0.565 rad
Offscreen rendering (MUJOCO_GL=egl) ...
  ok, 160x120 image drawn by NVIDIA Thor/PCIe
OK: JAX and MJX run on the GPU (NVIDIA Thor) and MuJoCo renders offscreen. Your setup is ready.
```

**How we know the check itself works.** Automatic tests in [`tests/`](tests/) simulate a broken setup (no GPU, GPU backend that cannot start, offscreen rendering that cannot load or draw) and verify that the script reports `FAILED` with a clear message instead of a long Python error. Each test is explained in [`tests/README.md`](tests/README.md). Run them with `python -m pytest`.

**Where to look**

| What | Where |
|---|---|
| The script, commented | [`check_setup.py`](check_setup.py) |
| The tests and their explanation | [`tests/`](tests/), [`tests/README.md`](tests/README.md) |
| How the check was designed and proven | [`documentation/features/verification-gpu-jax.md`](documentation/features/verification-gpu-jax.md) |
| What to do when it prints `FAILED` | [`INSTALL.md`, section 7](INSTALL.md#7-troubleshooting) |

### Step 3 — Lesson 00: MuJoCo, MuJoCo Warp and PyTorch basics, on a pendulum

![A blue bar with a red ball at its end swings above a grey floor, on a light blue sky.](lessons/00-mujoco-warp-pytorch-basics/results/pendulum.gif)

**What it is.** The first lesson of the tutorial, on the simplest robot there is: a pendulum. It presents the tools of the field (MuJoCo, MuJoCo Warp, PyTorch, Stable-Baselines3, RSL-RL, and the JAX family: JAX, MJX, Brax) and why the tutorial uses MuJoCo Warp and PyTorch, then shows step by step how a robot is described for MuJoCo (the MJCF format), how a simulation moves forward on the CPU, what a PyTorch tensor is, how MuJoCo Warp runs the same physics on the GPU for thousands of pendulums at once, why a CUDA graph makes it fast, and how PyTorch reads and changes the simulation without copying it. It ends with the GIF above, drawn without a screen.

**Why it is needed.** Lessons 01 and 02 train robots with these exact tools. Learning them on a pendulum, with no learning algorithm on top, makes each idea visible on its own. The lesson also shows how to trust a simulation: by checking it against a result computed by hand.

**What it shows.** Real results from the Jetson AGX Thor:

- the period of the pendulum measured in the simulation, 1.417 s, against 1.418 s computed by hand;
- MuJoCo Warp on the GPU and MuJoCo on the CPU agree to less than one millionth of a radian over 2 500 steps;
- 16 384 pendulums simulated at about 12 million steps per second with a CUDA graph, against about 4.5 million with a plain Python loop;
- MJX, measured the same way, is 3 times faster on this tiny pendulum, but 7 times slower on the biped of lesson 02, which touches the ground.

**Where to look**

| What | Where |
|---|---|
| The lesson | [`lessons/00-mujoco-warp-pytorch-basics/README.md`](lessons/00-mujoco-warp-pytorch-basics/README.md) |
| Its seven scripts and the pendulum model | [`lessons/00-mujoco-warp-pytorch-basics/`](lessons/00-mujoco-warp-pytorch-basics/) |
| Its results (GIF, curve, speed table) | [`lessons/00-mujoco-warp-pytorch-basics/results/`](lessons/00-mujoco-warp-pytorch-basics/results/) |
| Its tests | [`lessons/00-mujoco-warp-pytorch-basics/tests/`](lessons/00-mujoco-warp-pytorch-basics/tests/) |
| How the lesson was designed and every run recorded | [`documentation/features/lecon-00.md`](documentation/features/lecon-00.md) |

## Earlier experiments (to be turned into lessons)

These first experiments predate the tutorial structure; they will be rewritten as lessons. (The first pendulum scripts became lesson 00.)

- [`scripts/train_biped.py`](scripts/train_biped.py): a 2D biped trained to walk with PPO, written by hand in JAX, with the physics simulated on GPU by MJX. It will be ported to MuJoCo Warp and PyTorch, the tools chosen for the tutorial after a measured comparison ([`documentation/features/choix-pile.md`](documentation/features/choix-pile.md)). Models are in [`models/`](models/).

## Project documentation

- How a lesson is organized: [`lessons/README.md`](lessons/README.md). Technical terms: [`GLOSSARY.md`](GLOSSARY.md).
- How the project is organized and managed: [`documentation/`](documentation/README.md) (scoping, architecture, installation, experiments, tasks).
- Third-party components and licenses: [`third-party-notices.md`](third-party-notices.md).
- License: [MIT](LICENSE).

This project is developed with the help of Claude, an AI assistant by Anthropic. Every lesson is reviewed by the author before publication.
