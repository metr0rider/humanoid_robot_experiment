# humanoid_robot_experiment

An experimental repository where I explore the capabilities of humanoid robots using reinforcement learning. This project is built with JAX and MuJoCo. Each experiment documents its objectives, methodology, implementation, and results, explaining what I wanted to achieve and how I approached it.

The repository is also meant to become a step-by-step tutorial for complete beginners: no prior knowledge of reinforcement learning, MuJoCo or JAX is expected. Each step below explains what was done, why, and where to look in the repository.

> **Status**: work in progress. The first lessons are being written; the steps below are the ones already available.

## Requirements

- Linux (or WSL2 on Windows) with an **NVIDIA GPU** and CUDA. The project is developed on an NVIDIA Jetson AGX Thor.
- Python 3 with JAX built for CUDA, MuJoCo and MJX.

Without an NVIDIA GPU you can still read every step: explanations and results are written down, nothing has to be run to understand them.

## Steps

### Step 1 — Check that your setup really uses the GPU

**What it is.** A small script, [`check_setup.py`](check_setup.py), that you run once after installing the project:

```bash
python check_setup.py
```

It answers one question: *will the lessons actually run on your GPU?* It does so in four checks:

1. it prints your platform and the versions of the key packages (JAX, its CUDA plugin, MuJoCo, MJX, NumPy), useful when you ask for help or compare results;
2. it lists the devices JAX can see and checks that at least one is a GPU;
3. it compiles a tiny computation with `jit` and `vmap` (two core JAX tools explained in the lessons) and checks that it runs on the GPU and gives the right result;
4. it simulates 64 pendulums in parallel with MJX (MuJoCo running on the GPU) for 100 steps, and checks that nothing exploded into `nan`.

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
OK: JAX and MJX run on the GPU (NVIDIA Thor). Your setup is ready.
```

**How we know the check itself works.** Automatic tests in [`tests/`](tests/) simulate a broken setup (no GPU, GPU backend that cannot start) and verify that the script reports `FAILED` with a clear message instead of a long Python error. Each test is explained in [`tests/README.md`](tests/README.md). Run them with `python -m pytest tests/`.

**Where to look**

| What | Where |
|---|---|
| The script, commented | [`check_setup.py`](check_setup.py) |
| The tests and their explanation | [`tests/`](tests/), [`tests/README.md`](tests/README.md) |
| How the check was designed and proven | [`documentation/features/verification-gpu-jax.md`](documentation/features/verification-gpu-jax.md) |
| Commands to install and run | [`documentation/dev.md`](documentation/dev.md) |

## Earlier experiments (to be turned into lessons)

These first experiments predate the tutorial structure; they will be rewritten as lessons.

- [`scripts/01_verifier_modele.py`](scripts/01_verifier_modele.py) to [`scripts/03_mjwarp_batch.py`](scripts/03_mjwarp_batch.py): load a MuJoCo model of a pendulum, simulate it on CPU, then many in parallel on GPU. Models are in [`models/`](models/).
- [`scripts/train_biped.py`](scripts/train_biped.py): a 2D biped trained to walk with PPO, written by hand in JAX, with the physics simulated on GPU by MJX.

## Project documentation

- How the project is organized and managed: [`documentation/`](documentation/README.md) (scoping, architecture, installation, experiments, tasks).
- Third-party components and licenses: [`third-party-notices.md`](third-party-notices.md).
- License: [MIT](LICENSE).

This project is developed with the help of Claude, an AI assistant by Anthropic. Every lesson is reviewed by the author before publication.
