# Feature: Checking JAX and MJX on the GPU

**Status**: ✅ Done (2026-12-13)
**Priority**: high
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: EF-02 (installation, check step), EQ-06 (clear message), EQ-04 (versions recorded)
**Depends on**: none (first task of milestone 1)

## Description

A small script, in English, that checks that a setup is ready for the tutorial: JAX sees an NVIDIA GPU, a compiled computation runs on it, and MJX simulates a MuJoCo model on that GPU. It prints the platform and the useful versions. It is used twice: by Antoine to validate the Jetson AGX Thor, then by the reader as the last step of the installation guide. The same script will later validate the x86 PC (D-018).

## Goal

Validate the Jetson before the lessons, and give the reader a simple way to know whether their setup works, before running a lesson.

## State observed on the Jetson (2026-12-13)

Noted by hand, without the script, in the existing virtual environment:

| Item | Value |
|---|---|
| Board | NVIDIA Jetson AGX Thor Developer Kit |
| JetPack / L4T | 7.2.2 / R39.2.2 |
| CUDA (nvcc) | 13.2 |
| GPU, driver | NVIDIA Thor, 595.113 |
| Python | 3.12.3 |
| JAX / jaxlib / plugin | 0.12.0.1 / 0.12.0.1 / `jax-cuda13-plugin` 0.12.0.1 |
| MuJoCo / MJX | 3.17.0 / 3.17.0 |
| `jax.devices()` | `[CudaDevice(id=0)]`, backend `gpu` |

x86 PC (later, D-018): AMD Ryzen 7 7700X, NVIDIA RTX 4070 Ti; JAX not installed yet.

## Impacted files

- `check_setup.py` (repository root, new)
- `tests/test_check_setup.py` and `tests/README.md` (root, new)
- `README.md` (root: "Step 1 — Check that your setup really uses the GPU")
- `.gitignore` (`.pytest_cache/`)
- `documentation/dev.md` (check command, hardware)
- `documentation/context.md` (exact hardware)

No existing logic does this job: `train_biped.py` prints the JAX backend at the start of training, but only after loading and compiling everything else.

## Expected behaviour

The script, run without any option:
1. prints the platform (system, architecture, Python) and the versions (JAX, jaxlib, MuJoCo, MJX, NumPy);
2. prints the devices seen by JAX and checks that at least one is a GPU;
3. compiles and runs a small computation (`jit` + `vmap`) on the GPU and checks the result;
4. loads a small MuJoCo model, transfers it to MJX and runs a few batched simulation steps (`vmap` over several worlds) on the GPU; checks that the state is finite (no `nan`);
5. ends with a clear `OK: …` line and exit code 0, or `FAILED: …` with the cause and a hint, and a non-zero exit code.

### Edge cases

- JAX installed without the CUDA plugin, or no GPU: JAX falls back to the CPU without any error; the script must detect it and fail with a message that points to the installation guide.
- Broken CUDA plugin, or one built for another CUDA version: `jax.devices()` raises an error; the script must end with `FAILED`, not with a traceback.
- `JAX_PLATFORMS=cpu` forced: same case, explicit failure.
- MuJoCo or MJX missing: explicit failure that says which package is missing.
- Slow first compilation: the script warns that it can take a few seconds.
- No display: the script opens no window.

## Open questions (Questions ouvertes)

- [x] 1. Location: at the root, `check_setup.py`, used by `INSTALL.md` for all lessons (no lesson depends on it, D-009 respected).
- [x] 2. Headless rendering (EGL): a separate task (`rendu-sans-ecran-egl`).
- [x] 3. Display only, no report file.
- [x] 4. x86 PC: Ryzen 7 7700X + RTX 4070 Ti, not set up yet; its validation is postponed (D-018).

## Acceptance criteria (Critères d'acceptation)

> The feature is done when every criterion has its proof.

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | On the Jetson AGX Thor, the script prints the platform and versions, sees the GPU, passes the JAX computation and the MJX simulation, and exits with `OK` and code 0 | Manual check: run the script on the Jetson, paste the output in this sheet | ✅ proven on 2026-12-13 (output in Notes) |
| 2 | Without a GPU (`JAX_PLATFORMS=cpu`), the script exits with `FAILED`, the cause ("does not see any GPU"), a pointer to the installation guide and a non-zero code (EQ-06) | Automatic test `test_fails_clearly_without_gpu` | ✅ proven on 2026-12-13 (2 passed, 2.30 s) |
| 5 | GPU backend that cannot start (broken plugin, simulated with `JAX_PLATFORMS=cuda` and an empty `CUDA_VISIBLE_DEVICES=`): `FAILED` with the cause, never a bare traceback; any unexpected error also ends with `FAILED` (EQ-06) | Automatic test `test_fails_clearly_when_gpu_backend_cannot_start`; safety net checked by hand (Notes) | ✅ proven on 2026-12-13 |
| 3 | The script, its messages and its comments are in English (D-007); it passes ruff | Review; `ruff check` if installed, otherwise `python3 -m py_compile` | ✅ 2026-12-13: reviewed, all in English; `py_compile` passes (ruff not installed yet) |
| 4 | The exact hardware and the Jetson versions are written in `documentation/dev.md` and `context.md` | Review | ✅ done on 2026-12-13 |

Requirements not applicable to this sheet: EQ-02 (no secret handled), EQ-13 (no image).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Write `check_setup.py` (English, no dependency on `models/`: the test model is a small MJCF written in the script): platform and versions, JAX devices and presence of a GPU, checked `jit` + `vmap` computation, batched MJX simulation (`vmap` over 64 worlds, 100 steps) with a `nan` check, final `OK` / `FAILED` line and exit code. Check: `python3 -m py_compile` (sensor), `ruff check` if installed (criterion 3).
- [x] Step 2 — Run `check_setup.py` on the Jetson and paste the output in "Notes" (criterion 1).
- [x] Step 3 — Write `tests/test_check_setup.py`: runs the script in a subprocess with `JAX_PLATFORMS=cpu` and checks `FAILED`, the pointer to the installation guide and a non-zero code. **Prerequisite for Antoine**: install pytest in the venv (`uv pip install pytest`), since the AI installs nothing (supervised profile).
- [x] Step 4 — Run the test (criterion 2).
- [x] Step 5 — Write the Jetson hardware and versions in `dev.md` (command `python check_setup.py`) and `context.md` (criterion 4).

## Notes / Decisions

Output on the Jetson AGX Thor, 2026-12-13, after the `/kit:validate` fixes (venv that contains JAX CUDA, exit code 0):

```
Platform
  system:       Linux 6.8.12-1029-tegra
  architecture: aarch64
  python:       3.12.3
Packages
  jax:                0.12.0.1
  jaxlib:             0.12.0.1
  jax-cuda13-plugin:  0.12.0.1
  jax-cuda13-pjrt:    0.12.0.1
  jax-cuda12-plugin:  not installed
  mujoco:             3.17.0
  mujoco-mjx:         3.17.0
  numpy:              2.5.4
JAX devices
  cuda:0 (platform: gpu)
JAX computation (jit + vmap) ...
  ok, result computed on cuda:0
MJX simulation (64 worlds x 100 steps; the first compilation can take a few seconds) ...
  ok, final angle of world 0: 0.050 rad, of world 63: 0.565 rad
OK: JAX and MJX run on the GPU (NVIDIA Thor). Your setup is ready.
```

Safety net checked by hand (error simulated during the JAX computation): `FAILED: unexpected error: ValueError('simulated XLA crash'). See INSTALL.md, or install a JAX build with CUDA support …`, exit code 1, full traceback on the error output.

- pytest was first installed in a venv other than the JAX one; the test would then have passed for the wrong reason ("JAX is not installed"). The tests are now skipped if JAX is missing (`pytest.importorskip`) and check the exact cause of the failure.
- `/kit:validate` (2026-12-13), critical reviewer: a broken CUDA backend gave a traceback instead of `FAILED` (fixed + test); a test that could pass without JAX (fixed); venv names specific to the machine in this sheet (removed); CUDA plugin version not shown (added); pointer to `INSTALL.md`, which does not exist yet (accepted until the `INSTALL.md` task, a standalone installation hint is added to the message); a non-NVIDIA GPU would be accepted ("NVIDIA" removed from the messages, Antoine's decision).
- After validation, at Antoine's request: `tests/README.md` explains each test, step by step, and why it exists; the root `README.md` gets a first "Steps" subsection for this check, the model for every later step (rule in `rules.md`).
