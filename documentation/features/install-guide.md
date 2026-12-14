# Feature: Installation guide (Jetson)

**Status**: ✅ Done (2026-12-14)
**Priority**: high
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: EF-02 (step-by-step installation guide), EQ-04 (versions written down), EQ-06 (a clear way out of each failure), EQ-11 (postponed: Jetson only, D-018)
**Depends on**: `verification-gpu-jax.md` (done: the guide ends with `python check_setup.py`)

## Description

An `INSTALL.md` file at the root of the repository, in English, that takes a reader with an NVIDIA Jetson from a fresh JetPack to a working Python environment: virtual environment, JAX with CUDA, MuJoCo and MJX, then the final check with `check_setup.py`. It also explains what to do when the check prints `FAILED`.

## Goal

The "hands-on reader" of `cadrage.md` can install everything alone and knows, at the end, that the setup really uses the GPU. It also closes the gap left by the previous task: `check_setup.py` and its tests already point to `INSTALL.md`, which does not exist yet.

## State observed on the Jetson (2026-12-13)

Read-only look at the existing JAX virtual environment (nothing installed by the AI):

| Item | Value |
|---|---|
| JetPack / L4T | 7.2.2 / R39.2.2 |
| Python | 3.12.3 (system `/usr/bin`), venv created with `uv` 0.13.6 |
| JAX | `jax`, `jaxlib`, `jax-cuda13-plugin`, `jax-cuda13-pjrt` 0.12.0.1 |
| CUDA libraries | installed as pip wheels in the venv (`nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-cuda-runtime`…), which is what `jax[cuda13]` pulls in |
| MuJoCo | `mujoco` and `mujoco-mjx` 3.17.0, `glfw` and `pyopengl` present (viewer) |
| Other | `numpy` 2.5.4, `scipy` 1.18.1, `pytest` 9.2.0; also `warp-lang`, `jaxopt`, `trimesh` and an editable `playground` (not needed by the project) |

The exact commands used to create this environment were not recorded: see the open questions.

## Impacted files

- `INSTALL.md` (root, new)
- `README.md` (link to the guide; a "Steps" subsection, rule in `rules.md`)
- `tests/test_install_guide.py` (new, see criterion 3) and `tests/README.md`
- `documentation/dev.md` (installation command → points to `INSTALL.md`)

No existing logic does this job. `dev.md` has a one-line install command for the developer, not a guide for a reader.

## Expected behaviour

The guide, read from top to bottom:
1. **Before you start**: what is needed (Jetson with JetPack 7.x and CUDA 13, internet access, disk space), with a link to NVIDIA's documentation for flashing JetPack (not explained here).
2. **Check the system**: commands to read the JetPack, CUDA and Python versions, with the expected values.
3. **Create a virtual environment**, and why one is used.
4. **Install JAX with CUDA**, with the exact versions tested.
5. **Install MuJoCo, MJX and the other packages**, with the exact versions tested.
6. **Check the setup**: `python check_setup.py`, with the expected output, then `python -m pytest tests/`.
7. **Troubleshooting**: one entry per `FAILED` message of `check_setup.py`: what it means and what to do.
8. **Other machines**: a short note that x86 PCs and WSL2 will be covered later (D-018).

### Edge cases

- JetPack older than 7 (CUDA 12): the `cuda13` packages do not match; the guide says so before installing anything.
- The reader forgets to activate the virtual environment: `check_setup.py` then fails with "JAX is not installed" or "MuJoCo is not installed"; the troubleshooting section covers it.
- JAX installed without CUDA (plain `pip install jax`): `FAILED: JAX does not see any GPU`; covered by troubleshooting.
- No internet access during the install: out of scope, said in one line.
- Packages get newer versions after publication: the guide pins the versions it was tested with (`==`), so the result does not drift (D-011).

## Open questions (Questions ouvertes)

- [x] 1. JAX was installed with `pip` (`jax[cuda13]`), after the standard Jetson setup (JetPack flash); no extra step remembered. Criterion 2 (fresh venv) will reveal anything missing.
- [x] 2. The guide teaches `python3 -m venv` + `pip`; `uv` is mentioned as an alternative in one line.
- [x] 3. Exact versions pinned in the commands of `INSTALL.md`; the per-lesson `requirements-jetson.txt` files stay a separate backlog task (D-011).
- [x] 4. Antoine follows the guide in a new, empty virtual environment, sends the output, then deletes that environment.
- [x] 5. The installation becomes its own README step ("Step 1 — Install"); the GPU check becomes step 2.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | `INSTALL.md` exists, in English, and contains the sections 1 to 8 of "Expected behaviour", each command with its expected result | Review | ✅ proven on 2026-12-14 (reviewed: 8 sections, expected result after each command) |
| 2 | Followed word for word in a new, empty virtual environment on the Jetson AGX Thor, the guide ends with `OK: JAX and MJX run on the GPU` and the tests pass | Manual check by Antoine: run the commands of the guide in order, paste the output of `check_setup.py` and `pytest` in this sheet | ✅ proven on 2026-12-14 (fresh venv, output in Notes) |
| 3 | Every `FAILED` cause that `check_setup.py` can print has an entry in the troubleshooting section, and the file the script points to exists | Automatic test `tests/test_install_guide.py`: reads the causes from `check_setup.py`'s messages and checks each one appears in `INSTALL.md` | ✅ proven on 2026-12-14 (21 passed; a removed entry is detected) |
| 4 | The exact versions installed are written in the guide and match the output of `check_setup.py` (EQ-04) | Review: compare with the output of criterion 2 | ✅ proven on 2026-12-14 (jax 0.12.0.1, plugin 0.12.0.1, mujoco/mjx 3.17.0, numpy 2.5.4) |
| 5 | The guide says clearly which machines it covers (Jetson, JetPack 7.x) and that x86/WSL2 comes later (D-018) | Review | ✅ proven on 2026-12-14 (header and section 8) |
| 6 | The README links to the guide and has its "Steps" subsection (rule in `rules.md`); `dev.md` points to the guide | Review, links clicked on GitHub after the push | ✅ 2026-12-14: reviewed, every relative link checked locally (file exists); to click on GitHub after the push |

Requirements not applicable to this sheet: EQ-02 (no secret), EQ-13 (no image), EQ-03 (`pip-audit` belongs to the per-lesson dependency files task).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Write `INSTALL.md` (sections 1 to 8, English): `python3 -m venv` + `pip` (with the `python3-venv` apt package if Ubuntu lacks it), `uv` as a one-line alternative, versions pinned with `==` from the current Jetson venv, expected output of each check, one troubleshooting entry per `FAILED` cause (criteria 1, 4 first draft, 5).
- [x] Step 2 — Write `tests/test_install_guide.py`: for each `FAILED` cause, checks that the phrase is still printed by `check_setup.py` and has an entry in `INSTALL.md`, so the two files cannot drift apart; explain it in `tests/README.md`; run `pytest tests/` (criterion 3).
- [x] Step 3 — Antoine follows the guide word for word in a new, empty virtual environment and sends the full output (install, `check_setup.py`, `pytest`); fix the guide if a step is missing, paste the output in this sheet (criteria 2 and 4).
- [x] Step 4 — README: new "Step 1 — Install" subsection (what, why, output, "Where to look"), the GPU check becomes step 2, link from "Requirements"; `dev.md` points to `INSTALL.md` (criterion 6).

## Notes / Decisions

Fresh install on the Jetson AGX Thor, 2026-12-14: Antoine ran sections 2 to 6 of the guide word for word in a new, empty virtual environment (`git clone` skipped, the repository was already there), then deleted it. Every command succeeded on the first try. End of the output:

```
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
Failed to import warp: No module named 'warp'
Failed to import mujoco_warp: No module named 'warp'
MJX simulation (64 worlds x 100 steps; the first compilation can take a few seconds) ...
  ok, final angle of world 0: 0.050 rad, of world 63: 0.565 rad
OK: JAX and MJX run on the GPU (NVIDIA Thor). Your setup is ready.
...
============================== 21 passed in 2.07s ==============================
```

- The two `Failed to import warp` lines come from MJX, which looks for its optional MuJoCo Warp backend. They are harmless but would worry a beginner: the guide now says so in section 6.
- Only the packages named in the guide are pinned. Their dependencies were resolved to newer versions than in the old environment (for example the NVIDIA CUDA wheels 13.5 instead of 13.2, `ml_dtypes` 0.7.0). It works today; locking every dependency is the job of the per-lesson `requirements-jetson.txt` files (backlog task, D-011).
- `/kit:validate` (2026-12-14), critical reviewer. **Accepted as is by Antoine on 2026-12-14** ("nothing seems critical to me, I will push this version"); the fixes go to a backlog task:
  - ❌ `tests/test_install_guide.py` uses a hand-written list of causes: a new `FAILED` message added to `check_setup.py` without a troubleshooting entry is not detected, and a message left only in a comment still passes. Criterion 3 therefore proves less than it claims.
  - ❌ Criterion 6 is marked ✅ on a local check; clicking the links on GitHub after the push is still to do.
  - ⚠️ `pip-audit` on the pinned versions (EQ-03); `INSTALL_HINT` in `check_setup.py` still suggests an unpinned `jax[cuda13]`; "followed word for word" although `git clone` was skipped; "Python 3.12 or newer" only tested on 3.12; minor points (`JAX_PLATFORMS` in the backend entry, `--force-reinstall` downloads ~1 GB, "21 passed" in the README, unclear error if the Troubleshooting heading is renamed).
