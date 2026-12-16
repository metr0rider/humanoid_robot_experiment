# Feature: Installation guide (Jetson), revised for MuJoCo Warp + PyTorch

**Status**: ✅ Done: revision for the new stack on 2026-12-16 (first version, JAX, on 2026-12-14)
**Priority**: high
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: EF-02 (step-by-step installation guide), EQ-03 (versions known, `pip-audit`), EQ-04 (versions written down), EQ-06 (a clear way out of each failure), EQ-11 (postponed: Jetson only, D-018); D-021, D-024, D-025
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

## Revision for the new stack (2026-12-16)

The first version above installs JAX and MJX. The stack chosen on 2026-12-15 (D-021) is MuJoCo Warp + Warp + PyTorch, and lesson 00 already uses it (commit `0eec6e7`). This revision rewrites the guide, the check and their tests for that stack. It is needed by criterion 8 of `lecon-00.md`, and lesson 00's step 7 (Antoine's review) follows it.

### State observed (2026-12-16)

| Item | Value |
|---|---|
| Machine | Jetson AGX Thor, JetPack 7.2.2 (L4T R39.2.2), CUDA 13.2, Python 3.12.3, `uv` 0.13.6 |
| Install tried by Antoine | `~/venvs/lesson00_fresh` (53 packages), built in two steps, each with a dry run first: (1) `uv pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0`, so torch and its dependencies come from PyTorch's index only, with no extra index; (2) `uv pip install -r lessons/00-mujoco-warp-pytorch-basics/requirements-jetson.txt` from PyPI, which kept torch `2.15.0+cu132`. All 7 lesson scripts and the lesson tests passed (`lecon-00.md`, review round 4) |
| Versions | torch 2.15.0+cu132 (`torch.version.cuda` = 13.2), warp-lang 1.18.0, mujoco 3.17.0, mujoco-warp 3.17.0, numpy 2.5.4, pyopengl 3.1.10, pillow 13.0.0, matplotlib 3.11.2, pytest 9.2.0 |
| GPU seen | `torch.cuda.is_available()` True; `wp.get_cuda_devices()` = `['cuda:0']`, NVIDIA Thor, arch 110 |
| GPU hidden (`CUDA_VISIBLE_DEVICES=`) | `torch.cuda.is_available()` False; Warp prints `Warp CUDA error 100: no CUDA-capable device is detected` and `wp.is_cuda_available()` is False. This gives an automatic test of the "no GPU" failure |
| `pip-audit` | Not installed on the Jetson |
| Old files still in JAX | `INSTALL.md` (sections 4 to 8), `check_setup.py` (all checks), `tests/test_check_setup.py` (skipped without JAX), `tests/test_install_guide.py` (hand-written list of causes), `tests/README.md`, `README.md` (intro line, Requirements, steps 1 and 2), `documentation/dev.md` (Requirements, comments of the commands) |
| Still in JAX after this task | `scripts/train_biped.py`, until its port (milestone 2) |

The backlog task "Install guide follow-ups from `/kit:validate`" (Notes above) touches the same files: derive the `FAILED` causes automatically, pin `INSTALL_HINT`, `pip-audit`, click the links.

### Impacted files (revision)

- `INSTALL.md`: rewritten from section 4 on; sections 1 to 3 adapted (disk space, what is installed).
- `check_setup.py`: rewritten for PyTorch, Warp and MuJoCo Warp; offscreen rendering kept.
- `tests/test_check_setup.py`, `tests/test_install_guide.py`, `tests/README.md`.
- `README.md`: intro line, Requirements, steps 1 and 2, expected output. The full English README stays its own task (EF-01).
- `documentation/dev.md`: Requirements, command comments, tests paragraph.
- This sheet; `documentation/pilotage/tasks.md`.

No design section: the stack was decided and measured in `choix-pile.md` (D-021). This revision changes one script and its guide, with no interface used by other parts. The lessons do not import `check_setup.py`.

### Expected behaviour (revision)

`INSTALL.md` keeps its structure, read from top to bottom:

1. Before you start: Jetson with JetPack 7.x (CUDA 13), internet, disk space, terminal. Says that JetPack 6 (CUDA 12) will not work.
2. Check the system: as before.
3. Get the code and create a virtual environment: as before.
4. **Install PyTorch with CUDA** from PyTorch's own package index, and only from it: `pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0`. Explains why: the CUDA 13.2 build is published on PyTorch's index, while the `torch` of PyPI may be built for another CUDA version or for the CPU only (to check on the day of writing). Mixing both indexes in one command would let a package of the same name come from either one.
5. **Install MuJoCo, MuJoCo Warp, Warp and the other packages** from PyPI, with pinned versions. Says how to check that torch was not replaced (`2.15.0+cu132` kept).
6. Check the setup: `python check_setup.py`, its expected output, then `python -m pytest`.
7. Troubleshooting: one entry per `FAILED` cause of `check_setup.py`.
8. Other machines: x86 Linux and WSL2 later (D-018, EQ-11); native Windows excluded by choice (D-025); macOS or no NVIDIA GPU: read only.

`check_setup.py` checks, in order, and ends with one `OK: …` line (exit code 0) or one `FAILED: …` line (exit code 1):

1. platform and versions: torch and the CUDA version it was built for, warp-lang, mujoco, mujoco-warp, numpy, pyopengl;
2. PyTorch sees a CUDA GPU, and a small computation runs on it with the right result;
3. Warp starts and sees that GPU;
4. MuJoCo Warp simulates 64 pendulums for 100 steps on the GPU: finite angles, different from one world to the next. PyTorch reads them without copy (same address), and the step is replayed as a CUDA graph on a shared stream. These are the two fragile points of the stack (`context.md`);
5. offscreen rendering with EGL: as before.

### Edge cases (revision)

- JetPack 6 or older (CUDA 12): `cu132` wheels do not match. Said before installing anything.
- Virtual environment not activated: `PyTorch is not installed` (or the same for MuJoCo / MuJoCo Warp), with a troubleshooting entry.
- torch from PyPI instead of PyTorch's index, or replaced in step 5: PyTorch sees no GPU, or the version has no `+cu132`. The check prints which CUDA torch was built for, and troubleshooting covers it.
- GPU hidden or driver not loaded (`CUDA_VISIBLE_DEVICES=`, `nvidia-smi` failing): `PyTorch does not see any GPU`. Tested automatically.
- `mujoco` and `mujoco-warp` of different versions: MuJoCo Warp fails to import or to build the model, with its own message.
- Warp kernels compile at the first run, which takes a few seconds: the check says so before that step.
- New versions published after the guide: versions pinned (`==`), as before (D-011).

## Open questions of the revision (Questions ouvertes)

Answered by Antoine on 2026-12-16 ("ok pour tout", with one change to question 2):

- [x] 1. The guide is tested on the Jetson only; it says x86 Linux and WSL2 come later (D-018) and native Windows is excluded (D-025).
- [x] 2. JAX leaves the guide, but **the JAX code is not deleted**: it moves to a separate folder of JAX code examples. In this task, the JAX `check_setup.py` goes there, with a README and its pinned versions. Moving `scripts/train_biped.py` there is a separate backlog task, after the biped port, because the port starts from that file. The folder name and its place in `architecture.md` (D-026) are proposed in the plan.
- [x] 3. `python3 -m venv` + `pip` are taught, with uv in one line. Antoine's test of the guide checks the pip path.
- [x] 4. Versions are pinned in the commands of the guide, plus each lesson's `requirements-jetson.txt`, with no hashes.
- [x] 5. Antoine runs `pip-audit` on the installed environment without installing it there (for example `uvx pip-audit --path <site-packages>`), after a dry run. A vulnerability found is written in this sheet and decided by Antoine.
- [x] 6. The backlog task "Install guide follow-ups from `/kit:validate`" is merged into this one.
- [x] 7. `check_setup.py` checks zero copy and the CUDA graph.
- [x] 8. The README intro line and Requirements are updated here; the rest of the README stays with the EF-01 task.
- [x] 9. The guide is tested word for word, `git clone` included, in a temporary folder with a new venv.

## Revised acceptance criteria (Critères d'acceptation, new stack)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | `INSTALL.md`, in English, has sections 1 to 8 of "Expected behaviour (revision)", each command followed by its expected result; JAX and MJX appear in no installation step | Review; `grep -n -i "jax\|mjx" INSTALL.md` only finds the pointer to the JAX examples folder | ✅ proven on 2026-12-16 (reviewed; `grep` finds JAX only in the pointer of section 8) |
| 2 | torch is installed from PyTorch's index only: the guide uses `--index-url` for torch alone, and no `--extra-index-url` or `unsafe-best-match` anywhere | Automatic test in `tests/test_install_guide.py`; in Antoine's run (criterion 3), torch shows `2.15.0+cu132` after section 5 | ✅ proven on 2026-12-16 (tests pass, sabotage caught; Antoine's run: `+cu132` after sections 4 and 5) |
| 3 | Followed word for word on the Jetson (`git clone` into a temporary folder, new venv, `pip`), the guide ends with the `OK: …` line of `check_setup.py`; `python -m pytest` passes; with lesson 00's requirements installed, lesson 00's heavy tests pass | Manual check by Antoine; full output pasted in this sheet | ✅ proven on 2026-12-16 (Antoine: clone, sections 2 to 6, `OK`, `45 passed`, heavy `1 passed`) |
| 4 | The versions written in the guide match those printed by `check_setup.py` in that run (EQ-04) | Review against the output of criterion 3 | ✅ proven on 2026-12-16 (versions printed = versions of the guide) |
| 5 | `check_setup.py` runs checks 1 to 5 (versions, PyTorch on the GPU, Warp sees the GPU, MuJoCo Warp with zero copy and CUDA graph, offscreen rendering) and ends with one `OK: …` line and exit code 0 on a working setup | Run on the Jetson in `warp_torch` and in the guide's venv, output in this sheet | ✅ proven on 2026-12-16 (`OK` in `warp_torch`, `lesson00_fresh` and Antoine's `humanoid`; after the review, the CUDA graph is proven by comparison with native MuJoCo, sabotage caught) |
| 6 | With the GPU hidden (`CUDA_VISIBLE_DEVICES=`), the check ends with `FAILED: PyTorch does not see any GPU …`, points to `INSTALL.md`, exit code ≠ 0, no `OK:` | Automatic test `tests/test_check_setup.py` | ✅ proven on 2026-12-16 (`test_fails_clearly_without_gpu`) |
| 7 | When the rendering backend cannot load (`MUJOCO_GL=not-a-backend`) or cannot draw (`glfw` without display), the check fails cleanly with `Offscreen rendering failed (MUJOCO_GL=…)` | Automatic tests (kept from the first version) | ✅ proven on 2026-12-16 (two rendering tests) |
| 8 | When the packages are missing (Python started without its site-packages, `python -S`), the check fails cleanly with `PyTorch is not installed`, not with a Python traceback | Automatic test `tests/test_check_setup.py` | ✅ proven on 2026-12-16 (`test_fails_clearly_when_packages_are_missing`) |
| 9 | Every `FAILED` cause of `check_setup.py` has an entry in the troubleshooting section. The causes are read from the script's code (with `ast`), not from a hand-written list | Automatic test `tests/test_install_guide.py`; sabotage check: a new message added to the script without an entry makes the test fail | ✅ proven on 2026-12-16 (16 causes read by `ast`; 4 sabotage checks) |
| 10 | Without PyTorch, the tests of `check_setup.py` are skipped, never passed | Automatic (`pytest.importorskip("torch")`), seen in the output | ✅ proven on 2026-12-16 (`1 skipped` with torch blocked) |
| 11 | `pip-audit` finds no known vulnerability in the installed environment, or each one found is listed here with Antoine's decision (EQ-03) | Antoine runs it after the dry run; output in this sheet | ✅ proven on 2026-12-16 (setuptools fixed to 84.2.1, then no known vulnerability; torch 2.15.0 audited by name: none; `jax-examples/` excluded from EQ-03 by Antoine, D-026) |
| 12 | The guide states its machines: Jetson with JetPack 7.x tested; x86 Linux and WSL2 later (D-018); native Windows excluded (D-025); no NVIDIA GPU means read only | Review | ✅ proven on 2026-12-16 (header and section 8 reviewed) |
| 13 | README (intro line, Requirements, steps 1 and 2 with the new expected output), `dev.md` and `tests/README.md` describe the new stack; `INSTALL_HINT` gives pinned versions; local links exist; the links are clicked on GitHub after the push | Review; link check script; `grep` for JAX outside the JAX folder, history and finished sheets; Antoine clicks the links | ✅ proven on 2026-12-16 (review, 0 missing local link, `grep`; GitHub links clicked by Antoine after the push of `99cf84c`, all working) |
| 14 | The JAX `check_setup.py` is kept in the JAX examples folder, with a README (what it is, versions it ran with, not maintained, how to install) and its requirements; it still ends with `OK` in the old JAX venv; the root `python -m pytest` does not collect that folder | Run in `jax_thor_test`, output here; root pytest output | ✅ proven on 2026-12-16 (`OK` in `jax_thor_test`; `--collect-only` finds nothing in `jax-examples/`) |

Not applicable: EQ-02 (no secret is involved), EQ-13 (no image).


## Revised plan (Plan d'implémentation, new stack)

Approved by Antoine on 2026-12-16, with the folder name `jax-examples/`.

- [x] Step 1 — JAX examples folder (proposal: `jax-examples/` at the root): move the JAX `check_setup.py` there with a README and a `requirements-jetson.txt` that holds the versions of `INSTALL.md` from 2026-12-14; run it in `jax_thor_test`. Add decision D-026 to `architecture.md` (the folder, what goes in, not maintained, not collected by the root pytest), and update the line in `cadrage.md` that excludes JAX from the lessons. Add a backlog task: move `scripts/train_biped.py` there after the port (criterion 14).
- [x] Step 2 — New `check_setup.py`: checks 1 to 5, messages `FAILED: …` that each say what to do, `INSTALL_HINT` with pinned versions, code commented for beginners; run it in `warp_torch` (criterion 5).
- [x] Step 3 — Tests:
  - `tests/test_check_setup.py`: no GPU, missing packages, rendering, skipped without torch;
  - `tests/test_install_guide.py`: causes read with `ast`, torch from its index only, plus a sabotage check;
  - `tests/README.md`.

  Run the whole root suite (criteria 2, 6 to 10).
- [x] Step 4 — `INSTALL.md` rewritten: sections 1 to 8, troubleshooting for each cause, machines (criteria 1, 2, 4 first draft, 12).
- [x] Step 5 — README (intro line, Requirements, steps 1 and 2), `dev.md`, pointers in `AGENTS.md` and `context.md`; check the links locally and `grep` for JAX (criterion 13 except the GitHub clicks).
- [x] Step 6 — Antoine follows the guide word for word (clone in a temporary folder, new venv, pip), installs lesson 00's requirements and runs its heavy tests, then runs `pip-audit` after a dry run; outputs in this sheet; fix the guide if needed (criteria 3, 4, 11).
- [x] Step 7 — `/kit:validate`; after the push, Antoine clicks the links (criterion 13). Then lesson 00's step 7.

### Step 1 — `jax-examples/` (2026-12-16)

- `check_setup.py` moved from the root with `mv`. Its docstring says what it was and that it is no longer maintained. Its messages now point to `jax-examples/README.md` instead of `INSTALL.md`, since `INSTALL.md` no longer covers JAX. `INSTALL_HINT` names the pinned file. Nothing else changed.
- `jax-examples/README.md` says:
  - why the folder exists (D-021, D-026) and that its code is not maintained;
  - that it needs its own environment;
  - what the file shows;
  - what will come later (`train_biped.py`) and where older JAX code is (commit `ff9172b`, `features/choix-pile/`);
  - how to install and run it;
  - how to read the JAX-period guide (`git show 5249554:INSTALL.md`).
- `jax-examples/requirements-jetson.txt`: `jax[cuda13]==0.12.0.1`, `mujoco==3.17.0`, `mujoco-mjx==3.17.0`, `numpy==2.5.4`, `pyopengl==3.1.10` (versions read in `jax_thor_test`).
- Run in `jax_thor_test`, without `DISPLAY`: exit code 0. End of the output: `ok, result computed on cuda:0`; MJX `final angle of world 0: 0.050 rad, of world 63: 0.565 rad`; `160x120 image drawn by NVIDIA Thor/PCIe`; `OK: JAX and MJX run on the GPU (NVIDIA Thor) and MuJoCo renders offscreen. Your setup is ready.` This is the first half of criterion 14. The second half, the root pytest not collecting the folder, is checked at step 3.
- D-026 is added to `architecture.md`, along with the structure lines and the role table. The `cadrage.md` exclusion line points to the folder. A backlog task (milestone 2) will move `train_biped.py` there after the port.
- Until step 2, the root has no `check_setup.py`, so the root tests that read it fail. They are rewritten at steps 2 and 3.

### Step 2 — new `check_setup.py` (2026-12-16)

The structure of the first version is kept: one function per check, `CheckFailed` with a message that says what to do, a safety net for unexpected errors, and a final line that is always `OK` or `FAILED`. The checks are now:
- PyTorch: import, the CUDA version it was built for (`torch.version.cuda`, or "CPU-only build"), GPU seen, and a batch computed with the right result;
- Warp: import, `wp.init()`, CUDA seen;
- MuJoCo Warp: import (a separate message when `mujoco` and `mujoco-warp` do not match), then 64 pendulums on one stream shared with PyTorch. The start angles are written by PyTorch through `wp.to_torch`, and the same address is checked. One warm-up step, one step recorded with `wp.ScopedCapture`, 99 replays, then: finite angles, and angles that moved;
- rendering: unchanged.

`INSTALL_HINT` gives the pinned PyTorch command.

Runs on the Jetson, 2026-12-16:

| Case | Result |
|---|---|
| `warp_torch` | `OK: PyTorch, Warp and MuJoCo Warp run on the GPU (NVIDIA Thor) and MuJoCo renders offscreen. Your setup is ready.`, 6.2 s |
| `lesson00_fresh` | Same `OK`, 5.0 s; versions torch 2.15.0+cu132, warp-lang 1.18.0, mujoco 3.17.0, mujoco-warp 3.17.0, numpy 2.5.4, pyopengl 3.1.10 |
| Empty Warp kernel cache (`WARP_CACHE_PATH` set to an empty folder) | `OK` in 29.8 s: this is the cost of a reader's very first run, now written in the message |
| `CUDA_VISIBLE_DEVICES=` | `FAILED: PyTorch does not see any GPU (PyTorch 2.15.0+cu132, built for CUDA: 13.2). See INSTALL.md: …`, exit code 1 |
| `python -S` | `FAILED: PyTorch is not installed (No module named 'torch'). …` |
| `MUJOCO_GL=glfw` without a display | `FAILED: Offscreen rendering failed (MUJOCO_GL=glfw): FatalError(…)` |
| `MUJOCO_GL=nope` | `FAILED: Offscreen rendering failed (MUJOCO_GL=nope): RuntimeError('invalid value for environment variable MUJOCO_GL: nope')` |

MuJoCo Warp's final angles, 0.050 rad and 0.565 rad, are those printed by MJX in the JAX check, for the same pendulums and the same steps.

### Steps 3 and 4 — tests and `INSTALL.md` (2026-12-16)

**`tests/test_check_setup.py`**: 4 tests. Each one runs the script in its own process and checks the exit code, `FAILED`, the pointer to `INSTALL.md`, the absence of `OK:`, and (new) no traceback on stderr.
- No GPU (`CUDA_VISIBLE_DEVICES=`), new.
- Missing packages (`python -S`), new.
- Rendering backend that cannot load, kept.
- Backend that cannot draw, kept.

The file is skipped without torch (`pytest.importorskip("torch")`). Seen with `import torch` blocked: `SKIPPED [1] … could not import 'torch'`, `1 skipped`.

**`tests/test_install_guide.py`**: the causes are read with `ast` from every `CheckFailed(...)` message and every `"FAILED: …"` literal, cut before ` (`, `:`, `.` or `,`. That gives 16 causes, including `unexpected error`.
- A guard test checks that at least 10 causes are found, that none is empty, and that two known ones are there.
- Every cause must appear between backquotes in section 7 of `INSTALL.md`.
- The `pip install` commands are read from the guide (code blocks and inline text):
  - every torch command must be exactly `pip install [--force-reinstall] --index-url https://download.pytorch.org/whl/cu132 torch==<version>`;
  - no command may use `--extra-index-url` or `unsafe-best-match`. The guide may name them in its explanation: a first version of the test forbade the words anywhere and failed on that sentence, so it was narrowed to the commands;
  - the torch command suggested by `INSTALL_HINT` must appear in the guide.
- 21 tests.

**Sabotage checks** (each change undone with a saved copy, `cmp` identical afterwards):

| Change | Result |
|---|---|
| New `CheckFailed("Something new broke (demo).")` in `check_setup.py` | `1 failed`: `no troubleshooting entry in INSTALL.md for: Something new broke` |
| Heading `Wrong PyTorch result on the GPU` removed from the guide | `1 failed`, cause named |
| `--extra-index-url https://example.org/simple` added to the command of section 5 | `1 failed` (`test_no_command_mixes_two_package_indexes`) |
| `CheckFailed("Only in a comment.")` written in a comment | `21 passed`: comments are ignored, which closes the 2026-12-14 objection |

**`INSTALL.md`**: sections 1 to 8 rewritten for the new stack.
- Disk space is about 7 GB (`lesson00_fresh` takes 5.9 GB).
- Section 4 installs torch from PyTorch's index alone, checks `+cu132`, and says why there are two commands.
- Section 5 installs mujoco, mujoco-warp, warp-lang, numpy, pyopengl and pytest from PyPI, then checks that torch was kept. It also says that lesson requirements, with `torch==2.15.0`, change nothing, since `2.15.0+cu132` satisfies `==2.15.0`.
- Section 6 has the expected `OK` line, the 30 s first run, and the pytest summary.
- Section 7 has 11 entries covering the 16 causes.
- Section 8 covers the machines (D-018, D-025) and points to `jax-examples/`.
- `grep -i "jax\|mjx" INSTALL.md` finds only that pointer (line 189).

**`tests/README.md`** is rewritten for both files. The root `pytest.ini` comment and marker now say "MuJoCo Warp on the GPU".

**Runs**:
- `warp_torch` and `lesson00_fresh`: `45 passed, 1 deselected` (15.2 s and 14.0 s); `-m heavy`: `1 passed, 45 deselected` (16 s).
- `pytest --collect-only` collects nothing from `jax-examples/` (`testpaths = tests`). This is the second half of criterion 14.

### Step 5 — README and pointers (2026-12-16)

- `README.md`:
  - intro line ("built with MuJoCo, MuJoCo Warp and PyTorch") and Requirements;
  - step 1 rewritten: what the guide installs, why two package indexes, expected result, the guide's tests, a link to `jax-examples/`;
  - step 2 rewritten: the five checks, why, the real output of 2026-12-16, the failure tests, "where to look" (this sheet, plus `verification-gpu-jax.md` for the JAX version);
  - the biped line says that it needs a JAX environment and will move to `jax-examples/` once ported.
- `documentation/dev.md`: requirements and configuration of 2026-12-16, a line on the JAX environment of `train_biped.py`, comments of the commands, the tests paragraph.
- `documentation/context.md`: the stack line, and the check pitfall (torch from the wrong index; first run 30 s, cache in `~/.cache/warp`).
- `AGENTS.md`: the Technologies line, and two rows in "Où trouver quoi" (`check_setup.py` / `INSTALL.md`, `jax-examples/`).
- `lessons/README.md`: JAX → PyTorch / Warp in the versions rule and the heavy-tests comment.
- Local links of `README.md`, `INSTALL.md`, `jax-examples/README.md`, `tests/README.md`, `dev.md` and `lessons/README.md` checked by a script: 0 missing. External links to click: NVIDIA JetPack, uv, pytest. The GitHub clicks wait for the push (criterion 13).
- `grep -i "jax|mjx"` outside `jax-examples/`, `features/`, history and `scripts/` leaves only:
  - legitimate mentions: lesson 00 and the glossary (JAX as the alternative), the architecture decisions, the cadrage, the biped still in JAX (`rules.md`, `architecture.md` roles, `dev.md`, README biped line), backlog and finished-task lines;
  - test samples using JAX words as glossary terms;
  - sheet names (`questions.md`, `third-party-notices.md`).

### Step 6 — Antoine follows the guide word for word (2026-12-16)

Clone from GitHub into `/tmp/clone/`, at `18b5513 (HEAD -> main, origin/main)`.

Then Antoine ran sections 2 to 6 of the guide to the letter, in a new venv `~/venvs/humanoid`, with `pip`:

- Section 2: `R39 (release), REVISION: 2.2`; `nvidia-smi` driver 595.113, `CUDA Version: 13.2`; `Python 3.12.3`.
- Section 3: pip 24.0 upgraded to 26.3.1.
- Section 4: `Looking in indexes: https://download.pytorch.org/whl/cu132`. All dependencies came from that index (torch 483.7 MB, cuDNN 595.3 MB, cuBLAS 513.0 MB, triton 263.3 MB…), with no error. `pip list | grep torch` → `torch 2.15.0+cu132`.
- Section 5: 15 packages from PyPI. `torch 2.15.0+cu132` was kept.
- Lesson 00 requirements: `Requirement already satisfied: torch==2.15.0 … (2.15.0+cu132)`. Pillow 13.0.0, matplotlib 3.11.2 and their dependencies were added.
- `python check_setup.py`: versions torch 2.15.0+cu132, warp-lang 1.18.0, mujoco 3.17.0, mujoco-warp 3.17.0, numpy 2.5.4, pyopengl 3.1.10 (the guide's, criterion 4). `built for CUDA: 13.2`. Final angles 0.050 and 0.565 rad. `OK: PyTorch, Warp and MuJoCo Warp run on the GPU (NVIDIA Thor) and MuJoCo renders offscreen. Your setup is ready.`
- `python -m pytest`: `45 passed, 1 deselected in 13.70s`. `python -m pytest -m heavy`: `1 passed, 45 deselected in 15.71s`. That test runs the heavy tests of lesson 00, so it also covers lesson 00's criterion 8.

**`uvx pip-audit --path ~/venvs/humanoid/lib/python3.12/site-packages`**:
- `Found 5 known vulnerabilities in 1 package`. All are in **setuptools 78.1.0**, which came from PyTorch's index as a dependency of torch (`Requires-Dist: setuptools>=77.0.3`): PYSEC-2025-49 (fixed in 78.1.1), PYSEC-2026-3447 (fixed in 83.0.0) and GHSA-xmj3-9gf7-h52w (fixed in 84.1.0). Each PYSEC line is printed twice.
- `torch` was skipped: `Dependency not found on PyPI and could not be audited: torch (2.15.0+cu132)`. The `+cu132` build is not on PyPI, so its vulnerabilities are not checked by this command.
- pip-audit also printed a warning that it ran pip with uv's own Python. The listed packages (setuptools 78.1.0, torch +cu132) are those of `~/venvs/humanoid`, so `--path` did audit the venv.
- Decided by Antoine (2026-12-16):
  - `setuptools==84.2.1` (PyPI; the version of `warp_torch`, where everything runs; torch asks for `>=77.0.3`) is added to the command of section 5, with one line saying why;
  - torch is audited by name and version (`torch==2.15.0`, `--no-deps`), run by Antoine.
- Audits after the decisions (Antoine, 2026-12-16):
  - `uvx pip-audit --no-deps -r` on `torch==2.15.0`: `No known vulnerabilities found`. pip-audit only warned that hashes are advised with `--no-deps`.
  - `pip install setuptools==84.2.1` in `~/venvs/humanoid`, which replaced 78.1.0, then `uvx pip-audit --path …/site-packages`: `No known vulnerabilities found`. torch was still skipped, being covered by the audit above.
  - Criterion 11 is proven.

### `/kit:validate` (2026-12-16)

My own checks:
- `avant_commit` is empty; `py_compile` passes on the 4 Python files;
- `check_setup.py` gives `OK`, and exit code 1 without a GPU;
- `47 passed, 1 deselected`, and `-m heavy`: `1 passed`.

Critical reviewer (`kit:critique`), objections and answers:

| No. | Objection | Answer |
|---|---|---|
| 1 | ❌ Security, medium: the troubleshooting command `pip install --force-reinstall --index-url …cu132 torch==2.15.0` also reinstalls torch's dependencies from PyTorch's index, so setuptools goes back to the vulnerable 78.1.0 | **Fixed**: the entry now says to run the command of section 5 again, and the new test `test_a_forced_reinstall_of_torch_is_followed_by_section_5` checks it (sabotage: sentence removed → fails). `--no-deps` was not used: it would leave out the CUDA libraries when torch came from the wrong index |
| 2 | ❌ The CUDA graph replay was not really checked: the warm-up step already moves the angles, so 99 replays doing nothing would still pass | **Fixed**: worlds 0 and 63 are compared with native MuJoCo after the same 100 steps (`ANGLE_TOLERANCE = 1e-5` rad; gaps measured: 1.2e-8 and 1.4e-7). The message is `The MuJoCo Warp simulation differs from native MuJoCo`, with a troubleshooting entry. It replaces `did not move the pendulums`. Sabotage: replays removed → `FAILED: … world 0 ends at 0.1000 rad instead of 0.0503 rad`, exit code 1 |
| 3 | ⚠️ "Writes nothing to disk" is false: Warp caches its kernels in `~/.cache/warp` | **Fixed** in the docstring and `architecture.md` ("writes only Warp's cache of compiled GPU code") |
| 4 | ⚠️ Criterion 3 was run before `setuptools==84.2.1` was added to section 5. Antoine installed it apart, with the same version and from the same index (PyPI) | **Noted here**, as Antoine accepted. The command differs by this one package; the audit afterwards is clean |
| 5 | ⚠️ The guide on GitHub (`18b5513`) installs the vulnerable setuptools | To push as soon as the fixes are committed (`/kit:finish`) |
| 6 | ⚠️ `jax-examples/` was never audited (EQ-03) | **Excluded from EQ-03 by Antoine** (2026-12-16): written in D-026 and in `jax-examples/README.md` ("not checked for known vulnerabilities … at your own risk") |
| 7 | A broken `import mujoco` was reported as a rendering failure | **Fixed**: an `ImportError` that does not mention OpenGL/EGL now gives `MuJoCo could not be imported`, with its own troubleshooting entry (17 causes). No automatic test: a broken MuJoCo binary cannot be simulated simply |
| 8 | Unchecked expected behaviour ("different from one world to the next"); the torch test ignores `pip install torch` with no version and commands split over two lines | **Fixed**: the native comparison covers two different worlds. The test now sees any `torch`, `torch==…` or `torch>=…`, and joins `\` continuations. Sabotage: bare `pip install torch` → 2 failed; `--extra-index-url` on a continuation line → 1 failed |
| 9 | Test counts written in the docs will change | Kept: the guide and `tests/README.md` say "a line such as"; updated to `47 passed, 1 deselected` |

After the fixes:
- `OK` in `warp_torch` and `lesson00_fresh`;
- `47 passed, 1 deselected`; `-m heavy`: `1 passed, 47 deselected`;
- 0 missing local links;
- every sabotage file restored (`cmp`).

### Closing (2026-12-16)

The task is closed while criterion 13 is still 🟡 (confirmed by Antoine on 2026-12-16): its GitHub links can only be clicked after the push of the closing commit. They are clicked together with the links of lesson 00, in its step 7 (`tasks.md`). The links to click are `INSTALL.md` (NVIDIA JetPack, uv), `README.md` steps 1 and 2, `jax-examples/README.md` and `tests/README.md` (pytest).
