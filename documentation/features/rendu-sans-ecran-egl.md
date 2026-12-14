# Feature: Headless rendering (EGL) on the Jetson

**Status**: ✅ Done (2026-12-14)
**Priority**: high
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: scoping risk "Headless rendering (EGL) does not work on the Jetson AGX Thor"; prepares EF-06 (lesson 00 results shown as images) and EF-09 (video without a display, milestone 2); EQ-06 (clear message)
**Depends on**: `verification-gpu-jax.md`, `install-guide.md` (done)

## Description

MuJoCo can draw a scene into an image without opening a window, through EGL, an interface that gives OpenGL access to the GPU without a display. This task checks that it works on the Jetson, makes the check permanent for readers, and documents how to use it. The lessons will need it to produce their images and GIFs, also over SSH.

## Goal

Remove the risk early: if EGL did not work, the lessons would need a software fallback (OSMesa) or a different way to show results. Then give readers a one-command way to know that rendering works on their machine.

## State observed on the Jetson (2026-12-14)

Read-only probe from the JAX virtual environment, with `DISPLAY` and `WAYLAND_DISPLAY` unset and `MUJOCO_GL=egl` (nothing written to the project):

| Item | Value |
|---|---|
| EGL libraries | `libEGL.so.1` (glvnd), `libEGL_nvidia.so.0` (`tegra-egl`), `libEGL_mesa.so.0` |
| OSMesa | not installed (the fallback of the scoping is not available as is) |
| `mujoco.Renderer`, biped model, 320×240 | 50 frames rendered, `uint8` RGB, not blank, about 104 frames/s |
| OpenGL in the EGL context | `GL_VENDOR` = `NVIDIA Corporation`, `GL_RENDERER` = `NVIDIA Thor/PCIe`: rendering runs on the GPU, not in software |
| Python packages | `pyopengl` 3.1.10 (pulled by `mujoco`), `pillow` 13.0.0 and `matplotlib` 3.11.2 present in the old venv but **not** installed by `INSTALL.md` |

Pitfall found: a `Renderer` created without `with` (or without `close()`) raises an `EGLError` traceback when Python exits. Always use `with mujoco.Renderer(...) as renderer:`.

So the main risk is lifted: EGL works on the Jetson GPU. What remains is to turn this probe into something permanent and documented.

## Impacted files

- `check_setup.py` (new check, see question 1)
- `tests/test_check_setup.py` (failure case), `tests/test_install_guide.py` (list of causes)
- `INSTALL.md` (troubleshooting entry), `README.md` (step 2 text)
- `documentation/context.md` (pitfalls), `documentation/architecture.md` (D-012 confirmed; risk table in `cadrage.md`)

No existing logic does this: `train_biped.py --render` uses the interactive viewer (`mujoco.viewer`), which needs a display.

## Expected behaviour

1. `MUJOCO_GL=egl` is set before `mujoco` is imported, unless the reader already set `MUJOCO_GL` themselves.
2. A small model is rendered into an image offscreen, without any window, and the image is checked: right size, not uniform (something was drawn).
3. The output says which OpenGL renderer drew it (the GPU name).
4. On failure: one `FAILED` (or warning, question 2) line with the cause and a pointer to `INSTALL.md`, never a bare traceback.

### Edge cases

- No display at all (SSH session): must work, this is the point of EGL.
- `MUJOCO_GL` already set to something else by the reader (`glfw`, `osmesa`): respected, and the message says which backend failed.
- EGL library missing or not usable (other machine, broken driver): clear message.
- Renderer not closed: no traceback at exit (use `with`).
- A machine whose EGL picks a software renderer (Mesa llvmpipe): rendering works but is slow; shown through the renderer name.

## Open questions (Questions ouvertes)

- [x] 1. A fifth check in `check_setup.py`: one command for the reader.
- [x] 2. A rendering failure makes the whole setup `FAILED`: every lesson shows images (EF-06).
- [x] 3. No image saved: the script writes no file; the proof goes in this sheet (numbers, renderer name).
- [x] 4. GIF creation (Pillow) stays out of this task: lesson 00 and the milestone 2 GIF tool; `pillow` is added to `INSTALL.md` by the first lesson that uses it.
- [x] 5. OSMesa is kept in the scoping risk table as the fallback for the x86 PC later; on the Jetson, EGL works.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | On the Jetson, with no display (`DISPLAY` unset), the check renders an image offscreen through EGL, checks it is not blank, prints the GPU renderer name, and the script still ends with `OK` | Manual check: run `env -u DISPLAY -u WAYLAND_DISPLAY python check_setup.py`, paste the output here | ✅ proven on 2026-12-14 (output in Notes) |
| 2 | When rendering cannot start, at import (invalid `MUJOCO_GL`) or at drawing time (`MUJOCO_GL=glfw` without a display), the output gives the cause and points to `INSTALL.md`, with no bare traceback | Automatic tests `test_fails_clearly_when_rendering_backend_cannot_load` and `test_fails_clearly_when_rendering_cannot_draw` | ✅ proven on 2026-12-14 (31 passed, after the review fixes) |
| 3 | No window is opened and no file is written by the check | Review of the code; the run of criterion 1 works over a session without display | ✅ 2026-12-14: no file written, no window API used (`mujoco.Renderer` only); run without `DISPLAY` passes |
| 4 | The new failure cause has its troubleshooting entry in `INSTALL.md` | `tests/test_install_guide.py` (cause added to its list) | ✅ proven on 2026-12-14 (3 new causes, each with its entry) |
| 5 | The pitfalls (`MUJOCO_GL` set before the import, close the renderer) are in `context.md`; D-012 and the scoping risk are updated | Review | ✅ done on 2026-12-14 |

Requirements not applicable to this sheet: EQ-02 (no secret), EQ-13 (no published image in this task).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — `check_setup.py`: set `MUJOCO_GL=egl` at the top of the script, before any `mujoco` import, unless already set; new check `check_offscreen_rendering()` after the MJX simulation: renders the inline pendulum model with `with mujoco.Renderer(...)`, checks the image size and that it is not uniform, prints the OpenGL renderer name (through PyOpenGL, already installed with `mujoco`; "unknown" if it cannot be read); any error becomes `FAILED: Offscreen rendering failed (MUJOCO_GL=…) …` with a pointer to `INSTALL.md`. Docstring and comments explain what EGL is (criteria 1, 3).
- [x] Step 2 — Tests: `test_fails_clearly_when_rendering_cannot_start` (`MUJOCO_GL=osmesa`) in `tests/test_check_setup.py`; the new cause added to `tests/test_install_guide.py`; both explained in `tests/README.md`; run `pytest tests/` (criteria 2, 4).
- [x] Step 3 — Docs: troubleshooting entry and expected output in `INSTALL.md`; README step 2 (five checks); pitfalls in `context.md`; `architecture.md` (D-012 confirmed on the Jetson, role of `check_setup.py`); `cadrage.md` risk row (EGL works on the Jetson, OSMesa kept for x86) (criterion 5).
- [x] Step 4 — Run `env -u DISPLAY -u WAYLAND_DISPLAY python check_setup.py` on the Jetson and paste the output here (criterion 1).

## Notes / Decisions

Run on the Jetson AGX Thor, 2026-12-14, with `DISPLAY` and `WAYLAND_DISPLAY` unset (exit code 0, nothing on the error output):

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

- Found while implementing: `import mujoco` already loads the OpenGL backend chosen by `MUJOCO_GL`. With an unusable backend (`osmesa` here), the import itself fails with an `AttributeError`, which the script first reported as an "unexpected error" with a JAX hint. The import in the MJX check now turns any non-"missing package" failure into `Offscreen rendering failed (MUJOCO_GL=…)`. With `MUJOCO_GL=glfw` and no display, the import works and the failure comes at drawing time, with the same message.
- The OK line changed (it now mentions rendering); `README.md` and `INSTALL.md` quote the new one. The sheets of finished tasks keep the old output, which is what was observed then.
- `/kit:validate` (2026-12-14), critical reviewer, all fixed at Antoine's request: an MJX import failure (for example `mujoco` and `mujoco-mjx` of different versions) was reported as a rendering failure (imports separated, new cause `MJX could not be imported` with its troubleshooting entry); the README step 1 quoted the new OK line as if it came from the fresh install (restored to the real output, dated); the rendering test depended on OSMesa being absent (now an invalid `MUJOCO_GL`, which fails everywhere) and never reached the drawing check (new `glfw` without display test); two messages did not point to `INSTALL.md` (added); "no file, no window" holds with EGL only (docstring and `architecture.md` say so).
- After the fixes (2026-12-14): 31 tests passed; without display, `egl` → `OK`, `not-a-backend` and `glfw` → `FAILED: Offscreen rendering failed (MUJOCO_GL=…)`; a broken MJX import, simulated by blocking `mujoco.mjx`, → `FAILED: MJX could not be imported (…) Check that 'mujoco' and 'mujoco-mjx' have the same version. See INSTALL.md.`, exit code 1.
