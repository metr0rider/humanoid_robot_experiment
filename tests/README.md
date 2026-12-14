# Tests

This folder holds the automatic tests of the project. They are written with
[pytest](https://docs.pytest.org/), the most common test tool in Python.

## Why tests in a tutorial?

A tutorial is only useful if its scripts behave as promised. Each test runs a
piece of the project and checks one precise behaviour. If a later change breaks
that behaviour, the test fails and tells you before a reader does.

## How to run them

From the root of the repository, in the Python environment where JAX is
installed:

```bash
python -m pytest tests/
```

Expected output: a line ending with `passed` and no `failed` (about 2 to 15
seconds, depending on whether JAX was already loaded once on the machine).

If JAX is not installed, the tests of `test_check_setup.py` are **skipped**,
not passed: without JAX, `check_setup.py` fails for another reason ("JAX is not
installed"), and the tests would succeed without proving anything.

## `test_check_setup.py`

These tests cover [`check_setup.py`](../check_setup.py), the script that checks
your installation (JAX sees the GPU, a computation runs on it, MJX simulates
on it, MuJoCo draws an image without a window). The script must say clearly what is wrong when the setup is broken,
instead of printing a long Python error that a beginner cannot read.

The tests do not need a broken machine: they **simulate** a broken setup with
environment variables, and run the script in a separate process, exactly as a
reader would type `python check_setup.py`.

All four tests then check the same four things (helper `assert_failed_cleanly`):

1. the exit code is not 0, so another program can tell the check failed;
2. the output contains `FAILED`;
3. the output points to `INSTALL.md` for help;
4. the output does not contain `OK:`, so a broken setup is never reported as
   ready.

### `test_fails_clearly_without_gpu`

- **What it simulates**: a machine where JAX has no GPU, for example a JAX
  installed without CUDA support.
- **How**: `JAX_PLATFORMS=cpu` tells JAX to use only the processor.
- **What it checks**: the four points above, and the message
  `JAX does not see any GPU`.
- **Why it exists**: this is the most common installation mistake. Without the
  check, the lessons would run very slowly on the processor and the reader
  would not know why.

### `test_fails_clearly_when_gpu_backend_cannot_start`

- **What it simulates**: a GPU backend that cannot start, as with a CUDA plugin
  that does not match the installed driver.
- **How**: `JAX_PLATFORMS=cuda` forces JAX to use CUDA, while
  `CUDA_VISIBLE_DEVICES=""` hides every GPU. JAX then fails while starting.
- **What it checks**: the four points above, and the message
  `JAX could not start its GPU backend`.
- **Why it exists**: in this case JAX raises an error before the script can
  look at the devices. An early version of `check_setup.py` printed a raw
  Python traceback here; this test makes sure it never comes back.

### `test_fails_clearly_when_rendering_backend_cannot_load`

- **What it simulates**: a machine where MuJoCo cannot load its drawing
  backend, for example because the EGL library of the driver is missing.
- **How**: `MUJOCO_GL=not-a-backend`, a name MuJoCo does not know. MuJoCo
  loads its backend when it is imported, so it fails right there. An invalid
  name is used on purpose: it fails on every machine, whatever is installed.
- **What it checks**: the four points above, and the message
  `Offscreen rendering failed (MUJOCO_GL=not-a-backend)`.
- **Why it exists**: since the failure happens while importing MuJoCo, it was
  first reported as an "unexpected error" that talked about JAX. This test makes
  sure the reader is told that rendering is the problem.

### `test_fails_clearly_when_rendering_cannot_draw`

- **What it simulates**: a backend that loads but cannot draw.
- **How**: `MUJOCO_GL=glfw` with `DISPLAY` and `WAYLAND_DISPLAY` empty. GLFW
  draws through a window, so without a display MuJoCo imports fine but fails
  when the check starts drawing.
- **What it checks**: the four points above, and the message
  `Offscreen rendering failed (MUJOCO_GL=glfw)`.
- **Why it exists**: it exercises the rendering check itself, which the
  previous test never reaches.

## `test_install_guide.py`

These tests cover [`INSTALL.md`](../INSTALL.md), the installation guide.
When `check_setup.py` fails, it tells the reader to look at `INSTALL.md`, whose
"Troubleshooting" section has one entry per failure cause. If someone changes a
message in the script, or removes an entry from the guide, the reader would
land on a guide that does not explain their error. These tests catch that.

They only read the two text files, so they need neither JAX nor a GPU.

The list `FAILURE_CAUSES` at the top of the file holds the start of every
`FAILED` message the script can print. For each cause:

- **`test_failure_cause_is_still_printed_by_the_script`** checks that the
  sentence is still in `check_setup.py`. **Why**: if a message is reworded, the
  list must be updated, otherwise the guide would explain an error that no
  longer exists.
- **`test_failure_cause_has_a_troubleshooting_entry`** checks that the sentence
  appears, between backquotes, in the "Troubleshooting" section of
  `INSTALL.md`. **Why**: every error the reader can see must have its
  explanation and its fix.

**`test_guide_exists_where_the_script_points`** checks that the script mentions
`INSTALL.md` and that the file exists, so the pointer is never broken.

## What is not tested automatically

The success case (`OK: JAX and MJX run on the GPU`) needs a real NVIDIA GPU
with a working CUDA setup, so it is checked by hand by running
`python check_setup.py` on the target machine. Likewise, the installation
guide itself is checked by following it by hand in a new, empty virtual
environment.
