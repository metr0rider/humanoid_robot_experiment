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
python -m pytest
```

This also runs the quick tests of every lesson (`lessons/NN-name/tests/`),
each lesson in its own pytest process. Heavy tests (MJX compilation, short
training) are skipped; run them with `python -m pytest -m heavy`. These settings
are in [`pytest.ini`](../pytest.ini).

Expected output: a last line such as `51 passed, 1 deselected`, with no
`failed` and no `error`; `deselected` counts the heavy tests, skipped on purpose
(about 2 to 20 seconds, depending on whether JAX was already loaded once on
the machine).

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

## `test_pytest_config.py`

These tests cover the pytest settings: the root [`pytest.ini`](../pytest.ini)
and the one of the lesson template,
[`lessons/_template/pytest.ini`](../lessons/_template/pytest.ini). Each test
builds a small repository in a temporary folder, runs pytest there and reads its
summary.

- **`test_each_lesson_tests_its_own_code`**: two lessons each have an `env.py`
  with a different value, and a test file `test_env.py` that checks it. Each
  lesson is run from outside its folder, in its own process. **Why**: lessons
  copy code from each other, so files of the same name will exist; run in one
  process, a lesson's tests could silently get another lesson's `env.py`. The
  setting `pythonpath = .` of the lesson's `pytest.ini` makes its own files
  importable; the test fails without it.
- **`test_heavy_lesson_tests_run_only_when_asked`**: a test marked `heavy` is
  left out by default and is the only one run with `-m heavy`. **Why**: heavy
  tests take minutes; the quick ones must stay quick enough to run before each
  commit.
- **`test_root_settings_collect_only_the_root_tests`**: a failing test placed in
  a lesson is not collected by a root run. **Why**: lessons are run by
  `test_lessons_run.py`, each in its own process, never mixed with the root
  tests.

Note: any `-m` option given on the command line replaces the default
`-m "not heavy"`. For example `python -m pytest -m "not slow"` would also run
the heavy tests; write `-m "not heavy and not slow"` instead.

## `test_lessons_run.py`

- **`test_quick_tests_of_every_lesson_pass`**: starts pytest in each lesson
  folder, one after the other, and fails with the output of every lesson whose
  tests fail. A lesson without quick tests is fine. **Why**: one command at the
  root runs everything, while each lesson keeps its own process (D-020).
- **`test_heavy_tests_of_every_lesson_pass`**: the same with `-m heavy`; it is
  itself marked `heavy`, so it only runs with `python -m pytest -m heavy`.

## `test_lessons_structure.py`

These tests check the rules every lesson follows (see
[`lessons/README.md`](../lessons/README.md)) and the format of
[`GLOSSARY.md`](../GLOSSARY.md). They only read text files.

On the real files:

- **`test_template_has_every_section`**: the lesson template has the four
  mandatory sections and the four optional ones.
- **`test_template_is_kept_by_git`**: no file of the template is ignored by
  git. **Why**: a `.gitignore` rule once hid it, so it would not have reached
  GitHub (skipped outside a git clone).
- **`test_every_lesson_follows_the_rules`**: every folder of `lessons/` (except
  `_template`) is named `NN-name`, has its `pytest.ini`, and its `README.md` has
  the mandatory sections *Goal*, *Concepts*, *Results* and *Going further*
  (headings inside code blocks or `<!-- comments -->` do not count). Before the first lesson
  exists, it passes with nothing to check.
- **`test_glossary_is_well_formed_and_sorted`**: every entry has a `### Term`
  heading, a definition and a `First used in:` line; terms are in alphabetical
  order, upper and lower case mixed, with no duplicate.

On bad samples made in a temporary folder, to prove the checks catch problems:
a lesson without its *Results* section, a folder named `lesson-two`, a lesson
without `README.md` or without `pytest.ini`, a *Results* heading that only
exists in a code block or a comment, a glossary entry followed by another
heading, a glossary out of order, an entry without definition or
without `First used in:`, a term listed twice. **Why**: a check that never
fails proves nothing; these tests show it fails, and with a message that names
the lesson or the term.

## What is not tested automatically

The success case (`OK: JAX and MJX run on the GPU`) needs a real NVIDIA GPU
with a working CUDA setup, so it is checked by hand by running
`python check_setup.py` on the target machine. Likewise, the installation
guide itself is checked by following it by hand in a new, empty virtual
environment.
