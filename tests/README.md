# Tests

This folder holds the automatic tests of the project. They are written with
[pytest](https://docs.pytest.org/), the most common test tool in Python.

## Why tests in a tutorial?

A tutorial is only useful if its scripts behave as promised. Each test runs a
piece of the project and checks one precise behaviour. If a later change breaks
that behaviour, the test fails and tells you before a reader does.

## How to run them

From the root of the repository, in the Python environment of the tutorial
(the one of [`INSTALL.md`](../INSTALL.md)):

```bash
python -m pytest
```

This also runs the quick tests of every lesson (`lessons/NN-name/tests/`),
each lesson in its own pytest process. Heavy tests (MuJoCo Warp on the GPU,
short training) are skipped; run them with `python -m pytest -m heavy`. These
settings are in [`pytest.ini`](../pytest.ini). The JAX examples of
[`jax-examples/`](../jax-examples/) are not tested: they are not maintained.

Expected output: a last line such as `85 passed, 2 deselected in 42.07s`, with no `failed` and
no `error`; `deselected` counts the heavy tests, skipped on purpose.

If PyTorch is not installed, the tests of `test_check_setup.py` are
**skipped**, not passed: without PyTorch, `check_setup.py` fails for another
reason ("PyTorch is not installed"), and the tests would succeed without
proving anything.

## `test_check_setup.py`

These tests cover [`check_setup.py`](../check_setup.py), the script that checks
your installation (PyTorch computes on the GPU, Warp sees it, MuJoCo Warp
simulates on it like native MuJoCo and PyTorch reads the result without copy, MuJoCo draws an
image without a window). The script must say clearly what is wrong when the
setup is broken, instead of printing a long Python error that a beginner
cannot read.

The tests do not need a broken machine: they **simulate** a broken setup with
environment variables or a Python option, and run the script in a separate
process, exactly as a reader would type `python check_setup.py`.

All four tests then check the same five things (helper `assert_failed_cleanly`):

1. the exit code is not 0, so another program can tell the check failed;
2. the output contains `FAILED`;
3. the output points to `INSTALL.md` for help;
4. the output does not contain `OK:`, so a broken setup is never reported as
   ready;
5. no Python traceback is printed.

### `test_fails_clearly_without_gpu`

- **What it simulates**: a machine where no GPU can be used, for example
  because the NVIDIA driver is not loaded.
- **How**: an empty `CUDA_VISIBLE_DEVICES` hides every GPU from PyTorch and
  Warp.
- **What it checks**: the five points above, and the message
  `PyTorch does not see any GPU`.
- **Why it exists**: without the check, the lessons would stop later with an
  obscure CUDA error. The message also prints the CUDA version PyTorch was
  built for, which shows at once a PyTorch installed from the wrong index
  (`CPU-only build`).

### `test_fails_clearly_when_packages_are_missing`

- **What it simulates**: a virtual environment that was not activated, so that
  none of the tutorial's packages can be found.
- **How**: `python -S` starts Python without its `site-packages` folder, where
  the packages are installed.
- **What it checks**: the five points above, and the message
  `PyTorch is not installed`.
- **Why it exists**: this is the most common mistake after a new terminal is
  opened. The reader must get one clear line, not an `ImportError`.

### `test_fails_clearly_when_rendering_backend_cannot_load`

- **What it simulates**: a machine where MuJoCo cannot load its drawing
  backend, for example because the EGL library of the driver is missing.
- **How**: `MUJOCO_GL=not-a-backend`, a name MuJoCo does not know. MuJoCo
  loads its backend when it is imported, so it fails right there. An invalid
  name is used on purpose: it fails on every machine, whatever is installed.
- **What it checks**: the five points above, and the message
  `Offscreen rendering failed (MUJOCO_GL=not-a-backend)`.
- **Why it exists**: since the failure happens while importing MuJoCo, it was
  once reported as an "unexpected error". This test makes sure the reader is
  told that rendering is the problem.

### `test_fails_clearly_when_rendering_cannot_draw`

- **What it simulates**: a backend that loads but cannot draw.
- **How**: `MUJOCO_GL=glfw` with `DISPLAY` and `WAYLAND_DISPLAY` empty. GLFW
  draws through a window, so without a display MuJoCo imports fine but fails
  when the check starts drawing.
- **What it checks**: the five points above, and the message
  `Offscreen rendering failed (MUJOCO_GL=glfw)`.
- **Why it exists**: it exercises the rendering check itself, which the
  previous test never reaches.

## `test_install_guide.py`

These tests cover [`INSTALL.md`](../INSTALL.md), the installation guide. They
only read the two text files, so they need neither PyTorch nor a GPU.

**The troubleshooting entries.** When `check_setup.py` fails, it tells the
reader to look at `INSTALL.md`, whose "Troubleshooting" section has one entry
per failure cause. If someone adds or rewords a message in the script without
updating the guide, the reader would land on a guide that does not explain
their error.

- The causes are **read from the code of the script** with Python's `ast`
  module: every `CheckFailed(...)` message, and every message written
  `FAILED: ...` directly. The cause is the start of the message, before its
  details (`(`, `:`, `.` or `,`). Text in comments does not count. Nothing
  has to be listed by hand, so a new message cannot be forgotten.
- **`test_the_causes_are_found_in_the_script`** checks that this reading finds
  at least ten causes, including two known ones. **Why**: if the reading broke
  and found nothing, the next test would check nothing and still pass.
- **`test_failure_cause_has_a_troubleshooting_entry`**, run once per cause,
  checks that the cause appears, between backquotes, in the "Troubleshooting"
  section of `INSTALL.md`. **Why**: every error the reader can see must have
  its explanation and its fix. This was checked by sabotage: a new
  `FAILED` message added to the script without an entry makes it fail and name
  the message.
- **`test_guide_exists_where_the_script_points`** checks that the script
  mentions `INSTALL.md` and that the file exists.

**Where PyTorch comes from.** PyTorch built for CUDA comes from PyTorch's own
package index; everything else comes from PyPI, the usual one.

The `pip install` commands are read from the guide, in code blocks and in
the text; a command continued on the next line with `\` is read as one.

- **`test_torch_comes_from_pytorch_index_only`**: every command that asks for
  torch (`torch`, `torch==…`, `torch>=…`) is exactly
  `pip install --index-url https://download.pytorch.org/whl/cu132 torch==<version>`
  (with `--force-reinstall` in the troubleshooting): that index replaces PyPI
  for this command, and torch is the only package asked for.
- **`test_a_forced_reinstall_of_torch_is_followed_by_section_5`**: the
  troubleshooting command with `--force-reinstall` says to run the command of
  section 5 again. **Why**: `--force-reinstall` also reinstalls torch's
  dependencies from PyTorch's index, among them an old `setuptools` with known
  vulnerabilities, which section 5 replaces by a fixed version.
- **`test_no_command_mixes_two_package_indexes`**: no command of the guide uses
  `--extra-index-url` or `unsafe-best-match` (the text may explain them). **Why**: with two indexes in one
  command, a package of the same name could come from either one, which is a
  known way to slip in a fake package (dependency confusion).
- **`test_the_hint_of_the_script_gives_the_command_of_the_guide`**: the torch
  command that `check_setup.py` suggests when it fails is the one written in
  the guide, same version.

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

## `test_lesson_models.py`

Lesson 01 has its own copy of the motorized pendulum of `models/`, with names in
English and without the end stop. Lesson 02 has its own copy of the biped, with
the solver settings of `jax-examples/biped/train_biped.py` written in the file. These
comparisons are here because a lesson reads nothing outside its own folder.

- **`test_lesson_pendulum_moves_like_the_original`**: the same torques give the
  same movement in both models, to within 1e-9 rad over 2 s. A different mass,
  friction or motor limit would make it fail.
- **`test_lesson_pendulum_has_no_end_stop_and_english_names`**: the pendulum can
  make full turns, its motor is limited to 2 N·m, its parts have their names.
- **`test_lesson_biped_moves_like_the_original`**: the same random commands
  make both bipeds stumble and fall in the same way, to within 1e-9 over 2 s.
- **`test_lesson_biped_has_the_same_joints_motors_and_memory`**: same joints,
  in the same order, same motors, masses and friction, and the same room in
  memory for the contacts.
- **`test_lesson_biped_follows_the_rules_of_the_jax_version`** (heavy): replays
  60 actions recorded with `jax-examples/biped/train_biped.py` in the environment of
  lesson 02: same fall, at the same action, and the same observations and
  rewards at the beginning.

## `test_lesson_ppo.py`

- **`test_the_lessons_share_the_same_ppo`**: lessons 01 and 02 each have a copy
  of `ppo.py`. Apart from the comments, the messages and the size of the
  networks, the code must be the same: a correction made in one copy has to be
  made in the other.

## `test_lesson_commands.py`

These tests only read text files.

- **`test_the_lessons_give_no_command_that_writes_into_their_reference_files`**:
  in the page (`README.md`) and the scripts (`*.py`, whose messages and help
  also give commands) of every lesson from 01 on, no command `python ….py`
  writes into `results/`, `policies/` or `policy.npz`: neither with `--out`,
  nor with `plot.py --log results/…` without `--out`, since `plot.py` draws
  next to the log it reads. Lesson 00 is left out, the exception of
  `rules.md`. Nor does a command use a file outside its lesson (`../…` or
  `/…`, D-009): without `--out`, the scripts write next to the weights they
  read. Each lesson is checked alone, never against another one.
  **Why**: a reader who runs such a command with other versions of matplotlib
  or Pillow would change the pictures of a frozen lesson (found at the
  delivery check of `v1.0`, eight commands in lessons 01 and 02).
- **`test_the_check_reads_the_lessons`**: the lessons are found and their
  pages hold commands, so that the test above does not pass for nothing.
- Bad samples: `--out results/…`, `--out ./results/…`, `--out policies/…`,
  `--out policy.npz`, `--out=…`, `python3`, a command in a message of a
  script, a command cut by `\` over two lines, `plot.py --log results/…`
  alone, weights in `../../documentation/` or at an absolute path, a path
  through `/../`; and good ones: `--out checkpoints/…`, `--weights
  policies/…`, a file of `results/` named in the text.
- **Not checked**: that a command succeeds (it is only read, not run: a
  command that fails is found by running it, in a copy of the lesson without
  `checkpoints/`, each command alone); a command cut between two Python
  strings (`"python plot.py " "--out …"`), which is why the messages of the
  scripts keep each command in one string.

## `test_lesson_results.py`

- **`test_the_tries_kept_for_the_lesson_still_read`**: the settings files of
  three tries of the gallery of behaviours, kept in
  `documentation/features/galerie-comportements/` and written before the code
  had a `mirror` part, still read with `biped.py` of lesson 02, which gives them
  the default mirror settings. **Why**: the lesson points to these tries; it is
  here because a lesson reads nothing outside its own folder.

## `test_lesson_setup.py`

These tests check the section *Setup* of every lesson. They only read text
files.

- **`test_every_lesson_says_how_to_set_up_its_environment`**: each lesson has
  the section; it says "**The same environment as lessons …**", naming the
  lessons whose `requirements-jetson.txt` asks for the same packages at the
  same versions (comments aside, in any order): every earlier one, and later
  ones if it wishes, since an earlier lesson is frozen and is not rewritten when
  a new lesson shares its environment; or "**Its own environment**" when no
  earlier lesson does. Its code installs its own requirements file
  (`pip install -r`), and no other `pip install -r`. Comments `<!-- … -->`
  are left out, and a line `## …` in a code block does not end the section.
  The other commands are not checked: they are copied from `INSTALL.md`.
  **Why**: the sentence says something about other lessons, and becomes false
  silently when a version changes.
- Bad samples, each in a temporary folder: lessons with the same packages that
  say so, the lessons named in any order; a later lesson with the same
  packages, which changes no earlier one; an earlier lesson forgotten; a lesson
  with other versions that says its own; a lesson named with other versions;
  "its own" when an earlier lesson is the same; a lesson without `README.md`; the requirements of another lesson; no `pip install -r`
  of its own; a missing sentence or section; a lesson without its requirements
  file (a message, not a crash); a `## …` inside the code; a command inside a
  comment.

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

- **`test_template_has_every_section`**: the lesson template has the five
  mandatory sections and the five optional ones.
- **`test_template_is_kept_by_git`**: no file of the template is ignored by
  git. **Why**: a `.gitignore` rule once hid it, so it would not have reached
  GitHub (skipped outside a git clone).
- **`test_every_lesson_follows_the_rules`**: every folder of `lessons/` (except
  `_template`) is named `NN-name`, has its `pytest.ini`, and its `README.md` has
  the mandatory sections *Goal*, *Setup*, *Concepts*, *Results* and *Going
  further*, with *Setup* right after *Goal* (headings inside code blocks or `<!-- comments -->` do not count). Before the first lesson
  exists, it passes with nothing to check.
- **`test_every_lesson_has_correct_dependency_files`**: every lesson has its
  `requirements-jetson.txt` (the packages it asks for) and its
  `requirements-jetson-lock.txt` (every package of the tested environment).
  Each line is one package with one exact version, and the two files give the
  same versions. The second one must list more packages than the first, and no
  package twice. A lesson that uses torch must also pin `setuptools`, 84.1.0 or
  later. **Why**:
  without exact versions, the same lesson could install differently next year;
  and torch brings an old `setuptools` with known vulnerabilities.
- **`test_glossary_is_well_formed_and_sorted`**: every entry has a `### Term`
  heading, a definition and a `First used in:` line; terms are in alphabetical
  order, upper and lower case mixed, with no duplicate.

On bad samples made in a temporary folder, to prove the checks catch problems:
a lesson without its *Results* section, a lesson without *Setup* or with
*Setup* away from *Goal*, a folder named `lesson-two`, a lesson
without `README.md` or without `pytest.ini`, a *Results* heading that only
exists in a code block or a comment, a glossary entry followed by another
heading, a glossary out of order, an entry without definition or
without `First used in:`, a term listed twice, a missing dependency file, a
package without an exact version, two dependency files that disagree, a
full list that is only a copy of the short one, an empty file, a package listed
twice, torch without `setuptools` or with a vulnerable one. **Why**: a check that never
fails proves nothing; these tests show it fails, and with a message that names
the lesson or the term.

## `test_readme.py`

These tests check the [`README.md`](../README.md) of the repository, the first
page a reader sees. They only read text files.

On the real README:

- **`test_every_lesson_folder_is_in_the_contents`**: the `## Lessons` table has
  one row for every lesson folder, with a link to the lesson, and the last
  column of each row is *Available*, *In progress* or *Planned*. No lesson is
  listed twice, an existing lesson is not *Planned*, and a lesson without a
  folder is neither *Available* nor linked. **Why**: a lesson missing from this
  table would exist without readers finding it.
- **`test_readme_local_links_exist`**: every link to a file of the repository
  leads to an existing file or folder, and a link such as
  `INSTALL.md#7-troubleshooting` to an existing heading. **Why**: files get
  renamed, and a broken link is the first thing a beginner trips on. Only
  links and images written `[text](target)` and `![text](target)` are seen,
  the only forms the README uses.
- **`test_readme_images_have_alt_text`**: every image has a text that describes
  it, for readers who cannot see it.
- **`test_readme_points_to_the_install_guide_and_the_check`**: the README links
  to `INSTALL.md` and to `check_setup.py`.

On samples made in a temporary folder, to prove the checks catch problems: a
README without the table, a lesson missing from it or listed twice, an
available lesson without its link or without a folder, a planned lesson that
has a link or that exists, an unknown state, a link to a missing file or
heading, an image without alt text. Other samples must be accepted: a correct README, a planned
lesson that has no folder yet, a link written inside code, links to websites.
`test_github_anchors` checks that the address of a heading is computed as
GitHub does.

## What is not tested automatically

The success case (`OK: PyTorch, Warp and MuJoCo Warp run on the GPU`) needs a
real NVIDIA GPU with a working CUDA setup, so it is checked by hand by running
`python check_setup.py` on the target machine. Likewise, the installation
guide itself is checked by following it by hand, word for word, in a new,
empty virtual environment.

Links to websites are not tested either, because that would need the network:
they are clicked by hand before a version is published.
