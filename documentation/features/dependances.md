# Feature: Dependency files per lesson and security audit

**Status**: ✅ Done on 2026-12-17
**Priority**: normal
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: EQ-03 (versions known, no known vulnerability at publication), RM-02 (a security update is an accepted change to a lesson); decision D-011
**Depends on**: install guide, lesson 00 (both done)

## Description

Each lesson lists the exact package versions it was run with, one file per platform (D-011), and these versions have no known vulnerability when a version of the tutorial is published (EQ-03). Most of the files exist; what is missing is the proof that they are complete, and an audit that can be run again before each version.

## Goal

- A hands-on reader who installs a lesson gets the versions that were tested, without a package known to be vulnerable.
- Antoine can run the audit again before each published version with one documented procedure.

## State observed (2026-12-17)

**What exists**
- `lessons/00-mujoco-warp-pytorch-basics/requirements-jetson.txt`: 9 packages pinned with `==`.
- `INSTALL.md` section 5: the same versions for the common packages, plus `setuptools==84.2.1` (security).
- `jax-examples/requirements-jetson.txt`: not maintained, outside EQ-03 (D-026).
- `requirements-x86.txt`: postponed with x86 compatibility (D-018).

**What is missing**
1. **The lesson file does not pin `setuptools`.** torch brings setuptools 78.1.0 from PyTorch's index, which has known vulnerabilities. Section 5 of the guide replaces it; the header of the lesson file ("install torch first, then the rest") does not.
2. **A venv of the Jetson shows it.** `~/venvs/humanoid` was created again on 2026-12-16 at 19:06, after the clean audit noted in `install-guide.md`, and holds setuptools 78.1.0. So does `lesson00_fresh`. `warp_torch` has 84.2.1. Cause (Antoine, 2026-12-17): an older command was used for section 5, from before the pin. The guide itself is right.
3. **Only direct packages are pinned.** In `humanoid`, 45 of the 54 installed packages are not in the lesson file (Jinja2, fonttools, the NVIDIA CUDA libraries…). pip chooses their versions on the day of the install, so a frozen lesson can get other versions later.
4. **No audit procedure is written down.** The commands used on 2026-12-16 are only in a sheet and in `context.md`, and `pip-audit --path` skips `torch +cu132`.
5. **No test looks at these files.** A lesson without its dependency file, or with a version not pinned, passes the suite.

## Impacted files

- `lessons/00-mujoco-warp-pytorch-basics/requirements-jetson.txt` (security fix, RM-02), and its README if the fix is reported there
- `lessons/README.md`, `lessons/_template/`: what the dependency file must contain
- `tests/test_lessons_structure.py` (or a new test file), `tests/README.md`
- `documentation/dev.md`: audit procedure
- `INSTALL.md`: only if the answers change the install commands

## Expected behaviour

- Every lesson has a `requirements-jetson.txt` whose packages are all pinned with `==`, with no version known to be vulnerable when the tutorial is published.
- The audit covers every installed package, torch included, with the same steps each time, and its result is written down with the date.

### Edge cases

- A lesson folder without `requirements-jetson.txt`, or with a package that is not pinned: the test names the lesson and the line.
- A vulnerability with no fixed version, or whose fix breaks the lesson: written down with Antoine's decision, as for the install guide.
- A vulnerability found after a lesson is frozen: security update allowed by RM-02, reported in the lesson.
- The audit needs the network: it is run by hand, never by the quick tests.

## Open questions (Questions ouvertes)

- [x] 1. `~/venvs/humanoid` → **an older install command was used**, from before `setuptools` was pinned. The guide has no defect; the venv is to be updated.
- [x] 2. Lesson 00 → **can be changed for this**: `setuptools==84.2.1` is added as a security fix (RM-02), and reported in the lesson.
- [x] 3. Indirect packages → **both files**: the short file of direct packages, and the full list of the tested environment in `requirements-jetson-lock.txt`.
- [x] 4. Audit → **a documented procedure**, run by hand, no script.
- [x] 5. When → **before every public version**. Claude had also recommended it at every version change of a package; Antoine's answer names only public versions.

Answers: Antoine, 2026-12-17.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | Lesson 00's `requirements-jetson.txt` pins `setuptools==84.2.1` and says why; the lesson reports the fix (RM-02) | Review; tests of the lesson still pass | ✅ proven on 2026-12-17 (step 2) |
| 2 | Lesson 00 has a `requirements-jetson-lock.txt`: every package of the tested environment with its exact version, and a header saying what it is for and how it was made | Compared with `pip list` of the environment it comes from | ✅ proven on 2026-12-17 (54 packages of `humanoid_v01`, step 4; environment deleted since, see the validation) |
| 3 | A lesson without one of the two files is reported with its name | `test_a_lesson_without_dependency_files_is_reported` (sample) | ✅ proven on 2026-12-17 |
| 4 | A package not pinned with `==` is reported with the lesson, the file and the line | `test_a_package_not_pinned_is_reported` (sample) | ✅ proven on 2026-12-17 |
| 5 | A direct package missing from the lock file, or with another version there, is reported (`+cu132` is ignored) | `test_the_two_dependency_files_must_agree` (sample) | ✅ proven on 2026-12-17 |
| 6 | A lesson that uses torch without pinning `setuptools` is reported | `test_torch_without_setuptools_is_reported` (sample) | ✅ proven on 2026-12-17 |
| 7 | The real lessons pass these checks | `test_every_lesson_has_correct_dependency_files`, + sabotage of the real files, then restored | ✅ proven on 2026-12-17 (`76 passed`; five sabotages caught, files restored) |
| 8 | `documentation/dev.md` gives the audit procedure: the commands, when to run it, what to do with a vulnerability (with or without a fixed version), where to write the result | Antoine follows it word for word | ✅ proven on 2026-12-17 (corrected audit command run by Antoine as written; the part on a vulnerability found is reviewed only) |
| 9 | The audit covers every package of the lock file, torch included, and finds no known vulnerability, or each one is listed here with Antoine's decision (EQ-03) | Audit run by Antoine; output in Notes, with no package skipped | ✅ proven on 2026-12-17 (54 packages, none skipped: `No known vulnerabilities found`) |
| 10 | A new environment installed with the guide, then the lesson file, holds `setuptools 84.2.1`; `check_setup.py`, the quick tests and the heavy tests pass | Run by Antoine in a new venv; output in Notes | ✅ proven on 2026-12-17 by Antoine (`humanoid_v01`, steps 3 and 4) |
| 11 | `lessons/README.md` and the lesson template explain the two files; `tests/README.md` explains the new tests; the test counts are right | Review; `python -m pytest` output compared with the docs | ✅ proven on 2026-12-17 (`80 passed, 1 deselected` in the output and in both pages) |

Not concerned: EQ-01, EQ-04 to EQ-10, EQ-12, EQ-13 (no environment function, experiment, script or image). EQ-11: the x86 file stays postponed (D-018). EQ-02: no secret, checked on the diff.

Left out: a test that compares the versions of `INSTALL.md` with those of the lessons. A frozen lesson may keep older versions than the guide.

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Tests first: dependency checks in `tests/test_lessons_structure.py` with samples (criteria 3 to 7). On the real lesson they fail: no lock file, no `setuptools`
- [x] Step 2 — Lesson 00: pin `setuptools` with its reason, report the fix in the lesson (criterion 1)
- [x] Step 3 — Antoine creates a new venv with the guide and the lesson file, and runs the check and the tests (criterion 10)
- [x] Step 4 — Lock file of lesson 00 made from that venv; the tests of step 1 pass; sabotage (criteria 2, 7)
- [x] Step 5 — Audit procedure in `documentation/dev.md`, followed by Antoine on the lock file (criteria 8, 9)
- [x] Step 6 — `lessons/README.md`, template, `tests/README.md`, test counts; decision on the two files in `architecture.md` (extends D-011) (criterion 11)
- [x] Step 7 — `/kit:validate`

## Notes / Decisions

### Step 1 — Tests first (2026-12-17)

`tests/test_lessons_structure.py` has `read_pins` and `dependency_problems`, one test on the real lessons and 8 on samples. Package names are compared as pip does (`PyOpenGL` = `pyopengl`), comments are ignored, and an index option such as `--extra-index-url` in a file is reported, since it is not a pinned package.

Root suite: `1 failed, 75 passed, 1 deselected`. The one failure is the expected one, on lesson 00: `requirements-jetson-lock.txt is missing`, and `requirements-jetson.txt has torch but does not pin setuptools`.

### Step 2 — Lesson 00 (2026-12-17)

`setuptools==84.2.1` is pinned with its reason in a comment. The lesson reports it at the end of *Results*, under "Changes since the first version"; later fixes go there too. Nothing else changes in the lesson. The real-lesson test now reports only the missing lock file.

### Steps 3 and 4 — New environment and lock file (2026-12-17)

Antoine created `~/venvs/humanoid_v01` with the commands of the guide, then the lesson file. It was made from the working folder, not from a clone, because the fix was not pushed yet. Results:
- quick tests: `1 failed, 75 passed, 1 deselected`, the one failure being the lock file, not written yet; heavy: `1 passed, 76 deselected`;
- read afterwards by Claude: `setuptools 84.2.1`, `torch 2.15.0+cu132`, 54 packages, the same as in the repaired `humanoid`; `check_setup.py` gives `OK`.

`requirements-jetson-lock.txt` is the `pip list --format=freeze` of that environment, with a header. Suite: `76 passed, 1 deselected`.

Sabotage of the real files, one at a time, each reported: `setuptools` removed, another `numpy` version in the lock file, `pillow>=13`, `warp-lang` removed from the lock file, lock file deleted. Files restored (`cmp` identical).

`pip check` prints `nvidia-cusparselt-cu13 0.8.1 is not supported on this platform`. This package comes from PyTorch's index as a dependency of torch. It is the only line, and the check and all the tests pass, so it is noted and left as is.

### Step 5 — Audit (2026-12-17)

The procedure is in `documentation/dev.md`, section "Security audit". Antoine ran its first command on the lock file of lesson 00, with pip-audit 2.10.1:

```
== lessons/00-mujoco-warp-pytorch-basics/requirements-jetson-lock.txt
WARNING:pip_audit._cli:--no-deps is supported, but users are encouraged to fully hash their pinned dependencies
WARNING:pip_audit._cli:Consider using a tool like `pip-compile`: https://pip-tools.readthedocs.io/en/latest/#using-hashes
No known vulnerabilities found
```

No table of skipped packages: the 54 packages were all checked, torch 2.15.0 included. The second database (`-s osv`) was not needed. The two warnings about hashes are expected.

### Step 6 — Documentation (2026-12-17)

`lessons/README.md`, the lesson template, `tests/README.md`, `dev.md` and the test counts are updated. Decision D-027 added (two files per lesson, audit before every public version).

### `/kit:validate` (2026-12-17)

My own checks, before the corrections, in `warp_torch`: `76 passed, 1 deselected`, heavy `1 passed`, `check_setup.py` gives `OK`, no secret and no machine path in the diff, `avant_commit` empty.

Critical reviewer (`kit:critique`): two blocking points, four to decide, one minor. Antoine accepted the 7 corrections on 2026-12-17.

| No. | Objection | Answer |
|---|---|---|
| 1 | ❌ Security, medium: the second audit command (`-s osv`) answers "no known vulnerabilities" for a package it does not know, and would only look at the last lesson | **Fixed**: command removed. The first one has `--strict` (an unknown package stops the audit with its name) and one temporary file per lesson. Confirmed in the code of pip-audit 2.10.1 (`_service/osv.py`, `_cli.py`). The loop was tried with two lessons and a fake `uvx`: each list is read |
| 2 | ❌ Criterion 8 was marked as proven, but only the first command had been followed | **Fixed**: Antoine ran the corrected command on 2026-12-17. Step 3 of the procedure (a vulnerability is found) is reviewed only, since there is none to handle |
| 3 | The test accepted `setuptools==78.1.0`, which is vulnerable | **Fixed**: 84.1.0 or later is required, with a sample |
| 4 | The test accepted a lock file copied from the short file, a package listed twice, and empty files | **Fixed**: the three are reported, with samples |
| 5 | `humanoid_v01` no longer exists, so criterion 2 cannot be checked again | **Noted**: deleted by Antoine to free space. At step 4, the lock file was made from its `pip list`; the saved list is identical to the lock file |
| 6 | Nothing recalled the audit at the time of publishing | **Fixed**: in the delivery lines of `rules.md` and `cadrage.md` |
| 7 | The procedure kept the header of the lock file, with its old date | **Fixed**: the date is to be updated |

Sabotage of the real files: `setuptools==78.1.0`, and a lock file copied from the short one, both reported; files restored (`cmp`). Suite: `80 passed, 1 deselected`.

Audit after the corrections, run by Antoine with the command of `dev.md` (`--strict`): the two expected warnings about hashes, then `No known vulnerabilities found`. With `--strict`, this means that PyPI knows the 54 packages.
