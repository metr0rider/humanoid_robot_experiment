# Feature: Check the pinned versions before freezing the lessons

**Status**: ✅ Done on 2026-12-31 (plan validated by Antoine the same day)
**Priority**: normal
**Milestone**: 3 — Lessons 01 and 02 published — first version
**Requirements covered**: EQ-03 (dependencies known, no known vulnerability at publication), RM-02 (a frozen lesson stays installable; a change is reported), D-011 and D-027 (two dependency files per lesson), D-036 (at milestone 3, only vulnerabilities and broken installs)
**Depends on**: none (`features/verification-jetson.md` and `features/installation-lecons.md` are done)

## Description

Before `v1.0` freezes the lessons, make a new environment with the commands of the sections *Setup*, copied as they are, check that each lesson installs and runs in it, make the lock files of lessons 01 and 02 there (their headers say they still have to be made), and audit them for known vulnerabilities. No version changes unless a vulnerability or a broken install requires it (D-036).

## Goal

A reader who follows *Setup* on the day of `v1.0` gets a working environment, and the versions published have no known vulnerability (EQ-03).

## Impacted files

- `lessons/01-…/requirements-jetson-lock.txt`, `lessons/02-…/requirements-jetson-lock.txt`: made again in the new environment, header updated (date, how it was made).
- `lessons/00-…/requirements-jetson-lock.txt`: made again too if the new environment differs from it (question 3).
- `requirements-jetson.txt` of a lesson, `INSTALL.md`: only if a vulnerability or a broken install requires a new version; the change is reported in the lesson (RM-02).
- This sheet: the commands, the outputs, the audit, the decisions.

No logic to write: the comparison of the two dependency files is already tested (`tests/test_lessons_structure.py`, `features/dependances.md`), and the audit procedure is in `dev.md` ("Security audit").

## Expected behaviour

- The commands of *Setup* (the same in lessons 00, 01 and 02, which say "The same environment as lessons …"), run as they are in a new environment, end with `check_setup.py`: "OK: … Your setup is ready."
- In that environment, the quick and heavy tests of each lesson pass.
- `pip list --format=freeze` of that environment becomes the lock file of lessons 01 and 02; the test comparing the two files of each lesson passes.
- The audit of `dev.md` finds no known vulnerability, or each one gets a decision of Antoine, written here (`dev.md`, step 3).

### Edge cases

- `~/venvs/humanoid` may already exist on the Jetson: `python3 -m venv` on an existing folder keeps its packages, so the environment would not be new (question 1).
- pip may pick newer indirect packages than on 2026-12-17 (seen on 2026-12-31: MarkupSafe 3.0.4 and pyparsing 3.3.3 in the environment of the Jetson, 3.0.3 and 3.3.4 in the lock files): the lock file shows what a reader gets today; a change of an indirect package is noted, not fought (D-036).
- An indirect package that breaks a lesson: pinned in `requirements-jetson.txt` with its reason, as `pyopengl` and `setuptools` are.
- The audit needs the network and `uvx pip-audit`.

## Open questions (Questions ouvertes)

- [x] 1. The new environment: the commands copied as they are use `~/venvs/humanoid`. Does it exist on your Jetson? If so, either you move it away first (for example `mv ~/venvs/humanoid ~/venvs/humanoid.old`), so that the commands run unchanged, or you use another folder and only that word changes. Proposal: move it away, the commands unchanged. **Answer (Antoine, 2026-12-31)**: yes, moved away, the commands unchanged.
- [x] 2. Who runs what: the installs are yours (pip is denied to me). After that, may I run the tests and a training with the Python of this new environment (`~/venvs/humanoid/bin/python`)? Auto mode blocked it for `humanoid-essai`; it needs your explicit agreement. Proposal: yes, for the quick and heavy tests of the three lessons and one training of lesson 01, nothing installed by me. **Answer**: yes.
- [x] 3. Lock files: make again those of lessons 01 and 02 only (as their headers say), or the three, since the three lessons share the same environment? Proposal: the three, from the same `pip list`, so that they stay the same list; the date and the header updated. **Answer**: yes, the three.
- [x] 4. Lesson 01 says that its training, run again with the same seed "on this Jetson and with these versions", gives exactly the same weights. Check it in the new environment (one training, about 2 minutes)? Proposal: yes, it is cheap and proves the sentence with the versions published. **Answer**: yes.
- [x] 5. The audit: you ran it on 2026-12-17 (`dev.md`). Do you run it again here, or may I run `uvx pip-audit` (it sends the list of the packages and their versions to the vulnerability database of PyPI, nothing else)? The delivery `v1.0` runs it once more just before. Proposal: I run it, with your agreement. **Answer**: yes, run by Claude.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | The commands of *Setup*, copied as they are into a new environment, end with `check_setup.py` OK | Run by Antoine; output in Notes | ✅ proven on 2026-12-31 (step 1) |
| 2 | The quick and heavy tests of lessons 00, 01 and 02 pass in that environment | `python -m pytest` and `python -m pytest -m heavy` in each lesson; output in Notes | ✅ proven on 2026-12-31 (step 2) |
| 3 | The lock files are the `pip list --format=freeze` of that environment, with an updated header, and agree with `requirements-jetson.txt` | Compared with the `pip list` (in Notes); `tests/test_lessons_structure.py` passes | ✅ proven on 2026-12-31 (step 3) |
| 4 | Lesson 01 trained in that environment gives the weights of the lesson (according to answer 4) | `pendulum.py train` then comparison of the weights; in Notes | ✅ proven on 2026-12-31 (step 2): the same weights, to the bit |
| 5 | The audit of each lock file finds no known vulnerability, or each one has Antoine's decision (EQ-03) | `dev.md`, "Security audit", output and `pip-audit` version in Notes | ✅ proven on 2026-12-31 (step 4): one vulnerability, `CVE-2026-137940` of pillow 13.0.0, risk accepted by Antoine |
| 6 | Any change of a version is reported in its lesson (RM-02) and in `INSTALL.md` if it is there | Review of the diff; nothing to do if no version changes | ✅ proven on 2026-12-31: no version of `requirements-jetson.txt` changed; the lock files (step 3) reported in lesson 00 |

Not applicable: EQ-10 and the trainings of lesson 02 (no version changes, measured in `features/verification-jetson.md`); EQ-11 (milestone 4).

## Implementation plan (Plan d'implémentation)

Each step ends with a stop for Antoine's check.

- [x] Step 1 — The new environment, by Antoine: `~/venvs/humanoid` moved away if it exists, then the commands of *Setup* of lesson 00 copied as they are (the same in the three lessons), from the root of the repository, up to `python check_setup.py`; then `pip list --format=freeze`, written to a file outside the repository (criterion 1)
- [x] Step 2 — Tests and training, by Claude with `~/venvs/humanoid/bin/python`: the quick and heavy tests of lessons 00, 01 and 02, and the root quick tests; lesson 01 trained once with its seed, in a copy without `checkpoints/`, its weights compared with `policy.npz` (criteria 2, 4)
- [x] Step 3 — The lock files of the three lessons: the `pip list` of step 1, each with its header updated (date, made in a new environment with the commands of *Setup*); the differences with the old lists noted; the structure test (criterion 3)
- [x] Step 4 — The audit of `dev.md` on the three lock files (`uvx pip-audit`), its output and version noted; a vulnerability, if any, goes to Antoine for a decision, and a version changed is reported in its lesson and in `INSTALL.md` (criteria 5, 6)

## Notes / Decisions
- Step 1 (2026-12-31), by Antoine: `~/venvs/humanoid` moved away, then the commands of *Setup* of lesson 00, as they are, from the root of the repository. `python check_setup.py`: torch 2.15.0+cu132 (built for CUDA 13.2), warp-lang 1.18.0, mujoco 3.17.0, mujoco-warp 3.17.0, numpy 2.5.4, pyopengl 3.1.10; PyTorch, Warp, MuJoCo Warp (64 worlds × 100 steps) and the offscreen rendering OK, "Your setup is ready." `pip list --format=freeze`: 54 packages, kept outside the repository. Against the lock files of 2026-12-17 (the three the same list): one package differs, Pygments 2.21.1 instead of 2.21.0 (an indirect package, of pytest). MarkupSafe 3.0.3 and pyparsing 3.3.4 are those of the lock files: the differences seen on 2026-12-31 came from the older environment `warp_torch`, not from what pip installs today.
- Step 2 (2026-12-31), with `~/venvs/humanoid/bin/python`, in a new copy of the repository without `checkpoints/` (rsync, as in `verification-jetson.md`).
  - Tests of each lesson, in its folder: lesson 00, 8 quick and 3 heavy passed; lesson 01, 121 and 17; lesson 02, 412 and 31. Root quick tests: 103 passed and 1 skipped, the check that needs a git clone (the copy has no `.git`); `tests/test_lessons_structure.py` run in the repository with the same Python: 32 passed.
  - Lesson 01, `python pendulum.py train` (seed 1): 105 s; weights equal to `policy.npz` of the lesson, to the bit (largest difference 0.0); `python evaluate.py`: 10/10, 4.01 s, 4.58 s, 0.702; 100/100, 3.74 s, 5.00 s, 0.728, the table of the page. Pygments 2.21.1 changes nothing for the lesson.
- Step 3 (2026-12-31), the lock files: the three `requirements-jetson-lock.txt` are now the same file, the 54 lines of `pip list --format=freeze` of step 1 as pip wrote them, under a new header (date 2026-12-31; the three lessons ask for the same packages; made in a new environment with the commands of *Setup*). Against the old lists: Pygments 2.21.0 → 2.21.1, and `mujoco-warp` one line further down (the order of pip, by normalized name); nothing else. The headers of lessons 01 and 02 no longer say "to be made again". `tests/test_lessons_structure.py` (the two files of each lesson agree): 32 passed. Lesson 00 being published (`v0.1`), its change is reported in its *Changes since the first version* (RM-02); lessons 01 and 02 are not published yet.
- Step 4 (2026-12-31), the audit of `dev.md` ("Security audit"), by Claude: `pip-audit` 2.10.1 (`uvx pip-audit --version`), on each of the three lock files (54 packages, `+cu132` removed by `sed`, `--strict --disable-pip --no-deps`), no package skipped. The same result for the three: **1 known vulnerability**, `pillow 13.0.0`, `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`), **no fixed version**. What it is: the integer divide and modulo of `ImageMath` overflow on `INT32_MIN` divided by `-1`, which crashes the program (SIGFPE); the dangerous image is a crafted 32-bit TIFF. The tutorial's use: Pillow builds GIFs from frames drawn by MuJoCo (`07_render_gif.py`, `make_gif.py` of lessons 01 and 02), and the tests open GIFs and PNGs they wrote themselves; no `ImageMath`, no image from outside (searched in every `.py` of the repository). With no fixed version, `dev.md` asks for Antoine's decision.
  - **Decision of Antoine, 2026-12-31: risk accepted** for `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`), pillow 13.0.0 kept. Reason: no fixed version exists, and the tutorial never uses `ImageMath` nor opens an image from outside, so a reader who follows the lessons cannot meet the crash. The audit of the delivery `v1.0` runs again just before: if a fixed version exists then, it is taken, following step 3 of the audit in `dev.md`.
  - Raw output of the audit (run again the same day for this sheet, the same result; the lines of uv downloading `pip-audit` left out):

    ```text
    == lessons/00-mujoco-warp-pytorch-basics/requirements-jetson-lock.txt (54 packages)
    WARNING:pip_audit._cli:--no-deps is supported, but users are encouraged to fully hash their pinned dependencies
    WARNING:pip_audit._cli:Consider using a tool like `pip-compile`: https://pip-tools.readthedocs.io/en/latest/#using-hashes
    Found 1 known vulnerability in 1 package
    Name   Version ID              Fix Versions
    ------ ------- --------------- ------------
    pillow 13.0.0  CVE-2026-137940
    == lessons/01-reinforcement-learning-pendulum/requirements-jetson-lock.txt (54 packages)
    WARNING:pip_audit._cli:--no-deps is supported, but users are encouraged to fully hash their pinned dependencies
    WARNING:pip_audit._cli:Consider using a tool like `pip-compile`: https://pip-tools.readthedocs.io/en/latest/#using-hashes
    Found 1 known vulnerability in 1 package
    Name   Version ID              Fix Versions
    ------ ------- --------------- ------------
    pillow 13.0.0  CVE-2026-137940
    == lessons/02-biped-walking/requirements-jetson-lock.txt (54 packages)
    WARNING:pip_audit._cli:--no-deps is supported, but users are encouraged to fully hash their pinned dependencies
    WARNING:pip_audit._cli:Consider using a tool like `pip-compile`: https://pip-tools.readthedocs.io/en/latest/#using-hashes
    Found 1 known vulnerability in 1 package
    Name   Version ID              Fix Versions
    ------ ------- --------------- ------------
    pillow 13.0.0  CVE-2026-137940
    ```
- Validation (2026-12-31): ruff and the 104 quick tests passed with `~/venvs/humanoid`; the three lock files equal to the `pip list` of the environment, unchanged since step 1; independent review (`kit:critique`), nothing blocking. Its points and Antoine's answers:
  1. The accepted risk was written in this sheet only, against the letter of EQ-03: now decision D-054 in `architecture.md`. Antoine: the acceptance covers the publication of `v1.0` too, if no fixed version exists by then.
  2. Readers were told nothing: at the delivery `v1.0`, the advisory is read itself (the review had no network, and only the summary of `pip-audit` was read here), and if no fixed version exists, one sentence in `INSTALL.md` says why the tutorial is not affected (backlog, line of `v1.0`).
  3. A lock file of a published lesson changed for Pygments, which is neither a bug nor a security update. RM-02 freezes the lessons only from `v1.0` on, so lesson 00 was not frozen yet; Antoine's wording for such a change, from now on: "missing or additional information", written in RM-02 (`cadrage.md`, revised), `rules.md` and `lessons/README.md`; the change note of lesson 00 says "additional information". The same reading corrects question 5 of `verification-jetson.md`, which said lesson 00 was frozen since `v0.1`.
  4. The raw output of the audit and the number of packages were missing: added above.
  - Checked in addition: no installed package of `~/venvs/humanoid` other than Pillow itself uses `ImageMath` (matplotlib included).

