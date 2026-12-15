# Feature: Lessons structure and glossary

**Status**: ✅ Done (2026-12-15)
**Priority**: high
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: RM-01 (same structure for every lesson), RM-06 (glossary), EQ-01 (tests in each lesson); decisions D-009 (one standalone folder per lesson), D-011 (dependency files per lesson), D-012 (tests in `lessons/NN/tests/`, quick and heavy)
**Depends on**: none. Lesson 00 (next backlog task) depends on this sheet.

## Description

Create the empty frame that every lesson will fill: the `lessons/` folder, the agreed layout of a lesson folder, a template of the lesson text with the mandatory sections of RM-01, the root `GLOSSARY.md`, and the test settings that let each lesson keep its own `tests/` folder. No lesson content is written here: lesson 00 is the next task.

## Goal

Lesson 00, then 01 and 02, start from the same frame instead of each inventing its own. The rules RM-01 (mandatory sections) and RM-06 (glossary) are checked automatically, so a lesson that forgets a section or a glossary format is caught before it is published.

## State observed (2026-12-15)

- `lessons/` and `GLOSSARY.md` do not exist. `architecture.md` already describes the target structure (D-009): `lessons/00-mujoco-jax-basics/`, `01-reinforcement-learning/`, `02-biped-walking/`, each with `README.md` (the lesson), code, models, `requirements-*.txt`, `tests/`.
- `scripts/` and `models/` stay where they are: lesson 00 moves them (D-013).
- No pytest configuration file: tests run with `python -m pytest tests/`.
- **Pitfall found**: two lessons with a test file of the same name (for example `lessons/00-…/tests/test_env.py` and `lessons/01-…/tests/test_env.py`) make pytest stop with a collection error in its default mode. With `--import-mode=importlib`, both run (checked in a scratch folder: `1 error` versus `2 passed`). So the project needs a pytest configuration before the first lesson has tests.

## Impacted files

- `lessons/README.md` (new): what a lesson folder contains, naming, how to run a lesson's tests
- `lessons/_template/README.md` (new, question 1): the lesson text template with the RM-01 sections
- `GLOSSARY.md` (new)
- `pytest.ini` or `pyproject.toml` (new, question 3): `--import-mode=importlib`, test paths, `heavy` marker
- `tests/test_lessons_structure.py` (new): RM-01 and glossary checks; `tests/README.md`
- `documentation/architecture.md` (current structure), `documentation/dev.md` (test command), `README.md` (question 5)

## Expected behaviour

1. `lessons/README.md` explains, for a reader and for the author, the layout of a lesson folder and its rules: standalone (D-009), frozen once published (RM-02), its own exact dependencies (D-011), its own tests, results only from real runs (RM-08).
2. The lesson template lists the mandatory sections (*Goal*, *Concepts*, *Results*, *Going further*) and the optional ones (*The robot*, *The environment*, *Training*, *What went wrong*), each with one line saying what goes in it.
3. `GLOSSARY.md` has a fixed entry format and is sorted alphabetically.
4. `python -m pytest` from the root runs the root tests and the tests of every lesson, even when two lessons have test files with the same name.
5. Heavy tests (MJX compilation, short training) are marked `heavy` and are skipped by default; `-m heavy` runs them (D-012).
6. An automatic test fails if a lesson's `README.md` misses a mandatory section, or if the glossary is not sorted or has a malformed entry.

### Edge cases

- No lesson yet (`lessons/` only has the template): the structure test passes, with nothing to check, and still checks the template itself.
- A lesson folder whose name does not follow `NN-name`: reported by the test.
- Two lessons with test files of the same name: both collected (pitfall above).
- A glossary term that differs only by case (`JAX` / `jax`): sorting is case-insensitive.

## Open questions (Questions ouvertes)

- [x] 1. A `lessons/_template/README.md` to copy, checked by the test like a real lesson.
- [x] 2. One `### Term` heading per glossary entry (link anchor), a one or two sentence definition for a beginner, then `First used in: …`.
- [x] 3. The glossary is seeded now with the terms already used in the README and `INSTALL.md` (about ten); lesson 00 adds its own.
- [x] 4. pytest configuration in a `pytest.ini`.
- [x] 5. No "Steps" subsection; one line under "Project documentation" pointing to `lessons/README.md` and `GLOSSARY.md`. The table of contents of lessons comes with the README task (EF-01).

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof | Status |
|---|---|---|---|
| 1 | `lessons/README.md` describes the layout and rules of a lesson folder (D-009, RM-02, D-011, RM-08, tests) | Review | ✅ 2026-12-15: reviewed (folder layout, D-009, RM-02, D-011, RM-04/RM-08, tests) |
| 2 | The template has the 4 mandatory sections and the 4 optional ones of RM-01, each with what goes in it, and is not ignored by git | Automatic tests `test_template_has_every_section` and `test_template_is_kept_by_git` | ✅ proven on 2026-12-15 (`test_template_has_every_section`; renaming `## Results` makes it fail) |
| 3 | A lesson `README.md` missing a mandatory section, or a lesson folder not named `NN-name`, makes the structure test fail with the lesson and the section named | Automatic test on a temporary bad lesson (pytest `tmp_path`) | ✅ proven on 2026-12-15 (missing section, bad name, missing README) |
| 4 | `GLOSSARY.md` exists, follows the agreed format and is sorted (case-insensitive); an unsorted or malformed glossary makes the test fail | Automatic tests on the real file and on bad samples | ✅ proven on 2026-12-15 (11 entries; unsorted, malformed and duplicate samples fail) |
| 5 | From the root, `python -m pytest` runs the root tests, then each lesson's tests in its own process; two lessons with a module and a test file of the same name each test their own code (D-020) | `test_each_lesson_tests_its_own_code`, `test_root_settings_collect_only_the_root_tests`, `test_quick_tests_of_every_lesson_pass`; full suite passes | ✅ proven on 2026-12-15 (51 passed, 1 deselected; fails without `pythonpath = .`; a failing test in a temporary lesson makes the root run fail) |
| 6 | Tests marked `heavy` are skipped by default and run with `-m heavy` | Same temporary-tree test | ✅ proven on 2026-12-15 (lesson: `1 passed, 1 deselected` both ways; root `-m heavy`: `1 passed, 51 deselected`) |
| 7 | `architecture.md`, `dev.md`, `tests/README.md` and the README are up to date | Review | ✅ 2026-12-15 (also `INSTALL.md` and `tests/README.md`; relative links checked) |

Requirements not applicable to this sheet: EQ-02 (no secret), EQ-13 (no image), EQ-03 (no new dependency: pytest is already installed by `INSTALL.md`).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — `pytest.ini`: `testpaths = tests lessons`, `--import-mode=importlib`, `heavy` marker skipped by default (`-m "not heavy"` in `addopts`; `-m heavy` overrides it). Test `tests/test_pytest_config.py`: runs pytest in a temporary tree with this configuration, two lessons with a test file of the same name, and a `heavy` test (criteria 5, 6).
- [x] Step 2 — `lessons/README.md` (layout and rules of a lesson folder) and `lessons/_template/README.md` (RM-01 sections, one line each on what goes in it) (criteria 1, 2).
- [x] Step 3 — `GLOSSARY.md`, seeded with about ten terms from the README and `INSTALL.md` (criterion 4).
- [x] Step 4 — `tests/test_lessons_structure.py`: every lesson folder named `NN-name` and its `README.md` with the mandatory sections, the template checked too; glossary format and case-insensitive order; failing cases on temporary bad samples (criteria 2, 3, 4). Explain the new tests in `tests/README.md`; run the full suite.
- [x] Step 5 — `architecture.md` (current structure), `dev.md` (test command, `-m heavy`), README line under "Project documentation" (criterion 7).

## Notes / Decisions

- No lesson exists yet, so the lesson test first appeared as "skipped" (pytest skips a parametrized test with no case). `INSTALL.md` expects a summary line ending with `passed`, so the check is one test that loops over all lessons: it passes with nothing to check, and names every faulty lesson.
- `pytest.ini` puts `-m "not heavy"` in `addopts`; a `-m heavy` given on the command line comes later and wins (checked by `test_heavy_tests_run_only_when_asked`).
- Test command in `INSTALL.md`, `README.md`, `dev.md` and `tests/README.md` is now `python -m pytest` (it also runs the lessons' quick tests).
- Antoine's idea on 2026-12-15, a lessons index (a few lines per lesson on what it does, with a link), is in the backlog next to the README task.
- Reviewed with Antoine on 2026-12-15: the RM-01 sections are kept as they are. Jetson-specific items are now marked: *(Jetson only)* in the glossary (JetPack), CUDA's origin on a Jetson versus a PC, and `requirements-jetson.txt` described as the versions tested on the Jetson.
- `/kit:validate` (2026-12-15), critical reviewer, all fixed at Antoine's request:
  - ❌ `lessons/_template/` was ignored by git (the `.gitignore` rule `_template/` meant for the kit clone at the root): the rule is now `/_template/`, and `test_template_is_kept_by_git` checks it.
  - ⚠️ With one pytest run for all lessons, two lessons with an `env.py` each made the second lesson's tests import the first one's (reproduced: `1 failed`). Decision D-020: each lesson is tested in its own pytest process with its own `pytest.ini` (`pythonpath = .`), started by `tests/test_lessons_run.py`; the root `pytest.ini` now only collects `tests/`, and `--import-mode=importlib` is no longer needed.
  - Minor: a custom `-m` replaces the default heavy exclusion (explained in `tests/README.md`); headings inside code blocks or comments no longer count as sections, and a glossary entry ends at the next heading (tests added); "Virtual environment" first used in `README.md`; glossary link example fixed; the expected test summary now explains `deselected`.
