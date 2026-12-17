# Feature: Code checks before each commit (ruff and quick tests)

**Status**: ✅ Done on 2026-12-17 (plan approved by Antoine the same day); criterion 8 waits for the closing commit
**Priority**: normal
**Milestone**: 1 — Foundations + lesson 00 (last task)
**Requirements covered**: EQ-01 (quick tests before each commit); "pytest and ruff" in *Testing a milestone* (`cadrage.md`); decisions D-012, D-024
**Depends on**: lessons structure, lesson 00 (done)

## Description

Ruff reads the Python code without running it and reports common mistakes: unused import, undefined name, invalid comparison… This task adds it to the project with its settings, and makes ruff and the quick tests run before each commit.

## Goal

- A mistake is seen before it reaches GitHub, without having to remember to run the checks.
- The code of the lessons stays clean for beginners who read it.

## State observed (2026-12-17)

- The quick tests exist and pass: `80 passed` in about 15 s, on the Jetson (D-024).
- Ruff has no settings file. No result is known yet on the current code (before step 1).
- `documentation/capteurs.json`: `py_compile` after a change, and an empty `avant_commit`. Only a person edits this file.
- **The `avant_commit` checks do not cover Antoine's commits.** In the kit (`hooks/capteurs.ts`), they are triggered by a tool call of the assistant that contains `git commit`. In this project the assistant never commits; Antoine does, in a terminal or with `!`. Filling in `avant_commit` alone would therefore protect almost nothing. They are still useful: `/kit:validate` runs them.
- What does run at each commit, for everyone, is a git hook. `.githooks/` already has `commit-msg`, also edited by hand only. At the start of a session, the kit reported that the hooks of this clone were not enabled.
- The tests need the environment of the tutorial: with the Python of the system, they cannot run. No machine path may be written in a versioned file (`rules.md`).
- Python code: `check_setup.py`, `lessons/`, `tests/` (maintained); `scripts/train_biped.py` (JAX, to be ported in milestone 2); `jax-examples/` (not maintained, D-026); `documentation/features/choix-pile/` (measurement scripts, kept as a record).
- Line length: 7 lines over 120 characters in the maintained code, 3 of them in lesson 00.

## Impacted files

- `ruff.toml` (new): which rules, which folders
- `documentation/capteurs.json` and `.githooks/pre-commit`: **edited by Antoine**, from a text prepared by the assistant
- `documentation/dev.md`, `documentation/outillage.md`, `documentation/context.md`
- The Python files where ruff finds a mistake

## Expected behaviour

- One command checks all the maintained code and ends without any error.
- A commit with a mistake seen by ruff, or with a failing test, is refused with a message saying what to fix.

### Edge cases

- No virtual environment is active: the commit is refused with a clear message, not with a long Python error.
- Ruff reports something in lesson 00, which is final: a real mistake is fixed and reported in the lesson (RM-02); a matter of style is not a reason to change it.
- A commit that only changes text also goes through the checks (about 15 s).
- A new version of ruff adds rules: the version is fixed, so the result does not change by itself.

## Open questions (Questions ouvertes)

- [x] 1. Where the checks run → **both**: a git hook `.githooks/pre-commit` for every commit, and `avant_commit` in `capteurs.json` for `/kit:validate`. Antoine creates both from a prepared text.
- [x] 2. What runs → **ruff and the quick tests** (about 15 s, environment activated; otherwise a clear refusal).
- [x] 3. How ruff is run → **`uvx ruff@<fixed version>`**, outside the environment of the tutorial, so the lock file of the lesson does not change. Completed at validation, at Antoine's request: **or a `ruff` installed with pip**, so that uv is not required to commit.
- [x] 4. Rules → **mistakes only**: no automatic formatting, no line length.
- [x] 5. Folders → `check_setup.py`, `lessons/`, `tests/` and `scripts/`; `jax-examples/` and `documentation/` are left out.

Answers: Antoine, 2026-12-17 ("ok pour tes recommandations"). A real mistake found in lesson 00 is shown to Antoine before it is fixed.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | `ruff.toml` gives the rules (mistakes only) and the folders left out, with the reason in a comment, and requires the fixed version of ruff | Review; ruff refuses to run with another version | ✅ proven on 2026-12-17 (ruff 0.17.7, another version refused) |
| 2 | `uvx ruff@<version> check` from the root ends with no error on the maintained code | Run; output in Notes | ✅ proven on 2026-12-17 (`All checks passed!`) |
| 3 | Ruff does look at `check_setup.py`, `lessons/`, `tests/` and `scripts/`, and not at `jax-examples/` or `documentation/` | `ruff check --show-files`, compared with the list | ✅ proven on 2026-12-17 (17 Python files, the expected list) |
| 4 | Every mistake found in lesson 00 was shown to Antoine; a fix is reported in the lesson (RM-02) | Notes; lesson tests pass | ✅ proven on 2026-12-17 (nothing found in lesson 00, nothing changed there) |
| 5 | A commit with a mistake seen by ruff is refused, with the file and the line | Tried by Antoine with a prepared sabotage, then restored | ✅ proven on 2026-12-17 (step 5) |
| 6 | A commit with a failing quick test is refused, with the name of the test | Same | ✅ proven on 2026-12-17 (step 5) |
| 7 | Without the environment of the tutorial, the commit is refused with a message that says to activate it, and no Python traceback | Tried on the draft of the hook in a temporary clone | ✅ proven on 2026-12-17 (step 4) |
| 8 | A correct commit passes, and `commit-msg` still checks the format of the message | The closing commit of this task | ⬜ waiting for the closing commit (agreed by Antoine, 2026-12-17): it is ticked in the next commit |
| 9 | `avant_commit` in `capteurs.json` runs the same two checks | File read with the Read tool; the commands run by hand at `/kit:validate` | ✅ proven on 2026-12-17 (file read; ruff and the quick tests run by hand, both pass) |
| 10 | `dev.md` gives the commands, how to enable the hooks in a clone, and what to do when a commit is refused | Review; followed by Antoine in step 5 | ✅ proven on 2026-12-17 (reread; same commands as those Antoine ran in step 5) |

Known limit: the checks read the files of the folder, not only what is staged with `git add`. A new file left out of `git add` goes unnoticed: `dev.md` says to look at `git status` first.

Not concerned: EQ-03 (ruff is not a package of a lesson, its version is fixed), EQ-04, EQ-05, EQ-07 to EQ-13. EQ-06 is criterion 7.

Left out: the same checks on GitHub (continuous integration). Ruff and most quick tests could run there (78 of 80 pass on the Jetson with the GPU hidden), but not the tests of MuJoCo Warp on the GPU; to be reconsidered if several people work on the project (`outillage.md`).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Antoine downloads ruff with `uvx` (version noted); `ruff.toml` written with that version (criteria 1, 3)
- [x] Step 2 — First run on the code as it is: list of the mistakes, sorted into real ones and false alarms; those of lesson 00 shown to Antoine (criterion 4)
- [x] Step 3 — Fixes, or exceptions with their reason; ruff ends without error, quick and heavy tests pass (criterion 2)
- [x] Step 4 — Draft of `pre-commit` and of `capteurs.json`, tried outside the project in a temporary clone: correct commit, mistake, failing test, no environment (criterion 7)
- [x] Step 5 — Antoine creates the two files, enables the hooks, and tries the two sabotages (criteria 5, 6, 9)
- [x] Step 6 — `dev.md`, `outillage.md`, `context.md`, and the decision in `architecture.md` (criterion 10)
- [x] Step 7 — `/kit:validate`, then the closing commit goes through the hook (criterion 8)

## Notes / Decisions

### Steps 1 to 3 — Settings, first run, fix (2026-12-17)

- Antoine downloaded ruff 0.17.7 with `uvx`. `ruff.toml` requires this version; with another one in the file, ruff stops ("Required version … does not match").
- `ruff check --show-files`: the 17 maintained Python files, the same list as `git ls-files` without `documentation/` and `jax-examples/`.
- Proof that ruff sees mistakes, in a temporary folder: unused import (F401), unknown name (F821), `1 is 1` (F632) reported; the same file in `jax-examples/` ignored.
- First run on the project: **one finding**, `scripts/train_biped.py:321`, E731 (a function written `flat = lambda x: …`). Nothing in lesson 00, so nothing to show or change there.
- Fix: written with `def`. `prepare_batch` before and after, run with JAX on the same random data: identical results.
- After the fix: `All checks passed!`, `80 passed, 1 deselected`, heavy `1 passed`.

### Step 7 — Validation (2026-12-17)

Ruff and the quick tests pass. The independent reviewer found nothing blocking and no security problem, but seven points, all corrected:

1. without network, the hook announced mistakes in the code: it now says that ruff could not start;
2. with a missing package, it said that the environment was not active and hid the error: it now shows the last line of the error;
3. the documentation said that the quick tests need a GPU. With the GPU hidden, 78 of 80 pass; above all, they do not check MuJoCo Warp on the GPU, only the heavy tests do;
4. a new file left out of `git add` goes unnoticed: said in `dev.md`;
5. uv was required without being in the requirements. Antoine asked for a way with pip: the hook takes `uvx`, otherwise a `ruff` installed with pip. `ruff.toml` refuses any other version, so both give the same result;
6. the places where the version is written were not all listed: fewer places now, all listed in `dev.md`;
7. "before every commit" was too strong: git does not run `pre-commit` for an automatic merge commit.

The second version of the hook was run in the temporary clone, again without any commit:

| Case | Result |
|---|---|
| Correct code, with `uvx` | exit 0, `80 passed` |
| Correct code, no `uvx`, `ruff` on the path | exit 0, `80 passed` |
| Neither `uvx` nor `ruff` | exit 1, "ruff was not found. Install it with: python -m pip install ruff==0.17.7 (or install uv)" |
| `uvx`, no network, empty cache | exit 1, "ruff could not start" |
| `ruff` of another version than `ruff.toml` | exit 1, "Required version … does not match", "ruff stopped on an error" |
| Unused import | exit 1, "ruff found the mistakes listed above" |
| Environment not active | exit 1, "No module named 'torch'", no traceback |

`pip install ruff` itself was not tried: the `ruff` of the second case is the program downloaded by `uvx`, put on the path without `uvx`.

Antoine then installed this version; the file was read afterwards and is the one that was tried.

**Closed with criterion 8 not proven yet**, as agreed by Antoine: only the closing commit can prove it, and this sheet is part of that commit. A line of the backlog (`tasks.md`, milestone 1) keeps track of it.

### Step 5 — Installed and tried by Antoine (2026-12-17)

Antoine copied the two files of step 4, made the hooks executable and enabled them. Both files were read afterwards: they are the drafts. In a terminal with `warp_torch` active:

- `git hook run pre-commit`: `All checks passed!`, `80 passed, 1 deselected in 13.41s`;
- `import json` added at the end of `check_setup.py`: commit refused, E402 and F401 at line 305, "ruff found the mistakes listed above";
- link to `GLOSARY.md` in `README.md`: commit refused, `test_readme_local_links_exist` failed, "the quick tests failed, see above";
- afterwards, the last commit is still `ddcf44c`, and both files are restored.

### Step 6 — Documentation (2026-12-17)

`dev.md` (section "Checks"), `outillage.md`, `context.md`, `rules.md` and `architecture.md` are updated, with decision D-028.

While writing them, the new `avant_commit` check refused a command of the assistant that made no commit:
- it starts on any command with a line holding "git" then "commit", here the text of the documentation;
- it then failed because this Claude Code session was not started from the active environment: its `python` has no PyTorch. The code was not the cause.

The documentation was written with the file editing tool instead, and the pitfall is noted in `context.md` and `dev.md`.

### Step 4 — Drafts (2026-12-17)

The hook was run directly in a temporary clone, as git runs it, without any commit: the settings of the project forbid `git commit` to the assistant, and Antoine makes the real trial commits in step 5.

| Case | Result |
|---|---|
| Correct code, from the root and from a subfolder | exit 0, `All checks passed!`, `80 passed` |
| Unused import in `01_model.py` | exit 1, F401 with file and line, "ruff found the mistakes listed above" |
| Broken link in `README.md` | exit 1, `test_readme_local_links_exist` named, "the quick tests failed" |
| Environment not active | exit 1, "the environment of the tutorial is not active. Activate it…", no traceback |
| `uvx` missing | exit 1, "uvx was not found" |

This was the first version of the hook; the messages changed in step 7. The hook reads the version of ruff in `ruff.toml`. `capteurs.json` cannot do that: its version must be changed with the one of `ruff.toml` (otherwise ruff stops and says so). Its four commands were tried one by one: all end with 0.

