# Feature: Check the pinned versions before freezing the lessons

**Status**: 🔵 To do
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

- [ ] 1. The new environment: the commands copied as they are use `~/venvs/humanoid`. Does it exist on your Jetson? If so, either you move it away first (for example `mv ~/venvs/humanoid ~/venvs/humanoid.old`), so that the commands run unchanged, or you use another folder and only that word changes. Proposal: move it away, the commands unchanged.
- [ ] 2. Who runs what: the installs are yours (pip is denied to me). After that, may I run the tests and a training with the Python of this new environment (`~/venvs/humanoid/bin/python`)? Auto mode blocked it for `humanoid-essai`; it needs your explicit agreement. Proposal: yes, for the quick and heavy tests of the three lessons and one training of lesson 01, nothing installed by me.
- [ ] 3. Lock files: make again those of lessons 01 and 02 only (as their headers say), or the three, since the three lessons share the same environment? Proposal: the three, from the same `pip list`, so that they stay the same list; the date and the header updated.
- [ ] 4. Lesson 01 says that its training, run again with the same seed "on this Jetson and with these versions", gives exactly the same weights. Check it in the new environment (one training, about 2 minutes)? Proposal: yes, it is cheap and proves the sentence with the versions published.
- [ ] 5. The audit: you ran it on 2026-12-17 (`dev.md`). Do you run it again here, or may I run `uvx pip-audit` (it sends the list of the packages and their versions to the vulnerability database of PyPI, nothing else)? The delivery `v1.0` runs it once more just before. Proposal: I run it, with your agreement.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | The commands of *Setup*, copied as they are into a new environment, end with `check_setup.py` OK | Run by Antoine; output in Notes | ⬜ to prove |
| 2 | The quick and heavy tests of lessons 00, 01 and 02 pass in that environment | `python -m pytest` and `python -m pytest -m heavy` in each lesson; output in Notes | ⬜ to prove |
| 3 | The lock files are the `pip list --format=freeze` of that environment, with an updated header, and agree with `requirements-jetson.txt` | Compared with the `pip list` (in Notes); `tests/test_lessons_structure.py` passes | ⬜ to prove |
| 4 | Lesson 01 trained in that environment gives the weights of the lesson (according to answer 4) | `pendulum.py train` then comparison of the weights; in Notes | ⬜ to prove |
| 5 | The audit of each lock file finds no known vulnerability, or each one has Antoine's decision (EQ-03) | `dev.md`, "Security audit", output and `pip-audit` version in Notes | ⬜ to prove |
| 6 | Any change of a version is reported in its lesson (RM-02) and in `INSTALL.md` if it is there | Review of the diff; nothing to do if no version changes | ⬜ to prove |

Not applicable: EQ-10 and the trainings of lesson 02 (no version changes, measured in `features/verification-jetson.md`); EQ-11 (milestone 4).

## Implementation plan (Plan d'implémentation)

<To propose once the questions are answered.>

## Notes / Decisions

