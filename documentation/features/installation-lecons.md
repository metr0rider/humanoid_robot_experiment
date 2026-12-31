# Feature: Setting up the environment, in each lesson

**Status**: ✅ Done on 2026-12-31 (plan approved by Antoine on 2026-12-30)
**Priority**: normal
**Milestone**: 3 — Lessons 01 and 02 published, first version
**Requirements covered**: RM-01 (structure of a lesson: a new section, revision of the scoping to decide), RM-02 (lesson 00, published in `v0.1`: the change reported in the lesson), RM-04 (the versions to get a result again), EQ-03 (dependencies known; none added), EQ-06 (a clear message when the environment is missing: `check_setup.py`)
**Depends on**: none. `features/lecon-02.md` is done; the delivery `v1.0` comes after this sheet.

## Description

Each lesson gets a short section that says how to set up the environment it runs in: the few commands to install it, and whether it is exactly the same environment as another lesson, so that a reader who already has it knows there is nothing to install. The lesson template, `lessons/README.md` and the structure test follow.

## Goal

Asked by Antoine on 2026-12-28. Today, a reader who opens lesson 01 or 02 reads "Once the [installation](../../INSTALL.md) is done": nothing says that the lesson has its own `requirements-jetson.txt`, which adds Pillow and matplotlib, needed by `make_gif.py` and `plot.py`, and that `INSTALL.md` (step 5) does not install them. Lesson 00 gives its `pip install -r` command only at the end of *Results*. Nothing says either that the three lessons use the same packages at the same versions.

Measured on 2026-12-28: `requirements-jetson.txt` of lessons 00, 01 and 02 differ only in their comments; their lock files are the same apart from their comments.

## Impacted files

- `lessons/00-mujoco-warp-pytorch-basics/README.md`, `lessons/01-reinforcement-learning-pendulum/README.md`, `lessons/02-biped-walking/README.md`: the new section; the sentences that send to `INSTALL.md` ("Once the installation is done", lesson 00's "To get these results again") point to it.
- `lessons/_template/README.md`: the section, with a comment that says what goes in it.
- `lessons/README.md`: the list of the sections.
- `tests/test_lessons_structure.py`: the section known (mandatory or not: question 1); new checks (criteria 3 and 4).
- `documentation/cadrage.md`: RM-01 revised (list of the sections).
- `documentation/architecture.md`: a decision if the section becomes mandatory (D-053, withdrawn on 2026-12-31).
- Not changed: `INSTALL.md` (the full guide, with the explanations and the troubleshooting, stays the reference), the `requirements-*.txt` files, the code of the lessons.

## Expected behaviour

A reader opens any lesson and finds, before the first command, a section that:
- says whether its environment is the same as that of other lessons (named), or its own;
- gives the commands, from the root of the repository: activate the virtual environment of `INSTALL.md`; the first time only, create it and install PyTorch from its own index (the commands of `INSTALL.md`, steps 3 and 4); install the packages of the lesson, `pip install -r lessons/NN-name/requirements-jetson.txt`; check with `python check_setup.py`;
- sends to `INSTALL.md` for the explanations, the troubleshooting and the other machines.

### Edge cases

- A later lesson needs other packages or other versions (lesson 03 adds RSL-RL): the section says "its own environment", and what differs; the test accepts it (sample `test_a_lesson_with_other_versions_says_its_own`). Revised on 2026-12-31: a later lesson with the same packages names the earlier ones, which are frozen and stay as they are (`test_a_later_lesson_with_the_same_packages_changes_no_earlier_one`).
- The commands of the section and those of `INSTALL.md` drift apart (a new version of PyTorch): a test compared them until 2026-12-31; since D-053 was withdrawn, they are compared by hand (criterion 4).
- A sentence "the same as lesson 01" becomes false when a requirements file changes: a test compares the files.
- `INSTALL.md` clones the tag `v0.1`, which has neither lesson 01 nor lesson 02: the section does not give the `git clone` (it would repeat this), and the tag of `INSTALL.md` is moved at the delivery `v1.0` (its own task, in the backlog).
- The assistant cannot run `pip install` (forbidden in this project): an install in a new environment is done by Antoine (question 4).

## Open questions (Questions ouvertes)

- [x] 1. Mandatory section for every lesson (RM-01 revised: five mandatory sections), or a section "if it applies"? Proposed: mandatory, since every lesson runs code in an environment; the structure test then requires it.
- [x] 2. Its name and place. Proposed: **Setup**, right after *Goal*, before *Concepts*: the reader sets it up before the first command. Lesson 00 keeps its "Before you start" paragraph of *Goal* (what to know), and its block "To get these results again" points to *Setup* for the install.
- [x] 3. How much of `INSTALL.md` it repeats. Proposed: the commands only (activate; the first time: create the environment and install PyTorch; the packages of the lesson; the check), five or six lines, with a link to `INSTALL.md` for the rest; a test checks that they are the same as in `INSTALL.md`. Other choice: only the `pip install -r` of the lesson and a link.
- [x] 4. The proof that the commands work: you run them in a new virtual environment (about 15 minutes, a few GB of download), or we rely on the `pip install -r` already done in `warp_torch` and the test that compares with `INSTALL.md`? The task "Check the pinned versions" of the backlog plans a new environment for lesson 01: both can be done together, by you.
- [x] 5. Lesson 00 was published in `v0.1`: the new section is reported under "Changes since the first version" (RM-02), as the change of 2026-12-17? Proposed: yes, one sentence. Lessons 01 and 02, not yet in a version, are not frozen.

Answers of Antoine (2026-12-30): "oui pour tes propositions":
1. Mandatory: RM-01 revised, five mandatory sections.
2. **Setup**, right after *Goal*, before *Concepts*.
3. The commands only, with a link to `INSTALL.md`; a test compares them with `INSTALL.md`. Revised on 2026-12-31 (D-053 withdrawn): compared by hand.
4. Revised by Antoine with the plan (2026-12-30): "juste la comparaison avec l'env actuel suffira": the packages of the current environment (`pip freeze` of `warp_torch`) compared with the `requirements-jetson.txt` of each lesson, and `python check_setup.py`; no install in a new environment for this task.
5. Yes: one sentence in "Changes since the first version" of lesson 00.

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | RM-01 in `cadrage.md`, `lessons/README.md` and the template list the section, at the same place | `test_template_has_every_section` (root, extended); manual check of `cadrage.md` | ✅ proved on 2026-12-30: `test_template_has_every_section` passes with *Setup* among the five mandatory sections; RM-01 in `cadrage.md`, `lessons/README.md` and the template give *Setup* right after *Goal* (read again) |
| 2 | Lessons 00, 01 and 02 have the section; a lesson without it is reported | `test_every_lesson_follows_the_rules`; new test: a lesson without the section is reported | ✅ proved on 2026-12-30: `test_every_lesson_follows_the_rules` passes on lessons 00, 01, 02; `test_a_lesson_without_setup_is_reported` and `test_setup_away_from_goal_is_reported` failed before the rule was written, pass after |
| 3 | The sentence on the environment is true: every lesson it names has the same packages and versions in its `requirements-jetson.txt`, and it names every earlier lesson that has them (a later one may be left out: the earlier lessons are frozen); or it says "its own" when no earlier lesson has them (revised on 2026-12-31) | New root test: requirements compared without their comments; a lesson that names a lesson with other versions is reported | ✅ proved on 2026-12-30: `test_every_lesson_says_how_to_set_up_its_environment` passes; the bad samples pass; on copies of the three lessons with matplotlib 3.11.3 in lesson 02, the three sentences are reported; again on 2026-12-31 with the revised rule: the test passes on the three lessons, samples for a later lesson that changes no earlier one and for an earlier lesson forgotten |
| 4 | The section gives the commands to set up the environment (those of `INSTALL.md`, steps 3 and 4, with a link to it), and its `pip install -r` names the file of its own lesson, and no other | `test_every_lesson_says_how_to_set_up_its_environment` checks the `pip install -r`; the other commands: manual check against `INSTALL.md` (revised on 2026-12-31, D-053 withdrawn) | ✅ proved on 2026-12-31: the test passes, with its samples for another file and for no `pip install -r` of its own; the three sections read again: the venv, `pip install --upgrade pip` and `torch==2.15.0` from `https://download.pytorch.org/whl/cu132` are those of steps 3 and 4 of `INSTALL.md`, in the same order, then `pip install -r` of the lesson, then `python check_setup.py` |
| 5 | The versions asked for by the section are those of the tested environment (answer 4; trying the commands in a new environment belongs to the task "Check the pinned versions" of milestone 3) | Manual check: every package of each `requirements-jetson.txt` found at its version in the tested environment; `python check_setup.py` ends with `OK` | ✅ proved on 2026-12-30: the 10 packages of the `requirements-jetson.txt` of lessons 00, 01 and 02 are all installed at their version in the tested environment (torch 2.15.0+cu132, mujoco and mujoco-warp 3.17.0, warp-lang 1.18.0, numpy 2.5.4, pillow 13.0.0, matplotlib 3.11.2, pytest 9.2.0, pyopengl 3.1.10, setuptools 84.2.1); `python check_setup.py`: "OK: PyTorch, Warp and MuJoCo Warp run on the GPU (NVIDIA Thor) and MuJoCo renders offscreen. Your setup is ready." The commands of the section were not run: the tested environment has no `pip` |
| 6 | The other sentences on the install point to the section: no "Once the installation is done" alone | Manual check: search for `INSTALL.md` in the three lessons | ✅ proved on 2026-12-30: `INSTALL.md` is named only in the three sections *Setup*; lesson 00 (*Goal*, *Results*), lesson 01 (two sentences) and lesson 02 (*Training*) send to *Setup* |
| 7 | Lesson 00 reports the change (RM-02) | Manual check of "Changes since the first version" | ✅ proved on 2026-12-30: one sentence dated 2026-12-30 in "Changes since the first version" of lesson 00 |
| 8 | ruff and the quick tests pass | `uvx ruff@0.17.7 check`, `python -m pytest -q` | ✅ proved on 2026-12-30: ruff passed; root quick 98 passed; quick tests of each lesson: 00 8 passed, 01 121 passed, 02 412 passed |

Not applicable: EQ-01, EQ-05, EQ-08 (no code of a lesson changes); EQ-13 (no image); EQ-11 (x86, milestone 4: the section will then give `requirements-x86.txt` too); EQ-02 (no secret: the commands hold no account, only the public package indexes).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — The content, tests first: the two tests (the sentence on the environment against the requirements files compared without their comments; the commands against `INSTALL.md` and the path of the lesson's own requirements), tried on copies changed on purpose; then the section *Setup* written in lessons 00, 01 and 02, after *Goal*; the other sentences that send to `INSTALL.md` point to it; the change reported in lesson 00 (criteria 3, 4, 6, 7)
- [x] Step 2 — The rule: RM-01 revised in `cadrage.md` (*Setup* mandatory, after *Goal*), a decision in `architecture.md`, `lessons/README.md`, the section in the template with its comment; test first: a lesson without *Setup* is reported (criteria 1, 2)
- [x] Step 3 — Checks: the current environment compared with the requirements of the three lessons, `python check_setup.py`, ruff and the quick tests (criteria 5, 8)

Each step ends with every test passing, so that each one can be committed alone.

## Notes / Decisions
- Plan approved by Antoine on 2026-12-30, in this order so that each step ends with every test passing.
- Step 1 (2026-12-30):
  - Tests first, `tests/test_lesson_setup.py`: the real lessons failed (no section), the 7 bad samples passed. The commands of `INSTALL.md` read from its steps 3 and 4, without `git clone`, `cd`, `sudo apt` and `pip list` (a check, not a setup): `python3 -m venv ~/venvs/humanoid`, `source ~/venvs/humanoid/bin/activate`, `python -m pip install --upgrade pip`, `pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0`.
  - *Setup* written after *Goal* in lessons 00, 01, 02: the same environment as the two others, the commands (the first time only: the environment and PyTorch; then the packages of the lesson and `python check_setup.py`), to activate in every new terminal, the Jetson of the tests, a link to `INSTALL.md` for the rest. `python check_setup.py` run: "OK: … Your setup is ready." Lesson 00: its block of *Results* keeps only the scripts, the `pip install -r` moved to *Setup*; one sentence in "Changes since the first version". Lessons 01 and 02: "Once the installation is done" became "Once the environment of *Setup* is ready".
  - `tests/README.md` and `dev.md` describe the new test.
  - Checks: root quick 96 passed (87 + 9); `test_readme_code.py` of lessons 01 and 02 11 passed each; ruff passed.
- Step 2 (2026-12-30):
  - Tests first, in `tests/test_lessons_structure.py`: `test_a_lesson_without_setup_is_reported` and `test_setup_away_from_goal_is_reported` failed (2 failed, 30 passed); then *Setup* added to `MANDATORY_SECTIONS`, after *Goal*, and a check of its place. Two older samples got *Setup* so that they still test one thing each.
  - RM-01 revised in `cadrage.md`; D-053 in `architecture.md`; `lessons/README.md` lists *Setup*; the template has the section with a comment that says what to write ("four mandatory" became "five"); `tests/README.md` describes the two new samples.
  - Checks: `tests/test_lessons_structure.py` and `tests/test_lesson_setup.py` 41 passed; root quick 98 passed; ruff passed. The other mentions of the four sections are in closed sheets, which stay as they were.
- Step 3 (2026-12-30):
  - The tested environment has no `pip`, so `pip freeze` cannot run there: the installed versions were read with `importlib.metadata`, which gives the same list. Every package of the three `requirements-jetson.txt` is there at its version.
  - Seen in passing, outside the criteria: the three `requirements-jetson-lock.txt` differ from this environment on 3 of their 54 packages (MarkupSafe 3.0.3 in the file, 3.0.4 installed; pyparsing 3.3.4 in the file, 3.3.3 installed; pip, absent). These are packages pip adds by itself; checking the lock files belongs to the task "pinned versions check" of milestone 3.
  - `python check_setup.py` ends with OK; ruff passed; quick tests: root 98, lesson 00 8, lesson 01 121, lesson 02 412, all passed.
- Validation (2026-12-30), independent review (`kit:critique`), each objection and its answer, corrected with Antoine's agreement ("oui, corrige tout comme tu le recommandes"):
  1. "Its own environment" could not pass: the test required the folder `~/venvs/humanoid` and the torch of `INSTALL.md` from every lesson, and a new torch in `INSTALL.md` would have forced a change of the frozen lessons. Fixed: the torch of the command is that of the lesson's own requirements; the folder of the environment is the same for the lessons with the same packages and another one for a lesson with its own environment; new samples (accepted, and the two wrong cases).
  2. Criterion 5 said "the commands run as written", which was not proved. Fixed: it now says what was proved (the versions of the tested environment); the try in a new environment stays with the task "Check the pinned versions". The sentence that guessed how the tested environment was made is removed.
  3. The order of the commands was not checked. Fixed: PyTorch before the `pip install -r`, `python check_setup.py` last (D-053 says why).
  4. `INSTALL.md` clones `v0.1`, without lessons 01 and 02. The line `v1.0` delivery of the backlog now says that `--branch v0.1` moves to `v1.0`.
  5. The rule on the outputs of the commands (`rules.md`) came from lesson 02 and was in the first commit of this task without a line in `history.md`: the line is written when this task is closed.
  6. The test crashed without a requirements file and on a renamed step of `INSTALL.md`, and refused lessons named in another order. Fixed, with a sample for each.
  7. "once you have the code (step 3 of INSTALL.md)" could make the virtual environment twice: now "once you have cloned the repository (the `git clone` and `cd` of step 3…)", in the three lessons.
  - Checks after the fixes: `tests/test_lesson_setup.py` and `tests/test_lessons_structure.py` 51 passed; ruff passed; root quick tests 108 passed (98 + 10 new samples), with the quick tests of every lesson.
- Validation, second round (2026-12-31), independent review again, corrected with Antoine's agreement ("oui, corrige tout comme tu le recommandes"):
  1. Blocking: the sections *Setup* escaped the checks of `INSTALL.md` on the package indexes: a `pip install torch` (torch from PyPI) or a `--extra-index-url` added later would have passed. Fixed: no `pip` command other than the expected ones; samples for both.
  2. The index of PyTorch was still copied from `INSTALL.md`, so a torch for another CUDA in `INSTALL.md` would still have changed the frozen lessons. Fixed: the torch command may use any index of PyTorch (`https://download.pytorch.org/whl/…`), with torch alone at the version of the lesson; an index elsewhere is reported. The update of pip stays copied (no version in it). D-053 says so.
  3. "The packages of this lesson, at their exact versions" said too much (the packages pip adds are not pinned): now "The packages this lesson asks for, at their exact versions", in the three lessons. Installing the lock file instead is left to the task "Check the pinned versions".
  4. The commands were never run as written: the line "Check the pinned versions" of the backlog now says they are run in a new environment, copied as they are, before `v1.0`. Antoine will run them himself once everything is written.
  5. The rule of `rules.md` from lesson 02: a separate line `Correctif : …` in `history.md` when this task is closed.
  6. Minor points: `section()` now leaves out `<!-- … -->` and does not stop at a `## …` inside a code block (samples for both). Not changed: a later lesson that forgets `setuptools` is already reported by `test_lessons_structure.py` (torch without setuptools 84.1.0 or later).
  - The two older samples of a wrong torch now also report the wrong command as not expected. Checks: `tests/test_lesson_setup.py` and `tests/test_lessons_structure.py` 57 passed (the 6 new samples failed first); on a copy of the three lessons with `pip install torch` added to lesson 01, that lesson alone is reported; ruff passed; root quick tests 114 passed, with the quick tests of every lesson.
- Validation, third round (2026-12-31), independent review again, corrected with Antoine's agreement ("oui, corrige tout comme tu le recommandes"):
  1. Blocking: "no other pip command" was a list of what is forbidden, and missed `pip3`, `python3 -m pip`, `uv pip`, `sudo pip`, a `pip` given by its path, and above all `export PIP_EXTRA_INDEX_URL=…`, which adds a second index to the `pip install -r` after it. Fixed the other way round: the code of the section holds the expected commands only, any other line is reported (samples for the export, `pip3`, `python3 -m pip`, `uv pip`, a second environment).
  2. A `pip install` written in the text, in a `~~~` block or indented was not read: now reported (three samples).
  3. A second virtual environment: closed by point 1.
  4. The torch command of `INSTALL.md` is now found with options too (`--force-reinstall`, which `test_install_guide.py` allows), and an index of PyTorch in a subfolder (`whl/nightly/cu132`) is accepted (samples for both).
  5. The line `Correctif : …` for the rule of `rules.md`, and Antoine's run of the commands at the end: kept for the closing and for the backlog.
  - The sample of a command after the check now also reports it as not expected. Checks: `tests/test_lesson_setup.py` and `tests/test_lessons_structure.py` 67 passed (the 10 new samples failed first); on a copy of the three lessons with an `export PIP_EXTRA_INDEX_URL` added to lesson 02, that lesson alone is reported; ruff passed; root quick tests 124 passed, with the quick tests of every lesson.
- Validation, fourth round (2026-12-31): the review found that the text of the section, outside its code blocks, could still give a pip command or an `export PIP_EXTRA_INDEX_URL`. Antoine chose to drop these constraints rather than add more ("est ce que on pourrait retirer d-053, pour éviter trop de contrainte. et juste indiquer qu'il doit y avoir une section installation dans chaque lecon?"), then, asked how: keep a light test, and strike D-053 with its reason.
  - D-053 struck through in `architecture.md` ("Withdrawn on 2026-12-31 by Antoine: too many constraints; RM-01 is enough"). RM-01 keeps *Setup* mandatory, right after *Goal*, without the reference.
  - `tests/test_lesson_setup.py` keeps two checks: the sentence on the environment is true (the lessons named in any order; a message when a requirements file is missing), and the section installs the requirements of its own lesson and of no other; plus the reading of the section (comments, `## …` in code). Removed: the commands of `INSTALL.md`, their order, the folder of the environment, the torch and its index, the commands allowed. 11 samples.
  - Criterion 4 revised to match: the other commands are checked by hand against `INSTALL.md`.
  - The template and `tests/README.md` say only what is checked. The sections of the three lessons are unchanged.
  - What is no longer checked automatically, and is now in the hands of the person who reviews a change: a command that takes torch from PyPI or adds a second index, in a section *Setup*.
- Validation, fifth round (2026-12-31), independent review again, corrected with Antoine's agreement ("oui, corrige tout comme tu le recommandes"):
  1. The test asked the sentence to name every other lesson with the same packages, later ones too: a lesson 03 sharing the environment would have forced a change of the frozen lessons 00 to 02 (RM-02). Fixed: every lesson named must have the same packages, and every earlier one that has them must be named; a later one may be left out. The sentences of the three lessons are unchanged. Samples: a later lesson changes no earlier one; an earlier lesson forgotten.
  2. `dev.md` and four places of this sheet still described the checks removed with D-053: corrected or marked "revised on 2026-12-31".
  3. "No other file" only sees `pip install -r`: not widened (no more constraints); `tests/README.md` now says "no other `pip install -r`".
  4. The line `Correctif : …` for the rule of `rules.md`: written at the closing.
  5. A lesson without `README.md` crashed the test: now a message (sample). A badly named folder and requirements made of comments only are left to `test_lessons_structure.py`, which reports them.
  - Checks: `tests/test_lesson_setup.py` and `tests/test_lessons_structure.py` 47 passed (5 new or changed samples failed first); ruff passed.
- Validation, sixth round (2026-12-31): nothing blocking. With Antoine's agreement ("oui, fais les phrases du modèle et lance /kit:finish"), sentences only, no new check: the template says that its own environment goes in another folder than `~/venvs/humanoid` (in the same folder, its `pip install -r` would change the versions of the other lessons), and that later lessons may be named too, as lesson 00 does; `tests/README.md` no longer says "naming exactly". Left as they are (minor, no more constraints): both sentences in one section, a missing sentence reported only once the requirements file is there, two messages (a lesson naming itself, a plural).
- Closed on 2026-12-31. Still to do, in the backlog: the commands of the sections run in a new environment by Antoine before `v1.0` ("Check the pinned versions"); `--branch v0.1` of `INSTALL.md` moved to `v1.0` ("`v1.0` delivery").

