# Feature: README in English (front page of the tutorial)

**Status**: ✅ Done on 2026-12-17, approved by Antoine; can be revised later if needed
**Priority**: normal
**Milestone**: 1 — Foundations + lesson 00
**Requirements covered**: EF-01; reader journey, step 1 (`cadrage.md`); use of AI (`cadrage.md`, Constraints); D-016 (license, still to be confirmed); EQ-02, EQ-13
**Depends on**: lesson 00 (done), install guide (done). Lessons index (backlog): to merge here or not (question 3)

## Description

The README is the first thing a reader sees on GitHub. EF-01 asks that it tells what the project is and what has been done, and gives the table of contents of the lessons. The backlog line adds a status, a link to the latest published version, the credits (Claude) and the license (D-016).

## Goal

A beginner who lands on the repository understands in two minutes:
- what the project is;
- what they can read today and what is still to come;
- where to start;
- whether they need an NVIDIA GPU;
- under which license they can reuse it.

## State observed (2026-12-16)

The current `README.md` already contains:
- an introduction in the first person, under the title `humanoid_robot_experiment`, about "humanoid robots";
- a "work in progress" status, and the requirements (GPU, `INSTALL.md`);
- three detailed "Steps", each with what it is, why, results and where to look: install, check, lesson 00;
- the earlier experiments (`train_biped.py` in JAX);
- links to the project documentation;
- the line "License: MIT", and one line on Claude.

What is missing or does not match the requirements:
- **No table of contents of the lessons.** Lessons 01 and 02 (planned) do not appear. The reader cannot see the whole path at a glance; they have to scroll through three long steps.
- **No link to the latest published version.** The cadrage says that `main` holds work in progress, and that the README links to the latest release (`v0.1` at the end of milestone 1). No release exists yet.
- **Credits too short.** The cadrage says how Claude is used (first draft of the lessons, Antoine reviews and edits); the README only has one sentence.
- **License not settled.** D-016 says "MIT for everything, to be confirmed"; the option studied was CC BY 4.0 for the text and images.
- **Title and wording.** The repository is called `humanoid_robot_experiment` and the introduction speaks of humanoid robots, while the first version has a pendulum and a 2D biped (Q2 in `questions.md`).
- `third-party-notices.md`, linked from the README, is in French. It concerns the AI configuration taken from kit-projet, so it is outside D-019's rule for readers, but a reader cannot read it.

## Impacted files

- `README.md` (rewritten or reorganized, depending on question 1)
- `lessons/README.md` (if the lessons index goes there, question 3)
- `tests/test_readme.py` (new): table of contents and links of the README
- `tests/README.md`: description of the new tests
- `documentation/architecture.md`: D-016 confirmed or changed
- `LICENSE`, and possibly a second license file (question 5)
- `documentation/pilotage/tasks.md`: the lessons index line, if merged

## Expected behaviour

- **At the top**: one paragraph, what the project is and for whom, then the status. The status says what is published, what is coming, and the latest version.
- **Table of contents of the lessons**: one row per lesson, published or planned. Each row gives the number, the title, one line on what the reader learns, and the state (published / in progress / planned). A published lesson has a link.
- **Start here**: reading only (no GPU needed) or running (`INSTALL.md`, then `check_setup.py`).
- **Credits**: how the project is made with Claude, and what Antoine checks.
- **License**, and the third-party components.

### Edge cases

- A planned lesson has no folder yet: no link, state "planned", and the test must accept it.
- A new lesson folder is added to `lessons/` without being added to the README: the test fails.
- A local link of the README points to a file that was moved: the test fails.
- No release exists before the end of milestone 1: the README must not show a dead link (question 4).
- The GIF of lesson 00 keeps its alt text (EQ-13).

## Open questions (Questions ouvertes)

- [x] 1. Structure → **short README**: presentation, status, table of contents, where to start. The detail of each step stays in the page it points to.
- [x] 2. Title and introduction → **keep the repository name** (renaming it would break the links). The introduction says what the project is today: a tutorial from a pendulum to a walking 2D biped, with humanoids as the long-term aim. It keeps the first person.
- [x] 3. Lessons index → **merged into this task**: the table of contents of the README gives one line per lesson on what the reader learns. The separate backlog line is removed.
- [x] 4. Latest version → **one sentence now**: `main` holds work in progress, and published versions are in the Releases page. The exact link to `v0.1` is added at `/kit:livrer` of milestone 1.
- [x] 5. License → **MIT for everything** (code, text, images, GIFs, models, policies): D-016 confirmed.
- [x] 6. `third-party-notices.md` → **translated into English** in this task.
- [x] 7. Planned lessons → **01 and 02, plus one "later" line** (more complex robots and tasks), with no date.

Answers: Antoine, 2026-12-16 ("ok pour tes recommandations, MIT pour tout").

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | The README opens with one paragraph saying what the project is and for whom (beginners, no prior knowledge), then a status: what is published, what is in progress, and that `main` holds work in progress while published versions are in the Releases page | Review of the rendered README on GitHub by Antoine | ✅ proven on 2026-12-17 (page read on GitHub by Antoine after the push of `68032e6`) |
| 2 | A table of contents of the lessons gives one row per lesson: number, title, one line on what the reader learns, state (published / in progress / planned); a published lesson links to its `README.md` | `test_every_lesson_folder_is_in_the_contents` (each `lessons/NN-name/` folder has its row with a link) | ✅ proven on 2026-12-17 (`test_every_lesson_folder_is_in_the_contents`; the state word is now *Available*, see the validation) |
| 3 | Lessons 01 and 02 appear as planned, without a link; a "later" line speaks of more complex robots and tasks, with no date | `test_a_planned_lesson_without_folder_is_accepted` (sample in a temporary folder) + review | ✅ proven on 2026-12-17 (test on a sample, review; a planned lesson with a link is reported) |
| 4 | A lesson folder missing from the table of contents is reported with its name | `test_a_lesson_missing_from_the_contents_is_reported` (sample) | ✅ proven on 2026-12-17 (sample, and row of lesson 00 removed from the real README) |
| 5 | Every local link and image of the README leads to an existing file (and the anchors of `INSTALL.md` to an existing heading) | `test_readme_local_links_exist`, + sabotage (one link broken on purpose → the test fails) | ✅ proven on 2026-12-17 (test, and sabotage of a file link and of an anchor) |
| 6 | "Where to start" gives the two paths: reading only, without a GPU; or running, with `INSTALL.md` then `check_setup.py` | `test_readme_points_to_the_install_guide_and_the_check` + review | ✅ proven on 2026-12-17 (test, review) |
| 7 | Nothing is lost: each fact the three long steps gave (what the guide covers, why pinned versions, what the check does, the measured results of lesson 00, where to look) is in the page the README points to | Manual check: list each fact of the current README and where it is found after the change, written in Notes | ✅ proven on 2026-12-17 (inventory of step 2, checked again by the critical reviewer) |
| 8 | Credits say who does what: Antoine does the research and chooses the approaches; Antoine and Claude design the architecture and build the system (models, code, tests) jointly; Antoine explores and changes it with Claude's help; Claude drafts the lesson, Antoine reviews and edits it before publication | Review by Antoine | ✅ approved by Antoine on 2026-12-17 ("oui, ça me va") |
| 9 | The README states the MIT license for everything (code, text, images, GIFs, models, policies); D-016 is confirmed in `architecture.md` and `cadrage.md` | Review, `grep` "To be confirmed" on D-016 | ✅ proven on 2026-12-17 (review, `grep`: no "to be confirmed" left on D-016) |
| 10 | `third-party-notices.md` is in English, with the same facts (source, commit, author, files taken, license text unchanged) | Review; `diff` of the license block | ✅ proven on 2026-12-17 (license block identical to the committed one, same 62 paths and settings) |
| 11 | The GIF of lesson 00 keeps a describing alt text (EQ-13); no secret or machine path in the README (EQ-02) | `test_readme_images_have_alt_text` + `grep` | ✅ proven on 2026-12-17 (test, `grep`: no secret, no machine path) |
| 12 | The test counts written in the docs match the suite (`INSTALL.md`, `tests/README.md`); the new tests are explained in `tests/README.md` | `python -m pytest` output compared with the docs | ✅ proven on 2026-12-17 (`67 passed, 1 deselected` in the output and in both pages) |
| 13 | Antoine reads the README on GitHub, clicks its links (including Releases) and approves it | Approval written in this sheet, dated | ✅ approved by Antoine on 2026-12-17, page read on GitHub after the push of `68032e6`: "j'ai relu la page, elle est bien" ("j'approuve le README, il pourra néanmoins être revu si nécessaire plus tard") |

EQ-01, EQ-03 to EQ-12: not concerned (no environment, dependency, experiment or script input in this task).

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Tests first: `tests/test_readme.py`, with check functions tried on the real README and on samples in a temporary folder (as `test_lessons_structure.py` does): contents, links, alt texts, install pointers. On the current README, the contents test fails, as expected (criteria 2 to 6, 11)
- [x] Step 2 — Inventory of the facts of the current README and where each one lives (criterion 7), written in Notes; anything found nowhere else is moved to its page
- [x] Step 3 — Rewrite `README.md`: presentation, status and Releases, table of contents (00 published, 01 and 02 planned, "later"), where to start, earlier experiments, documentation, credits, license (criteria 1 to 3, 6, 8, 9, 11)
- [x] Step 4 — D-016 confirmed in `architecture.md` and `cadrage.md`; lessons index backlog line removed (merged); `lessons/README.md` points to the table of contents of the README
- [x] Step 5 — Translate `third-party-notices.md` into English (criterion 10)
- [x] Step 6 — `tests/README.md` and the test counts; full suite, sabotage of a link and of a missing lesson row, `py_compile` (criteria 4, 5, 12)
- [x] Step 7 — `/kit:validate`; after the push, Antoine reads the README on GitHub, clicks the links and approves (criterion 13)

## Notes / Decisions

### Step 1 — Tests first (2026-12-16)

`tests/test_readme.py` holds 4 tests on the real README and 12 on samples in `tmp_path`. It reuses `visible_lines` and `lesson_folders` from `test_lessons_structure.py`. The table of contents is a `## Lessons` section with one table: the first cell is the number (`00`, `01`, `Later`…), the last one the state (`Published`, `In progress`, `Planned`). Anchors are computed as GitHub does (lowercase, punctuation removed, spaces as dashes, `-1` for a repeated heading).

Results on the current README:
- `1 failed, 15 passed`: only `test_every_lesson_folder_is_in_the_contents` fails ("the README has no '## Lessons' section…"), as expected before step 3.
- Sabotage of the real README (copy kept, then restored, `cmp` identical): anchor `#7-trouble`, link `tests/READ.md` and an empty alt text on the GIF were all reported (`3 failed`).
- Full root suite: `1 failed, 62 passed, 1 deselected`. The one failure is the expected one.

### Step 2 — Inventory of the current README (2026-12-16)

Every fact of the README before this task, and the page that holds it after the rewrite (criterion 7). It was found with `grep` in the pages, then read.

| Fact of the current README | Where it lives |
|---|---|
| Introduction, tutorial for beginners, work in progress | Stays in the README (rewritten) |
| Requirements: Linux or WSL2, NVIDIA GPU, CUDA; Jetson AGX Thor | README ("Where to start"); `INSTALL.md` sections 1 and 8 |
| Readable without a GPU | Stays in the README ("Where to start") |
| Step 1, what the guide covers (JetPack, venv, PyTorch from its index then PyPI, pinned versions, troubleshooting) | `INSTALL.md` sections 2 to 7 |
| Step 1, why pinned versions and never two indexes in one command | `INSTALL.md` section 4 and section 5; `tests/README.md` |
| Step 1, expected result (`OK` line, `47 passed`) | `INSTALL.md` section 6 |
| Step 1, the guide tests (failure causes, torch index) | `tests/README.md` |
| Step 1, x86 later, native Windows not covered | `INSTALL.md` section 8 |
| Step 2, the five checks of `check_setup.py`, `OK` / `FAILED` and exit code | **Was only in the README and in the docstring of the script: moved to `INSTALL.md` section 6** |
| Step 2, why the check (wrong PyTorch, obscure errors) | **Was only in the README and in `tests/README.md`: moved to `INSTALL.md` section 6** |
| Step 2, the full output of a successful run | **Was only in the README: moved to `INSTALL.md` section 6** (checked against a real run on 2026-12-16: same lines) |
| Step 2, the 30 s first run | `INSTALL.md` section 6 |
| Step 2, the tests of the check | `tests/README.md` |
| Step 3, the GIF of the pendulum and its alt text | Stays in the README (one picture of what the tutorial makes) |
| Step 3, what lesson 00 teaches, why, the tools presented | Lesson 00 (*Goal*, *The tools*); one line in the table of contents |
| Step 3, the measured results (1.417 s against 1.418 s, under a millionth of a radian, about 12 million steps per second, MJX 3 times faster on the pendulum and 7 times slower on the biped) | Lesson 00 (*Results*) |
| Step 3, "where to look" (scripts, results, tests, sheet) | Lesson 00 and `lessons/README.md` (folder layout) |
| Earlier experiments (`train_biped.py` in JAX, to be ported) | Stays in the README |
| Project documentation, glossary, third-party notices, license, Claude | Stays in the README (credits and license rewritten) |

The test of the guide still passes after the move (`23 passed`).

### Step 3 — New README (2026-12-17)

`README.md` is rewritten: presentation, GIF, status and Releases, `## Lessons` (00 published, 01, 02 and "Later" planned), where to start (read only, or install and check), earlier experiments, project pages, credits, MIT license. Full root suite: `63 passed, 1 deselected`; the contents test, which failed at step 1, now passes.

Outside the planned files: four entries of `GLOSSARY.md` said "First used in: README.md, step 2", which no longer exists. *EGL* and *Offscreen rendering* now point to `INSTALL.md`, section 6, where that text moved at step 2; *jit* and *vmap* (JAX terms, no longer in the guide) point to lesson 00. *Virtual environment* pointed to the README, which no longer uses the term: it points to `INSTALL.md`, section 3.

Antoine's review of the new README (2026-12-17): accepted, except the credits, which left out most of his work. Before asking Claude for anything, he reads how others did it and chooses the approaches to try; he then studies the system, explores it and changes the code; the writing comes after. A second version of the credits was refused too: it made Claude look like a writer of code only. Claude also takes part in the architecture. A third version gave step 2 to Claude alone; in fact both propose architecture ideas and build the system and its code jointly, then Antoine explores it with Claude's help. The credits (now four steps) and criterion 8 say so.

### Step 4 — License and lessons index (2026-12-17)

- D-016 confirmed in `architecture.md` and `cadrage.md` (MIT for everything).
- The "Lessons index" backlog line is removed: the table of contents of the README replaces it.
- `lessons/README.md` points to that table.

### Step 5 — `third-party-notices.md` in English (2026-12-17)

Translated with a script that checked two things: the license block is identical, character for character, and the same 62 paths, settings and commit number appear before and after.

One fact was out of date and is corrected: three files (`features/_template.md`, the `inbox` and `archive` READMEs) were noted "copied as is". They have been translated into English since (D-019) and differ from the kit's originals, so they are now "Copied, then translated into English". The line on `.githooks/commit-msg` was translated only, not compared again with the original: the folder is protected by the project's guard.

### Step 6 — Test page, counts, sabotage (2026-12-17)

- `tests/README.md` explains `test_readme.py`; it also says that links to websites are clicked by hand.
- The counts are updated in `INSTALL.md` and `tests/README.md`: `63 passed, 1 deselected`.
- Sabotage of the new README, one at a time, each reported by name (`1 failed, 15 passed`): row of lesson 00 removed, anchor `#7-problems`, link `GLOSARY.md`, state "Soon". README restored (`cmp` identical).
- Full root suite: `63 passed, 1 deselected`; heavy: `1 passed, 63 deselected`; `py_compile` passes.

### `/kit:validate` (2026-12-17)

My own checks, before the corrections: `63 passed, 1 deselected`, heavy `1 passed`, `check_setup.py` gives `OK`, `avant_commit` is empty, license block identical, no secret and no machine path in the diff.

Critical reviewer (`kit:critique`): no security flaw, two blocking points, three to decide, five minor. Antoine accepted the 10 corrections on 2026-12-17.

| No. | Objection | Answer |
|---|---|---|
| 1 | ❌ `rules.md` still required a "Steps" subsection per lesson in the README | **Fixed**: the rule now asks for one row per lesson in the "Lessons" table, with the details in the linked page |
| 2 | ❌ The contents test accepted a lesson 01 available without folder or link, the existing lesson 00 marked planned, and a lesson listed twice | **Fixed**: all three are reported, as is a planned lesson with a link; 4 more samples. Sabotage of the real README: the three cases fail, then restored (`cmp`) |
| 3 | The scoping (stakeholders, use of AI) contradicted the credits | **Fixed**: both lines follow the credits approved by Antoine; "to work more efficiently" is dropped |
| 4 | "Published" meant both a lesson readable on `main` and a released version | **Fixed**: lessons are *Available*, *In progress* or *Planned*; "published" is kept for versions |
| 5 | The glossary said PPO is written in JAX (older error) | **Fixed**: in PyTorch (D-021, D-022) |
| 6 | "Confirm the license (D-016)" still in the backlog | **Fixed**: removed |
| 7 | `dev.md` did not mention `test_readme.py` | **Fixed** |
| 8 | "Where to start" did not say to install the packages of lesson 00 | **Fixed** |
| 9 | The MIT summary left out the license text | **Fixed**: "the copyright notice and the text of the license" |
| 10 | *Offscreen rendering* pointed to section 6 instead of 5; `tests/README.md` promised "every link" | **Fixed**: section 5; the page says which forms of links are seen |

**Approval, 2026-12-17**: Antoine approves the README. Unlike lesson 00, it is not final: it can be revised later if needed, and it changes with each new lesson.
