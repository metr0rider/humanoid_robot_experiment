# Feature: Optional section *References* in the lessons

**Status**: ✅ Done (2026-12-23)
**Priority**: normal
**Milestone**: 3 — Lessons 01 and 02 (first version)
**Requirements covered**: RM-01 (same structure for every lesson, revised on 2026-12-22), RM-08 (a claim taken from a paper is checked in the full paper); decision D-049
**Depends on**: none. The lesson 02 task depends on this sheet.

## Description

Add the optional section *References* to the frame every lesson starts from: the lesson template, the list of sections in `lessons/README.md`, and the structure test. No lesson gets its references here: lesson 02 writes its own in its task.

## Goal

The scoping revision of 2026-12-22 (D-049) added *References* to RM-01: the papers a method of the lesson comes from, one line each on what it brings. The frame must say where the section goes and how a line is written, so that lesson 02 (and later lessons) cite papers the same way, with the version read (RM-08).

## Impacted files

- `lessons/_template/README.md`: new section `## References` with its comment (what goes in it, the format of a line, the arXiv version read); the opening comment says "the four others are mandatory" and stays true.
- `lessons/README.md`: *References* added to "Sections when they apply".
- `tests/test_lessons_structure.py`: `"References"` added to `OPTIONAL_SECTIONS`; the docstring names D-049. `test_template_has_every_section` then requires the template to have the section.
- `documentation/features/section-references.md` (this sheet), `documentation/pilotage/tasks.md`, `documentation/pilotage/history.md`.

Checked: no existing code lists the sections elsewhere (search for `OPTIONAL_SECTIONS`, "Sections when they apply", "four others").

## Expected behaviour

- The template has the section `## References`, marked "if it applies", with a comment that explains: the papers a method of the lesson comes from; one line each with authors, year, title, link (arXiv number and the version read, for example `v2`) and what it brings to the lesson; each number or claim checked in the full paper (RM-08); the papers to read further go in *Going further*, not here.
- `lessons/README.md` lists *References* with the other sections that apply.
- The structure test knows the section: the template must have it; a lesson may have it or not.

### Edge cases

- A lesson without *References* (lessons 00 and 01 today): no problem reported.
- A heading `## References` only inside a code block or a comment: not taken as a section (already handled by `visible_lines`, already tested for *Results*).

## Open questions (Questions ouvertes)

- [x] Where does the section go? At the end, after *Going further*, as in a paper (Antoine, 2026-12-22).
- [x] Does the test check the format of each line? No, only the presence of the section; the format is checked by Antoine's review (RM-08), because a line can cite a paper that is not on arXiv (Antoine, 2026-12-22).

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | The template has the section *References* with its comment | `test_template_has_every_section` (with `"References"` in `OPTIONAL_SECTIONS`) checks the heading; manual check of the comment, since the test drops comments: read the end of `lessons/_template/README.md` and find what goes in the section, the parts of a line, the arXiv version or the journal, the check in the full paper (RM-08), and the pointer to *Going further* | ✅ proven on 2026-12-23 (heading: test passed; comment: read, the five points are there) |
| 2 | A lesson without *References* has no problem | `test_a_good_lesson_has_no_problem` (unchanged) and `test_every_lesson_follows_the_rules` on lessons 00 to 02 | ✅ proven on 2026-12-23 |
| 3 | A lesson with *References* has no problem | new test `test_a_lesson_with_references_has_no_problem` | ✅ proven on 2026-12-23 |
| 4 | `lessons/README.md` lists *References* among the sections that apply | manual check: read the list in "Every lesson follows the same structure" | ✅ proven on 2026-12-23 (list read: Goal, Concepts, Results, Going further; then The robot, The environment, Training, What went wrong, References) |
| 5 | The checks pass | `uvx ruff@0.17.7 check`, `python -m pytest -q` | ✅ proven on 2026-12-23 (ruff: all checks passed; root quick suite: 87 passed) |

EQ- requirements: no screen, no sensitive data, no training; EQ-01 (tests) is covered by criteria 1 to 3.

## Implementation plan (Plan d'implémentation)

- [x] Step 1 — Test first: `"References"` in `OPTIONAL_SECTIONS`, new test `test_a_lesson_with_references_has_no_problem`, docstring with D-049; check that `test_template_has_every_section` fails
- [x] Step 2 — Section `## References` and its comment at the end of `lessons/_template/README.md`, after *Going further*; the test passes
- [x] Step 3 — `lessons/README.md`: *References* in the sections that apply
- [x] Step 4 — Checks: ruff and the full quick suite; proofs dated in this sheet

## Notes / Decisions

- Review by `kit:critique` (2026-12-23), no blocking point:
  - the comment of the template said the arXiv version is "at the top of the PDF": fixed, it is in the left margin of the first page, and a paper outside arXiv gives its journal or conference;
  - criterion 1 only proved the heading, as the test drops comments: a manual check of the comment was added;
  - the place of *References* (the last section) is not checked by a test: left to Antoine's review (Antoine, 2026-12-23);
  - the critic could not rerun the quick suite (no `mujoco` in its shell); the proof of criterion 5 is the run of step 4, in the tutorial's environment;
  - outside this task: an unknown heading (such as `## Références`) is not reported by the structure test.

