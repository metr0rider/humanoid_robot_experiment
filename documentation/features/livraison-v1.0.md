# Delivery: v1.0

**Status**: ✅ Published on 2027-01-01 by Antoine (see Publication)
**Milestone**: 3 — Lessons 01 and 02 published — first version
**Requirements covered**: EF-04, EF-05, EF-06, EF-07, EF-10 (lesson); EQ-03, EQ-10, EQ-12, EQ-13; RM-02 (the lessons frozen from now on)

First version: lessons 01 and 02 join lesson 00, and the repository becomes public (D-032). What it brings to readers is in [`CHANGELOG.md`](../../CHANGELOG.md). It holds everything since `v0.1`: 96 commits before the delivery check, then the fixes of the check.

## What is delivered

| Requirement | Sheets (all ✅, with dated proofs) |
|---|---|
| EF-04 (reinforcement learning understood with lesson 01) | `lecon-01.md`, `ppo-pendule.md` |
| EF-05, EF-06, EF-10 (the biped learns to walk, results shown, five behaviours) | `lecon-02.md`, `portage-bipede.md`, `evaluation-bipede.md`, `reglages-recompense.md`, `galerie-comportements.md`, `section-references.md` |
| EF-07 (run again, comparable results) | `verification-jetson.md` (lesson 01: the same weights to the bit; the walk within EQ-10); `lecon-02.md` (the rate of each preset, D-050) |
| EQ-03 (no known vulnerability, or a decision) | `versions-figees.md`, D-054; the audit below |
| *Setup* in every lesson (RM-01 revised) | `installation-lecons.md` |
| Readable lessons (cadrage, "Success") | reviewed by people outside the project, said good by Antoine on 2027-01-01 |

No open bug. Questions of `questions.md` touching the milestone: all answered (Q4 closed on 2027-01-01).

## Checks (2027-01-01, Jetson AGX Thor, environment `~/venvs/humanoid` made on 2026-12-31 with the commands of *Setup*)

| Check | Result |
|---|---|
| Ruff | `All checks passed!` |
| Root quick tests | 122 passed, 2 deselected |
| Root heavy tests | 2 passed |
| Lesson 00 | 8 quick, 3 heavy passed (2026-12-31, no code changed since) |
| Lesson 01 | 122 quick, 17 heavy passed |
| Lesson 02 | 415 quick, 31 heavy passed |
| Commands of the pages of lessons 01 and 02 | replayed each alone in a fresh copy of its lesson (trainings, windows and helps apart): every output in `checkpoints/`, no lesson folder changed (archive 2027, bug of 2027-01-01) |
| Trainings | lesson 01 twice (2026-12-31) and once in the new environment: the weights of the lesson to the bit; the walk of lesson 02 (2026-12-31): 10/10, 100/100, 0.76 m/s (`verification-jetson.md`) |

## Security audit (EQ-03)

`pip-audit` 2.10.1, 2027-01-01, on the three lock files (54 packages each, `+cu132` removed, `--strict --disable-pip --no-deps`, as `dev.md` says), no package skipped. The same result for the three: 1 known vulnerability, `pillow 13.0.0`, `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`), no fixed version. Risk accepted by Antoine for the publication of `v1.0` (D-054): the tutorial never uses `ImageMath` nor opens an image from elsewhere; `INSTALL.md` (step 5) tells the readers. The advisory itself is to be read by Antoine before the publication (the assistant does not open web pages).

## Independent reviews (`kit:critique`, 2027-01-01)

Two reviews of everything since `v0.1`: what the public will see (the whole git history), and the assembly of the pieces.

- **History**: no secret, no PDF, no file whose license forbids publication in the 121 commits; `_template/kit-projet/` never versioned; `.claude/settings.json` holds only deny and allow rules.
- **Blocking, fixed before this delivery** (bug of 2027-01-01, `pilotage/archive/2027.md`): eight commands of lessons 01 and 02 wrote into `results/`; `biped.py -h` gave the wrong training for the walk; a command of lesson 02 used weights of `documentation/` (D-009); the learning curve of lesson 01 failed in a fresh clone (found at the validation of the fix).
- **Fixed too**: machine paths in three raw outputs of `choix-pile/results/`; three glossary terms; the tree of a lesson in `lessons/README.md`.
- **Decisions of Antoine**: the author e-mail stays in the history (D-031): 124 of the 126 commits before the delivery commit; from 2027-01-01 on, the commits use the GitHub `noreply` address. The `v0.1` references moved to `v1.0` in this commit (D-030).
- **Not read by the reviews**: `.githooks/` (protected, to be reread by Antoine) and what GitHub holds outside git (issues, Release drafts, Actions secrets, collaborators), to be checked by Antoine before the switch.

## Publication

Done by Antoine on 2027-01-01, in this order (the assistant does not push, tag or change the visibility):

1. Read the advisory `GHSA-rr9w-vmjp-9cg9`; reread `.githooks/`; look at the settings of the repository on GitHub.
2. Tag and release: `git tag -a v1.0 -m "v1.0: lessons 01 and 02, first version"`, `git push origin v1.0`, then the GitHub Release `v1.0` with the entry of `CHANGELOG.md`.
3. Make the repository public.
4. Check, without a GitHub account: the clone command of `INSTALL.md` (step 3) and the link of the README to the release.

Result (2027-01-01): the advisory read, `.githooks/` reread and the settings of GitHub looked at (issues, pull requests, Actions, secrets, collaborators, keys, webhooks: all empty); the tag `v1.0` on the delivery commit `428f500`, the Release `v1.0` made in the browser with the entry of `CHANGELOG.md` (`gh` is not installed), the repository made public. The clone command of `INSTALL.md`, run without a GitHub account (`GIT_TERMINAL_PROMPT=0`, no credential helper), cloned `428f500` with no password asked; the clone has the same files as the repository. Antoine chose to protect nothing more than GitHub does by default: only collaborators can push, and there are none.

Rollback: delete the release and go back to `v0.1`. Once the repository is public, it can be made private again, but what was read or copied stays public.
