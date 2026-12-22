# Project tooling

> **What this file is for**: the list of tools set up to work on this project with an AI (skills, subagents, MCP servers, plugins, sensors, guardrails, continuous integration), why each one, and what was rejected.
> **Who fills it in**: `/kit:outiller`, with the agreement of the project owner.
> **When to update it**: at every tool added or removed; reread at the end of each milestone to remove what is no longer used.

## In place

| Tool | Type | Role | Why (need) | Proof (with / without, in one line) | Since |
|---|---|---|---|---|---|
| Plugin `kit` (repository `kit-projet`) | plugin | `/kit:…` commands, guardrails and sensors enforced | Project management method | Milestone 2: the critical reviewer found real faults the tasks had missed (success rates counted too kindly, a lesson test reading `documentation/`, the procedure of the old JAX code); a protected file stopped a command, as intended | 2026-12-13 |
| `.githooks/commit-msg` | git hook | Checks the Conventional Commits format | Readable history | A commit "essai" is refused; active in the Jetson clone (checked on 2026-12-22) | 2026-12-13 |
| `.githooks/pre-commit` | git hook | Runs ruff and the quick tests before each commit | A mistake is seen before it reaches GitHub, also in Antoine's commits (D-028) | An unused import and a broken README link were both refused | 2026-12-17 |
| `ruff` (from `uvx` or pip, version in `ruff.toml`) | linter, sensor | Common mistakes in the Python code (`ruff.toml`) | Clean code for readers who learn from it | First run: 1 finding in 17 files, fixed | 2026-12-17 |
| ruff and quick tests (`avant_commit`) | sensor | The same two checks before a commit made by the assistant, and at `/kit:validate` | The kit only triggers them for the assistant | Each command tried; needs Claude Code started from the active environment | 2026-12-17 |
| Papers read from local PDFs | procedure (`rules.md`) | Antoine downloads the papers to cite into `documentation/pilotage/inbox/papers/` (outside git); the assistant reads them there | D-049: every paper of a lesson read in full, while `WebFetch` stays denied | To be observed at lesson 02 | 2026-12-22 |
| Force push forbidden | guardrail | Refuses `git push --force` / `--mirror` | Never rewrite shared history | — | 2026-12-13 |

## Later

| Tool | When to reconsider it |
|---|---|
| GitHub Actions continuous integration | At `v1.0`, when the repository becomes public and readers can propose changes (revised 2026-12-22), or if several people work on the project; without a GPU, ruff and most quick tests could run there (78 of 80 pass on the Jetson with the GPU hidden, 2026-12-17), not MuJoCo Warp on the GPU |

## Rejected

| Tool | Reason | Date |
|---|---|---|
| Sensor "Python syntax" (`py_compile` after each change) | Redundant: ruff, run after each change too, finds syntax errors (rule E9); it found nothing in two milestones. Removed by Antoine from `capteurs.json` | 2026-12-22 |
| Agent "beginner reader" for the lessons | `kit:critique`, Antoine's review and the review by people outside the project are enough (decided by Antoine) | 2026-12-22 |
| `WebFetch` on arxiv.org, to read the papers | Local PDFs downloaded by Antoine instead: no new right, no web page that could carry instructions (decided by Antoine) | 2026-12-22 |
| A script or skill for the full checks | `python -m pytest` and `python -m pytest -m heavy` at the root already run every lesson (D-020) | 2026-12-22 |
| A script for the trainings again of D-050 | A few commands written in `dev.md` with the task are enough | 2026-12-22 |
