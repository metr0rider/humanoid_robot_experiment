# Project tooling

> **What this file is for**: the list of tools set up to work on this project with an AI (skills, subagents, MCP servers, plugins, sensors, guardrails, continuous integration), why each one, and what was rejected.
> **Who fills it in**: `/kit:outiller`, with the agreement of the project owner.
> **When to update it**: at every tool added or removed; reread at the end of each milestone to remove what is no longer used.

## In place

| Tool | Type | Role | Why (need) | Proof (with / without, in one line) | Since |
|---|---|---|---|---|---|
| Plugin `kit` (repository `kit-projet`) | plugin | `/kit:…` commands, guardrails and sensors enforced | Project management method | To be observed after the first tasks | 2026-12-13 |
| `.githooks/commit-msg` | git hook | Checks the Conventional Commits format | Readable history | A commit "essai" is refused | 2026-12-13 |
| Python syntax (`py_compile`) | sensor | Checks each changed `.py` file | Catch a syntax error before starting a long training run | To be observed | 2026-12-13 |
| Force push forbidden | guardrail | Refuses `git push --force` / `--mirror` | Never rewrite shared history | — | 2026-12-13 |

## Later

| Tool | When to reconsider it |
|---|---|
| `pytest` as an `avant_commit` sensor | Now that the first tests exist (EQ-01) |
| `ruff` as an `apres_modification` sensor | When it is installed in the virtual environment |
| GitHub Actions continuous integration | If several people work on the project; without a GPU, only CPU tests would run there |

## Rejected

| Tool | Reason | Date |
|---|---|---|
