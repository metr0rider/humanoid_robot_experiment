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
| `.githooks/pre-commit` | git hook | Runs ruff and the quick tests before each commit | A mistake is seen before it reaches GitHub, also in Antoine's commits (D-028) | An unused import and a broken README link were both refused | 2026-12-17 |
| `ruff` (from `uvx` or pip, version in `ruff.toml`) | linter, sensor | Common mistakes in the Python code (`ruff.toml`) | Clean code for readers who learn from it | First run: 1 finding in 17 files, fixed | 2026-12-17 |
| ruff and quick tests (`avant_commit`) | sensor | The same two checks before a commit made by the assistant, and at `/kit:validate` | The kit only triggers them for the assistant | Each command tried; needs Claude Code started from the active environment | 2026-12-17 |
| Force push forbidden | guardrail | Refuses `git push --force` / `--mirror` | Never rewrite shared history | — | 2026-12-13 |

## Later

| Tool | When to reconsider it |
|---|---|
| GitHub Actions continuous integration | If several people work on the project; without a GPU, ruff and most quick tests could run there (78 of 80 pass on the Jetson with the GPU hidden, 2026-12-17), not MuJoCo Warp on the GPU |

## Rejected

| Tool | Reason | Date |
|---|---|---|
