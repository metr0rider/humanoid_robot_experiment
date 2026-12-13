# Project documentation

This folder is versioned with the code. It has two readers: a person who discovers the project, and the AI assistant that works on it (see `AGENTS.md` at the root).

Some headings keep a French keyword in parentheses, for example `## In progress (En cours)`. The Claude Code plugin "kit" (see `third-party-notices.md`) finds sections by these keywords: keep them when editing a heading.

## Understand the project

| File | Content |
|---|---|
| `cadrage.md` | Project scoping: why this project, what the first version contains, the milestones |
| `context.md` | What the project is for, how it works, its pitfalls |
| `architecture.md` | Code organization, role of each part, decisions taken and why |
| `dev.md` | Install, run, test |
| `rules.md` | What is forbidden and mandatory in this project |
| `garde-fous.json` | Guardrails, the rules that must never be broken: protected files, forbidden commands (edited by hand only) |
| `capteurs.json` | Sensors, the automatic checks: commands run after an edit and before a commit (edited by hand only) |
| `features/` | One sheet per feature or experiment: goal, method, acceptance criteria and their proofs, results, decisions |
| `questions.md` | Questions waiting for an answer |
| `outillage.md` | The tools set up to work with an AI (skills, agents, MCP, plugins) and why |

## Follow the work

| File | Content |
|---|---|
| `pilotage/tasks.md` | Current task, open bugs, backlog |
| `pilotage/history.md` | One line per finished task |
| `pilotage/inbox/` | Rough ideas, before they become a sheet |
| `pilotage/archive/` | Details of finished tasks and bugs, by year |

Rule: each piece of information lives in one place only; elsewhere, link to it.
