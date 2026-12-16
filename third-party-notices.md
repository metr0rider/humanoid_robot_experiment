# Third-party notices

## kit-projet

- **Source**: https://github.com/Moise-ALI/kit-projet (branch `main`, commit `a5d9da0d005803b78bd4831fd9d53e3b8634e167`, plugin version 3.0.1)
- **Author**: Moïse Ali
- **License**: MIT (full text below)
- **Retrieved on**: 2026-12-13

The management of this project (`AGENTS.md`, `CLAUDE.md`, `documentation/`, `.githooks/`) is based on the templates in the `skills/init-projet/modeles/` folder of that repository, and on the method described in `skills/init-projet/` (how to fill in the files, git conventions, autonomy profiles, mapping to the settings of Claude Code).

### Files taken from it

| File in this project | Original file in kit-projet | Use |
|---|---|---|
| `AGENTS.md` | `skills/init-projet/modeles/AGENTS.md` | Adapted to the project |
| `CLAUDE.md` | `skills/init-projet/modeles/CLAUDE.md` | Adapted (points to this file) |
| `documentation/README.md` | `skills/init-projet/modeles/documentation/README.md` | Adapted (without `modules/`) |
| `documentation/cadrage.md` | `skills/init-projet/modeles/documentation/cadrage.md` | Adapted; quality requirements taken from `skills/cadrage/exigences-par-defaut.md` |
| `documentation/context.md` | `skills/init-projet/modeles/documentation/context.md` | Filled in |
| `documentation/architecture.md` | `skills/init-projet/modeles/documentation/architecture.md` | Filled in |
| `documentation/dev.md` | `skills/init-projet/modeles/documentation/dev.md` | Filled in; plugin installation instructions taken from the kit's `README.md` |
| `documentation/rules.md` | `skills/init-projet/modeles/documentation/rules.md` | Filled in; git and autonomy sections based on `skills/init-projet/git.md` and `autonomie.md` |
| `documentation/questions.md` | `skills/init-projet/modeles/documentation/questions.md` | Filled in |
| `documentation/outillage.md` | `skills/init-projet/modeles/documentation/outillage.md` | Filled in |
| `documentation/garde-fous.json` | `skills/init-projet/modeles/garde-fous.exemple.json` | Rules specific to the project; forced-push rule taken from `skills/init-projet/reglages.md` |
| `documentation/capteurs.json` | `skills/init-projet/modeles/capteurs.exemple.json` | Python check taken from `skills/init-projet/capteurs.md` |
| `documentation/features/_template.md` | `skills/init-projet/modeles/documentation/features/_template.md` | Copied, then translated into English |
| `documentation/features/decouverte-mujoco-pendule.md`, `entrainement-bipede-ppo-mjx.md` | `skills/init-projet/modeles/documentation/features/_template.md` | Sheets filled in from the template |
| `documentation/pilotage/tasks.md` | `skills/init-projet/modeles/documentation/pilotage/tasks.md` | Filled in |
| `documentation/pilotage/history.md` | `skills/init-projet/modeles/documentation/pilotage/history.md` | Filled in from `git log` |
| `documentation/pilotage/inbox/README.md` | `skills/init-projet/modeles/documentation/pilotage/inbox/README.md` | Copied, then translated into English |
| `documentation/pilotage/archive/README.md` | `skills/init-projet/modeles/documentation/pilotage/archive/README.md` | Copied, then translated into English |
| `.githooks/commit-msg` | `skills/init-projet/modeles/githooks/commit-msg` | Copied; setting `BRANCHES_TYPEES=non` |
| `.gitattributes` | `.gitattributes` and `skills/init-projet/git.md` | Adapted |
| `.claude/settings.json` | `skills/init-projet/reglages.md` (supervised profile, "encadré") | Built from the rules described there |

The `_template/kit-projet/` folder is a local clone of that repository, kept for reference and ignored by git.

### License

```
MIT License

Copyright (c) 2026 Moïse Ali

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
