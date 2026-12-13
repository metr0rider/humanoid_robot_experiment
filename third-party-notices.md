# Avis concernant les composants tiers

## kit-projet

- **Source** : https://github.com/Moise-ALI/kit-projet (branche `main`, commit `a5d9da0d005803b78bd4831fd9d53e3b8634e167`, version du plugin 3.0.1)
- **Auteur** : Moïse Ali
- **Licence** : MIT (texte complet ci-dessous)
- **Récupéré le** : 2026-12-13

Le pilotage du projet (`AGENTS.md`, `CLAUDE.md`, `documentation/`, `.githooks/`) reprend les modèles du dossier `skills/init-projet/modeles/` de ce dépôt, ainsi que la méthode décrite dans `skills/init-projet/` (règles de remplissage, conventions git, profils d'autonomie, correspondance avec les réglages de Claude Code).

### Fichiers récupérés

| Fichier du projet | Fichier d'origine dans kit-projet | Usage |
|---|---|---|
| `AGENTS.md` | `skills/init-projet/modeles/AGENTS.md` | Adapté au projet |
| `CLAUDE.md` | `skills/init-projet/modeles/CLAUDE.md` | Adapté (renvoi vers ce fichier) |
| `documentation/README.md` | `skills/init-projet/modeles/documentation/README.md` | Adapté (sans `modules/`) |
| `documentation/cadrage.md` | `skills/init-projet/modeles/documentation/cadrage.md` | Adapté ; exigences de qualité tirées de `skills/cadrage/exigences-par-defaut.md` |
| `documentation/context.md` | `skills/init-projet/modeles/documentation/context.md` | Rempli |
| `documentation/architecture.md` | `skills/init-projet/modeles/documentation/architecture.md` | Rempli |
| `documentation/dev.md` | `skills/init-projet/modeles/documentation/dev.md` | Rempli ; instructions d'installation du plugin tirées du `README.md` du kit |
| `documentation/rules.md` | `skills/init-projet/modeles/documentation/rules.md` | Rempli ; sections git et autonomie selon `skills/init-projet/git.md` et `autonomie.md` |
| `documentation/questions.md` | `skills/init-projet/modeles/documentation/questions.md` | Rempli |
| `documentation/outillage.md` | `skills/init-projet/modeles/documentation/outillage.md` | Rempli |
| `documentation/garde-fous.json` | `skills/init-projet/modeles/garde-fous.exemple.json` | Règles propres au projet ; règle de push forcé tirée de `skills/init-projet/reglages.md` |
| `documentation/capteurs.json` | `skills/init-projet/modeles/capteurs.exemple.json` | Capteur Python tiré de `skills/init-projet/capteurs.md` |
| `documentation/features/_template.md` | `skills/init-projet/modeles/documentation/features/_template.md` | Copié tel quel |
| `documentation/features/decouverte-mujoco-pendule.md`, `entrainement-bipede-ppo-mjx.md` | `skills/init-projet/modeles/documentation/features/_template.md` | Fiches remplies à partir du modèle |
| `documentation/pilotage/tasks.md` | `skills/init-projet/modeles/documentation/pilotage/tasks.md` | Rempli |
| `documentation/pilotage/history.md` | `skills/init-projet/modeles/documentation/pilotage/history.md` | Rempli depuis `git log` |
| `documentation/pilotage/inbox/README.md` | `skills/init-projet/modeles/documentation/pilotage/inbox/README.md` | Copié tel quel |
| `documentation/pilotage/archive/README.md` | `skills/init-projet/modeles/documentation/pilotage/archive/README.md` | Copié tel quel |
| `.githooks/commit-msg` | `skills/init-projet/modeles/githooks/commit-msg` | Copié ; réglage `BRANCHES_TYPEES=non` |
| `.gitattributes` | `.gitattributes` et `skills/init-projet/git.md` | Adapté |
| `.claude/settings.json` | `skills/init-projet/reglages.md` (profil encadré) | Construit à partir des règles décrites |

Le dossier `_template/kit-projet/` est un clone local du dépôt, gardé pour consultation et ignoré par git.

### Licence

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
