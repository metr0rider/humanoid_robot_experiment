@AGENTS.md

## Avec Claude Code (plugin kit)

Ces commandes viennent du plugin Claude Code « kit » (dépôt `kit-projet`, voir `third-party-notices.md`) ; il s'installe une fois par poste (`documentation/dev.md`).

| Commande | Quand |
|---|---|
| `/kit:cadrage` | Cadrer le projet : première version, jalons ; à réviser à chaque fin de jalon |
| `/kit:start` | Point complet : où en est-on ? (un résumé est donné tout seul à l'ouverture) |
| `/kit:feature <nom>` | Nouvelle fonctionnalité ou expérience (fiche + questions, puis plan) |
| `/kit:continue` | Reprendre l'étape suivante de la tâche en cours |
| `/kit:validate` | Contrôle avant de clore (critères prouvés, relecteur critique indépendant) |
| `/kit:finish` | Clore la tâche : historique, archive, suite |
| `/kit:livrer` | Fin de jalon : vérification d'ensemble, relectures, notes de version |
| `/kit:bug <symptôme>` | Déclarer un bug (diagnostic + plan, pas de code avant validation) |
| `/kit:fix <quoi>` | Petit correctif direct, tracé dans l'historique |
| `/kit:outiller [besoin]` | Créer un skill ou un agent propre au projet quand un besoin revient, testé avant d'être gardé |

Brouillon d'idée : déposer un `.md` libre dans `documentation/pilotage/inbox/`, puis `/kit:feature <nom>`.
