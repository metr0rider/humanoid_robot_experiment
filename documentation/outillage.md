# Outillage du projet

> **À quoi sert ce fichier** : la liste des outils mis en place pour travailler sur ce projet avec une IA (skills, sous-agents, serveurs MCP, plugins, capteurs, garde-fous, intégration continue), pourquoi chacun, et ce qui a été écarté.
> **Qui le remplit** : `/kit:outiller`, avec l'accord du responsable du projet.
> **Quand le mettre à jour** : à chaque ajout ou retrait d'outil ; relu en fin de jalon pour retirer ce qui ne sert plus.

## En place

| Outil | Type | Rôle | Pourquoi (besoin) | Preuve (avec / sans, en une ligne) | Depuis |
|---|---|---|---|---|---|
| Plugin `kit` (dépôt `kit-projet`) | plugin | Commandes `/kit:…`, garde-fous et capteurs appliqués | Méthode de pilotage du projet | À constater après les premières tâches | 2026-12-13 |
| `.githooks/commit-msg` | hook git | Vérifie le format Conventional Commits | Historique lisible | Un commit « essai » est refusé | 2026-12-13 |
| Syntaxe Python (`py_compile`) | capteur | Vérifie chaque fichier `.py` modifié | Attraper une erreur de syntaxe avant de lancer un long entraînement | À constater | 2026-12-13 |
| Interdiction du push forcé | garde-fou | Refuse `git push --force` / `--mirror` | Ne jamais réécrire l'historique partagé | — | 2026-12-13 |

## Plus tard

| Outil | Quand le reconsidérer |
|---|---|
| `pytest` en capteur `avant_commit` | Dès que les premiers tests existent (EQ-01) |
| `ruff` en capteur `apres_modification` | Quand il est installé dans l'environnement virtuel |
| Intégration continue GitHub Actions | Si le projet est mené à plusieurs ; sans GPU, seuls les tests CPU y tourneraient |

## Écartés

| Outil | Raison | Date |
|---|---|---|
