# Règles — lire avant toute modification

## Interdictions absolues

- Coder sans avoir lu `documentation/pilotage/tasks.md` (risque de hors-périmètre).
- Créer une logique en double : vérifier qu'une fonction ne le fait pas déjà.
- Écrire un secret (mot de passe, clé, jeton) dans le code ou dans `documentation/`.
- Écraser `scripts/biped_policy.npz` (lancer un entraînement) sans l'accord de la personne : c'est le seul exemplaire de la politique entraînée.
- Écrire dans une leçon un chiffre, une courbe ou un GIF qui ne vient pas d'une exécution réelle (RM-08 de `cadrage.md`).
- Publier une leçon rédigée par l'IA sans la relecture et l'accord d'Antoine.
- Ajouter un service payant ou une dépendance à un service en ligne (budget zéro).
- Écrire un chemin propre à une machine dans le code ou la documentation versionnés.

## Obligations

- Respecter les exigences de qualité de `documentation/cadrage.md` (`EQ-`) dans chaque changement.
- Cocher les étapes dans `documentation/pilotage/tasks.md` au fur et à mesure, pas à la fin.
- Noter toute décision d'architecture non triviale dans `documentation/architecture.md` (Décisions).
- Mettre à jour `documentation/context.md` si un comportement global change.
- Commits selon la section « Organisation git » ci-dessous.
- Chaque expérience d'apprentissage a sa fiche dans `features/` : objectif, réglages (commande complète, graine), durée, résultats chiffrés, conclusion.
- **Langue** : tout ce que voit un lecteur du dépôt est en anglais (README, leçons, commentaires du code, messages des scripts, messages de commit). La configuration et le pilotage pour l'IA (`AGENTS.md`, `CLAUDE.md`, `documentation/`, `.claude/`) restent en français, comme les échanges avec Claude (décision D-007).
- Une leçon vit dans son propre dossier `lessons/NN-nom/` et ne dépend d'aucune autre leçon (D-009) ; une leçon est figée à partir de la v1.0, puis dès sa publication, sauf bug, information manquante ou mise à jour de sécurité, signalés dans la leçon (RM-02).
- Chaque leçon a ses fichiers de dépendances avec les versions exactes, par plateforme si besoin (D-011), et ses tests dans `lessons/NN/tests/` : rapides avant commit, lourds en fin de jalon.
- Chaque nouveau terme technique d'une leçon est ajouté à `GLOSSARY.md` (RM-06).
- Garder `MjxBiped` et `NativeBiped` identiques pour l'observation, la remise à zéro et la condition de chute.

## Organisation git

Les conventions de commit sont vérifiées par le hook git `.githooks/commit-msg`, pour tout le monde, une fois activé dans le clone (`git config core.hooksPath .githooks`, voir `dev.md`) ; il ne se contourne pas (`--no-verify`) et ne se modifie qu'à la main.

- Hébergement : GitHub (`metr0rider/humanoid_robot_experiment`)
- Branche principale : `main` — non protégée
- Manière de travailler : directement sur la branche principale
- Messages de commit : Conventional Commits — `<type>(<portée>): <description>`, description en anglais à l'impératif (« add », « fix »), 72 caractères au plus, corps qui dit pourquoi, ligne `Réf :` vers la fiche et les exigences
- Noms de branche : libres (non vérifiés)
- Types autorisés : ceux du kit (`feat fix docs style refactor perf test build ci chore revert`)
- Portées suggérées : `modeles`, `pendule`, `bipede`, `ppo`, `pilotage`
- Intégration continue : aucune ; les contrôles `avant_commit` en tiennent lieu

## Environnements et déploiement

- Environnements : local (Jetson, et PC x86 pour vérifier) ; publication sur GitHub
- Livraison : à chaque fin de jalon, push sur `main`, étiquette `v*` (`v0.1`, `v0.2`, `v1.0`…) et Release GitHub ; faits par Antoine (l'IA ne pousse pas, profil encadré)
- Retour arrière : revenir à l'étiquette précédente
- Pas de déploiement vers un robot réel (hors première version)

## Lisibilité — le projet doit rester maintenable sans IA

Un développeur qui découvre le projet doit pouvoir s'y retrouver seul, avec `documentation/architecture.md` et `documentation/features/`, sans passer par une IA.
- **Noms explicites** (variables, fonctions, fichiers, classes) : ils disent ce que c'est ou ce que ça fait. Pas d'abréviations obscures.
- **Fonctions courtes**, une seule responsabilité ; sortir tôt plutôt qu'empiler les `if` imbriqués.
- **Le simple plutôt que le malin** : pas d'astuce, pas d'abstraction « pour plus tard », pas de dépendance pour dix lignes.
- **Suivre le style du code existant** (organisation, nommage, commentaires en anglais, D-007) plutôt que d'en introduire un nouveau.
- **Commentaires sur le pourquoi**, pas sur le quoi : choix physique ou numérique non évident, contournement, choix surprenant.
- **Pas de code mort**, de logique en double, ni de TODO sans tâche associée.
- Test de fin : quelqu'un qui ouvre ce fichier pour la première fois comprend-il ce qu'il fait en deux minutes ?

## Source de vérité

Les modèles MJCF de `models/` décrivent les robots ; `scripts/train_biped.py` en dépend par `JOINT_NAMES`, `ACTION_DIM`, `OBS_DIM`, `RESET_JOINTS`, `TARGET_HEIGHT`, et par `load_model()` qui remplace l'intégrateur et les itérations du solveur.

Après toute modification d'un fichier de `models/`, depuis la racine du dépôt :

1. Vérifier que le modèle se charge : `python -c "import mujoco; m = mujoco.MjModel.from_xml_path('models/bipede.xml'); print(m.nq, m.nv, m.nu)"` (remplacer par le fichier modifié).
2. Pour `bipede.xml` : mettre à jour les constantes de `train_biped.py` listées ci-dessus si les articulations, actionneurs ou la posture changent.
3. Pour `bipede.xml` : un entraînement court (`python scripts/train_biped.py --train --steps 1000000`, avec accord car il écrase la politique) doit tourner sans valeur `nan` dans le journal.

## Autonomie de l'IA

Appliquée par Claude Code au niveau du projet (`.claude/settings.json`, versionné). Toute autre IA respecte ces règles de la même façon.

- Profil : encadré
- Écriture : dossier du projet seulement
- Lecture : dossier du projet seulement (plus les fichiers du plugin kit) ; jamais les dossiers d'identifiants
- Fichiers du projet : modifiés sur accord, à chaque fois
- Commandes : sur accord, à chaque fois
- Git : lecture seule (état, historique, différences) ; la personne fait elle-même les commits — jamais de réécriture de l'historique partagé
- Dépendances : interdit (installation et téléchargement faits par la personne)
- Déploiement : sans objet

## Garde-fous (règles inviolables)

Les règles qu'aucune session ne doit pouvoir enfreindre sont déclarées dans `documentation/garde-fous.json` : fichiers protégés et commandes interdites, chacun avec sa raison. Avec Claude Code, le plugin kit **refuse** l'action avant qu'elle ait lieu ; toute autre IA et toute personne doivent les respecter de la même façon.

Ce fichier ne se modifie qu'à la main, par une personne : une IA propose la règle, elle ne l'écrit pas.

## Périmètre

Chaque tâche a un périmètre dans `documentation/pilotage/tasks.md`. Une modification hors périmètre qui semble nécessaire :
1. la signaler dans la réponse ;
2. créer une tâche (`/kit:bug` ou `/kit:feature`) ;
3. continuer la tâche en cours sans dévier.
