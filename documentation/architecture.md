# Architecture

## Structure

Structure cible (D-009) ; la migration de `scripts/` vers `lessons/` est au backlog.

```
README.md                    présentation, état, sommaire, lien vers la dernière version (anglais)
INSTALL.md                   guide d'installation JAX + CUDA, Jetson et x86, Linux ou WSL2 (anglais)
GLOSSARY.md                  glossaire du tutoriel (anglais)
lessons/
  00-mujoco-jax-basics/      README.md (la leçon), code, modèles, requirements-*.txt, tests/
  01-reinforcement-learning/ README.md, pendule motorisé + PPO, requirements-*.txt, tests/
  02-biped-walking/          README.md, modèle, env, train.py, evaluate.py, policy.npz,
                             results/ (courbe, GIF, CSV), requirements-*.txt, tests/
documentation/               pilotage du projet (français)
checkpoints/, logs/, videos/ local, hors git
```

Structure actuelle :

```
models/                  modèles physiques MJCF
  pendule.xml            pendule passif
  pendule_motorise.xml   pendule avec moteur (pas encore utilisé)
  bipede.xml             bipède plan, 6 actionneurs
scripts/
  01_verifier_modele.py  charger un modèle et afficher ses dimensions
  02_simulation_cpu.py   simuler le pendule sur CPU
  03_mjwarp_batch.py     256 pendules en parallèle sur GPU (MuJoCo Warp)
  train_biped.py         entraînement PPO du bipède (MJX + JAX) et visualisation
  biped_policy.npz       dernière politique entraînée
documentation/           pilotage et documentation du projet
```

## Rôle de chaque partie

| Partie | Fait | Ne fait pas |
|---|---|---|
| `models/` | Décrit les corps, articulations, contacts, actionneurs et options de simulation | Pas de logique d'apprentissage ; les réglages du solveur pour le GPU sont dans `load_model()` |
| `scripts/01_` à `03_` | Étapes d'apprentissage de MuJoCo, chacune autonome | Ne servent pas à l'entraînement |
| `train_biped.py` — `MjxBiped` | Environnement en fonctions JAX pures : remise à zéro, pas de simulation, récompense, chute, remise à zéro automatique | Ne garde aucun état hors de `EnvState` |
| `train_biped.py` — réseau et PPO | MLP acteur/critique, Adam, GAE, perte PPO, collecte compilée | Pas de bibliothèque RL externe |
| `train_biped.py` — `NativeBiped` / `play` | Rejoue la politique dans MuJoCo natif avec le visualiseur | N'entraîne pas ; doit rester identique à `MjxBiped` pour l'observation, la remise à zéro et la chute |

## Procédures récurrentes

### Modifier le robot (`models/bipede.xml`)
1. Modifier le XML, puis vérifier qu'il se charge (commande dans `rules.md`, Source de vérité).
2. Si les articulations ou actionneurs changent : mettre à jour `JOINT_NAMES`, `ACTION_DIM`, `OBS_DIM`, `RESET_JOINTS` et `TARGET_HEIGHT` dans `train_biped.py`.
3. Ré-entraîner : l'ancienne politique n'est plus valable.

### Changer la récompense ou l'observation
1. Modifier `MjxBiped` **et** `NativeBiped` de la même façon (observation, remise à zéro, chute).
2. Noter l'expérience dans sa fiche `features/` : réglages, durée, résultats.

## Décisions

> Une ligne par décision qui engage la suite, numérotée et jamais renumérotée. Une décision qui change passe en « Remplacée par D-0nn » ; la nouvelle dit pourquoi.

| N° | Date | Décision | Raison | Écarté | Statut |
|---|---|---|---|---|---|
| D-001 | 2026-12-12 | Premier robot : bipède contraint au plan sagittal (3 DDL de base, 6 articulations) | Apprendre la marche sans gérer l'équilibre latéral | Humanoïde 3D complet d'emblée | Validée |
| D-002 | 2026-12-13 | Physique de l'entraînement sur GPU avec MJX ; collecte, GAE et PPO compilés par JAX | Des milliers d'environnements en parallèle, sans aller-retour CPU/GPU | MuJoCo natif sur CPU (première version), MuJoCo Warp (essayé sur le pendule) | Validée |
| D-003 | 2026-12-13 | Intégrateur `implicitfast` et 10 itérations de solveur, fixés dans `load_model()` | RK4 coûte 4 évaluations par pas, trop cher sur GPU | RK4 du XML | Validée |
| D-004 | 2026-12-12 | PPO écrit à la main en JAX, sans bibliothèque RL, pour la première explication du renforcement (leçons 01 et 02) | Comprendre l'algorithme en l'écrivant, et le montrer en entier au lecteur | Brax, Stable-Baselines, etc. | Validée (2026-12-13, cadrage) |
| D-005 | 2026-12-13 | Politique sauvegardée en `.npz` au même format pour MJX et MuJoCo natif | Rejouer dans le visualiseur natif ce qui a été appris sur GPU | Format propre à JAX | Validée |
| D-006 | 2026-12-13 | Pilotage du projet avec la méthode du kit `kit-projet` (`AGENTS.md`, `documentation/`) | Documenter chaque expérience et reprendre le travail d'une session à l'autre | Notes libres dans le README | Validée |
| D-007 | 2026-12-13 | Contenu public en anglais (README, leçons, commentaires, messages des scripts, commits) ; configuration et pilotage de l'IA en français | Le dépôt est un tutoriel ouvert à tous ; le porteur travaille avec Claude en français | Tout en français ; tout en anglais | Validée |
| D-008 | 2026-12-13 | Simulation GPU uniquement avec MJX, y compris pour le pendule (le script MuJoCo Warp sera converti) | Un seul moteur GPU à apprendre et à expliquer aux lecteurs | Garder MuJoCo Warp en comparaison | Validée |
| D-009 | 2026-12-13 | Un dossier autonome par leçon (`lessons/NN-nom/`), numéroté 00, 01, 02… : code, modèle, politique et résultats de la leçon y sont tous | Une leçon figée (RM-02) ne peut pas être cassée par l'évolution du robot ; le lecteur a tout au même endroit. Duplication de code assumée, la leçon dit ce qui change | Code commun partagé + étiquettes git par leçon | Validée |
| D-010 | 2026-12-13 | Réseau et optimiseur en JAX pur (MLP et Adam écrits à la main) pour les leçons 01 et 02 | Le lecteur voit ce que fait un optimiseur ; le code existe déjà | Flax et Optax (plus tard, avec une bibliothèque de renforcement) | Validée |
| D-011 | 2026-12-13 | Des fichiers de dépendances par leçon avec les versions exactes, un par plateforme si besoin (`requirements-jetson.txt`, `requirements-x86.txt`) ; un guide commun pour installer JAX avec CUDA sur Jetson et sur x86 | Une leçon figée doit rester installable alors que JAX et MuJoCo évoluent vite | Un seul fichier de dépendances pour tout le dépôt | Validée |
| D-012 | 2026-12-13 | Outils : rendu sans écran par `mujoco.Renderer` avec `MUJOCO_GL=egl`, GIF avec Pillow, courbes en CSV + matplotlib, tests avec pytest (JAX sur CPU, rapides avant commit, lourds en fin de jalon, dans `lessons/NN/tests/`), style avec ruff | Peu de dépendances, répandues, qui marchent sur ARM et x86 | imageio/ffmpeg pour les GIF, TensorBoard pour les courbes | Validée |
| D-013 | 2026-12-13 | Le dossier `scripts/` est migré dans `lessons/` puis supprimé ; la politique `biped_policy.npz` actuelle n'est pas publiée telle quelle | Une seule organisation ; la politique publiée est celle qui passe le protocole d'évaluation (RM-03) | Garder `scripts/` à côté | Validée |
| D-014 | à décider | Bibliothèque de renforcement après les leçons en JAX pur : Brax PPO (JAX, se branche directement sur MJX) ou PyTorch / Stable-Baselines3 (demande de passer les données de JAX à PyTorch à chaque pas, ce qui fait perdre l'intérêt du tout-GPU de MJX) | À étudier au moment de la leçon concernée | — | À confirmer |
| D-015 | 2026-12-13 | Entraînement et protocole d'évaluation dans MJX ; GIF et visualisation avec MuJoCo natif | Garder MJX (rapide, sur GPU) et l'affichage MuJoCo ; l'écart de physique entre les deux est accepté et surveillé (risque) | Un seul moteur de référence (MuJoCo natif sur CPU) pour les chiffres et le GIF | Validée (objection du relecteur critique écartée par Antoine) |
| D-016 | 2026-12-13 | Licence MIT pour tout le dépôt, y compris le texte des leçons, les images et les politiques | Une seule licence, simple | CC BY 4.0 pour le texte et les images (plus adaptée au contenu non logiciel) | À confirmer |
| D-017 | 2026-12-13 | Jalons gardés tels quels (pas de découpage du jalon 2) ; effort concentré au début du projet | Antoine prévoit beaucoup d'heures au début | Découper le jalon 2 en outils / critère atteint (objection du relecteur critique) | Validée |
| D-018 | 2026-12-13 | Les trois leçons de la première version sont rendues fonctionnelles sur la Jetson AGX Thor d'abord ; la compatibilité x86 (EQ-11) est traitée plus tard | Priorité d'Antoine : des leçons qui marchent avant le portage ; le PC x86 n'est pas encore installé | Vérifier les deux machines à chaque jalon | Validée (date et jalon de la compatibilité x86 à fixer, Q5) |
