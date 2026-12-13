# Contexte du projet

## Description

Dépôt d'expérimentation personnel pour apprendre la simulation physique avec MuJoCo et l'apprentissage par renforcement avec JAX, en vue de faire marcher des robots humanoïdes. Il progresse par étapes : pendule simulé sur CPU, simulation en lot sur GPU, puis un bipède plan entraîné par PPO entièrement sur GPU (MJX). Chaque expérience doit documenter son objectif, sa méthode, sa mise en œuvre et ses résultats (`features/`).

## Technologies

- Python 3 (scripts autonomes, sans paquet ni tests pour l'instant).
- MuJoCo 3.x natif (`mujoco`) : chargement des modèles, simulation CPU, visualiseur.
- MJX (`mujoco.mjx`) : la même physique écrite en JAX, vectorisée sur GPU, utilisée pour l'entraînement.
- JAX avec CUDA : réseau de neurones, PPO, compilation XLA.
- MuJoCo Warp (`mujoco_warp`, `warp`) : essai de simulation en lot sur GPU (pendule seulement), à remplacer par MJX (D-008).
- Prévus (D-012) : Pillow (GIF), matplotlib (courbes), pytest (tests), ruff (style).
- NumPy : sauvegarde de la politique (`.npz`).
- Matériel : NVIDIA Jetson AGX Thor (Linux aarch64, GPU CUDA) ; vérification sur PC x86_64 avec GPU NVIDIA (EQ-11).

## Fonctionnement global

Entraînement du bipède (`scripts/train_biped.py --train`) :
1. Chargement de `models/bipede.xml`, réglage du solveur pour le GPU, transfert vers MJX.
2. 1024 environnements remis à zéro en parallèle (`vmap`), chacun avec une petite perturbation de posture.
3. Collecte : 64 pas par environnement (`lax.scan`), une action toutes les 4 étapes physiques (50 Hz), remise à zéro automatique des épisodes terminés.
4. Avantages par GAE, puis mise à jour PPO (5 passes, mini-lots de 8192) ; tout est compilé, sans aller-retour CPU/GPU.
5. Journal toutes les 5 mises à jour et sauvegarde de la politique dans `scripts/biped_policy.npz`.

Visualisation (`--render`) : la politique est rejouée dans MuJoCo natif avec le visualiseur, car MJX n'affiche rien.

## Données

| Objet | Où il vit | Rôle |
|---|---|---|
| Modèles MJCF | `models/pendule.xml`, `pendule_motorise.xml`, `bipede.xml` | Description physique des systèmes simulés |
| Politique entraînée | `scripts/biped_policy.npz` | Poids de l'acteur et du critique (17→128→128→6 / →1) et `log_std` ; écrasée à chaque sauvegarde |
| Observation du bipède | calculée dans `train_biped.py` | 17 valeurs : hauteur, inclinaison et vitesses du bassin, 6 angles et 6 vitesses articulaires |
| Journal MuJoCo | `MUJOCO_LOG.TXT` (créé par MuJoCo en cas d'erreur) | Erreurs du moteur, par exemple fenêtre impossible à ouvrir |

Aucune donnée personnelle.

## Points critiques / pièges

- Les scripts `01_` à `03_` construisent le chemin des modèles depuis le dossier courant (`os.getcwd()`) : les lancer **depuis la racine du dépôt**. `train_biped.py`, lui, trouve les modèles à partir de son propre emplacement.
- `bipede.xml` déclare l'intégrateur RK4, mais `load_model()` le remplace par `implicitfast` avec 10 itérations de solveur : le comportement simulé est celui de `load_model()`, pas celui du XML seul.
- Le bipède est contraint au plan sagittal (glissières x et z, rotation de tangage) : il ne peut pas tomber sur le côté.
- Modifier les articulations, actionneurs ou l'observation change `OBS_DIM`/`ACTION_DIM` : l'ancienne `biped_policy.npz` devient incompatible.
- La première mise à jour inclut la compilation XLA (environ une minute) : le débit affiché au début n'est pas représentatif.
- `--render` ouvre une fenêtre : sans affichage (session SSH), MuJoCo échoue avec « could not create window » (voir `MUJOCO_LOG.TXT`).
- Lancer `train_biped.py` sans option alors qu'une politique existe ne fait rien.
- La fin d'épisode par limite de temps (800 pas) est traitée comme une chute dans le GAE (pas d'estimation de la suite).
