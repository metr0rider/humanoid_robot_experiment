# Tâches

> Fichier COURT (< 150 lignes), relu à chaque session. Le détail des tâches et bugs terminés part dans la fiche `features/` ou dans `archive/AAAA.md` lors de `/kit:finish`.

## 🟡 En cours

<!-- Une seule tâche à la fois. Format :
- <Titre> — voir `documentation/features/<nom>.md`
  - [ ] Étape 1 — …
-->

## 🐛 Bugs ouverts

<!-- Format :
- [ ] 🐛 <titre court> — identifié le AAAA-MM-JJ — priorité: haute|normale|basse
  - Symptôme :
  - Fichiers probables :
  - Plan : 1. … 2. …
-->

## 🔵 Backlog (priorisé)

### Jalon 1 — Fondations + leçon 00
- [ ] Vérification de JAX et MJX sur GPU — jalon: 1 — priorité: haute — dépend de: rien — EQ-11 — voir `documentation/features/verification-gpu-jax.md`
- [ ] Mettre en place `lessons/` (avec `tests/` dans chaque leçon) et `GLOSSARY.md` — jalon: 1 — priorité: haute — D-009, RM-06
- [ ] Leçon 00 : environnement, méthodes, bases MuJoCo et JAX sur le pendule, scripts `01`–`03` migrés et convertis en MJX, messages en anglais — jalon: 1 — EF-03, EF-06 — D-007, D-008, D-013
- [ ] Guide d'installation `INSTALL.md` (JAX + CUDA sur la Jetson ; x86 et WSL2 plus tard, D-018), testé sur la Jetson — jalon: 1 — EF-02
- [ ] README en anglais : présentation, état, sommaire, lien vers la dernière version, crédits (Claude), licence (D-016) — jalon: 1 — EF-01
- [ ] Fichiers de dépendances par leçon et par plateforme, versions exactes, `pip-audit` — jalon: 1 — D-011, EQ-03
- [ ] pytest (tests rapides) + ruff, puis capteurs `avant_commit` (à ajouter à la main dans `capteurs.json`) — jalon: 1 — EQ-01
- [ ] Rendu sans écran (EGL) sur la Jetson — jalon: 1 — priorité: haute — risque du cadrage — fiche `rendu-sans-ecran-egl` à créer

### Jalon 2 — Le bipède marche
- [ ] Outil d'évaluation dans MJX : protocole RM-03, vitesse, chutes, alternance des pieds (contacts) — jalon: 2 — EF-08 — D-015
- [ ] Rendu GIF sans écran (MuJoCo natif, ≤ 2 Mo) et courbes (CSV + matplotlib) ; comparer quelques épisodes MJX / natif — jalon: 2 — EF-09, EQ-09 — D-015
- [ ] Mesure de référence de la politique actuelle — jalon: 2 — EQ-05
- [ ] Séparer fin par chute et fin par limite de temps dans le GAE — jalon: 2
- [ ] Récompense qui favorise l'alternance des pieds et une vraie marche ; préciser le critère ensemble (Q4) — jalon: 2 — RM-05
- [ ] Limiter les collisions aux contacts avec le sol (vitesse MJX) — jalon: 2
- [ ] Initialiser la dernière couche de l'acteur à petite échelle — jalon: 2 — priorité: basse
- [ ] Vérifier les options et ne pas écraser une politique sans le vouloir ; option pour réduire `--num-envs` documentée — jalon: 2 — EQ-07, EF-07

### Jalon 3 — Leçons 01 et 02 (première version)
- [ ] Leçon 01 : introduction au renforcement, pendule motorisé appris par PPO (`pendule_motorise.xml`) ; premier jet Claude, relecture Antoine — jalon: 3 — EF-04
- [ ] Leçon 02 : la marche du bipède, résultats du protocole, GIF, courbe — jalon: 3 — EF-05, EF-06
- [ ] Vérification sur la Jetson : entraînement complet, reproductibilité EQ-10 — jalon: 3 — EF-07
- [ ] Vérifier l'état de MJX et de MuJoCo Warp avant de figer les leçons — jalon: 3 — D-008
- [ ] Livraison `v1.0` (`/kit:livrer`), leçons figées — jalon: 3

### Hors première version
- [ ] Compatibilité x86 (PC Ryzen 7 7700X + RTX 4070 Ti) : installation, `check_setup.py`, évaluation et entraînement court de chaque leçon, guide x86/WSL2 — EQ-11 — D-018, Q5
- [ ] Choisir la bibliothèque de renforcement pour la suite (D-014)
- [ ] Confirmer la licence (D-016)
- [ ] Métriques personnelles de l'auteur, une fois Q3 répondue

## ✅ Terminées récemment

| Date | Tâche |
|---|---|
| 2026-12-12 | Découverte de MuJoCo avec un pendule (CPU puis GPU) |
| 2026-12-12 | Bipède plan et PPO en JAX, physique MuJoCo native |
| 2026-12-13 | Conversion de l'entraînement du bipède vers MJX |
| 2026-12-13 | Mise en place du pilotage du projet (kit-projet) |
| 2026-12-13 | Cadrage du projet (10 phases) |
