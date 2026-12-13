# Fonctionnalité : Entraînement PPO d'un bipède plan avec MJX

**Statut** : ✅ Terminé (première version) — résultats à documenter
**Priorité** : haute
**Jalon** : hors jalon (antérieur au cadrage)
**Exigences couvertes** : EQ-04 et EQ-05 à appliquer aux prochaines expériences
**Dépend de** : `decouverte-mujoco-pendule.md`

## Description

Un bipède plan (`models/bipede.xml`, 9 degrés de liberté, 6 moteurs) apprend à se tenir debout et à avancer, par PPO écrit en JAX. La physique tourne avec MJX sur GPU, 1024 environnements en parallèle ; la politique se regarde ensuite dans le visualiseur MuJoCo natif.

## Objectif

Obtenir une politique qui fait avancer le bipède sans tomber, et disposer d'une chaîne d'entraînement rapide pour les expériences suivantes.

## Fichiers impactés

- `models/bipede.xml`
- `scripts/train_biped.py`
- `scripts/biped_policy.npz`

## Comportement attendu

- Observation (17) : hauteur, inclinaison, vitesses x/z/tangage du bassin, 6 angles et 6 vitesses articulaires, limitées à ±10.
- Action (6) : commandes moteur dans [-1, 1], appliquées pendant 4 pas de 5 ms (50 Hz).
- Récompense : `droit × hauteur × (0,5 + 1,5 × vitesse avant limitée à [-0,5 ; 1,5])` − 0,015 × ‖action‖² − 0,05 × vitesse de tangage² ; −10 en cas de chute ou de divergence.
- Chute : bassin sous 0,5 m ou inclinaison au-delà de 0,7 rad pendant 3 pas de suite ; épisode limité à 800 pas (16 s).

### Cas limites

- Simulation qui diverge (`nan`) : l'épisode se termine avec la pénalité.
- `--render` sans affichage : échec « could not create window ».

## Critères d'acceptation

| N° | Critère | Preuve | État |
|---|---|---|---|
| 1 | L'entraînement tourne sur GPU et sauvegarde une politique | `biped_policy.npz` présent, `log_std` entre −1,0 et −0,4 (l'exploration a diminué) | ✅ constaté le 2026-12-13 |
| 2 | Le bipède avance sans tomber pendant un épisode complet | Mesure à définir (voir `questions.md` Q1) | ⬜ à prouver |

## Notes / Décisions

- Première version en MuJoCo natif sur CPU (commit `941d85a`), convertie vers MJX (commit `9c935af`) : D-002, D-003, D-005.
- La commande, la graine, la durée et les chiffres de l'entraînement qui a produit `biped_policy.npz` n'ont pas été notés (EQ-04).
- Pistes d'amélioration relevées à l'analyse du code : voir le backlog de `pilotage/tasks.md`.
