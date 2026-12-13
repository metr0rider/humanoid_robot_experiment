# Fonctionnalité : Découverte de MuJoCo avec un pendule

**Statut** : ✅ Terminé
**Priorité** : normale
**Jalon** : hors jalon (antérieur au cadrage)
**Exigences couvertes** : aucune (apprentissage)
**Dépend de** : aucune

## Description

Premières étapes avec MuJoCo : écrire un modèle MJCF de pendule, le charger, le simuler sur CPU, puis simuler 256 pendules en parallèle sur GPU avec MuJoCo Warp.

## Objectif

Comprendre le cycle modèle → données → pas de simulation, et vérifier que la simulation en lot sur le GPU de la Jetson fonctionne.

## Fichiers impactés

- `models/pendule.xml`, `models/pendule_motorise.xml`
- `scripts/01_verifier_modele.py`, `scripts/02_simulation_cpu.py`, `scripts/03_mjwarp_batch.py`

## Comportement attendu

- `01` affiche le nombre de corps, d'articulations, de degrés de liberté, de géométries et le pas de temps.
- `02` simule 5 s à partir de 0,6 rad et affiche l'angle et la vitesse toutes les 0,5 s.
- `03` simule 256 pendules (angles initiaux de 0,2 à 1,0 rad) pendant 500 pas sur `cuda:0` et affiche l'angle du premier et du dernier.

### Cas limites

Les scripts doivent être lancés depuis la racine du dépôt (chemins construits avec `os.getcwd()`).

## Critères d'acceptation

| N° | Critère | Preuve | État |
|---|---|---|---|
| 1 | Les trois scripts tournent sans erreur depuis la racine | Recette : les lancer (`dev.md`) | ⬜ à prouver (pas de trace écrite des essais) |

## Notes / Décisions

- `pendule_motorise.xml` est prêt mais aucun script ne l'utilise encore.
- MuJoCo Warp a ensuite été mis de côté au profit de MJX pour l'entraînement (D-002).
