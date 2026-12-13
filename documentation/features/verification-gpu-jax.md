# Fonctionnalité : Vérification de JAX et MJX sur GPU

**Statut** : 🔵 À faire
**Priorité** : haute
**Jalon** : 1 — Fondations + leçon 00
**Exigences couvertes** : EF-02 (installation, étape de vérification), EQ-06 (message clair), EQ-04 (versions notées)
**Dépend de** : aucune (première tâche du jalon 1)

## Description

Un petit script, en anglais, qui vérifie qu'une installation est prête pour le tutoriel : JAX voit un GPU NVIDIA, un calcul compilé tourne dessus, et MJX simule un modèle MuJoCo sur ce GPU. Il affiche la plateforme et les versions utiles. Il sert deux fois : à Antoine pour valider la Jetson AGX Thor, puis au lecteur comme dernière étape du guide d'installation. Le même script servira plus tard à valider le PC x86 (D-018).

## Objectif

Valider la Jetson avant les leçons, et donner au lecteur un moyen simple de savoir si son installation marche, avant de lancer une leçon.

## État constaté sur la Jetson (2026-12-13)

Relevé à la main, sans le script, dans l'environnement virtuel existant :

| Élément | Valeur |
|---|---|
| Carte | NVIDIA Jetson AGX Thor Developer Kit |
| JetPack / L4T | 7.2.2 / R39.2.2 |
| CUDA (nvcc) | 13.2 |
| GPU, pilote | NVIDIA Thor, 595.113 |
| Python | 3.12.3 |
| JAX / jaxlib / plugin | 0.12.0.1 / 0.12.0.1 / `jax-cuda13-plugin` 0.12.0.1 |
| MuJoCo / MJX | 3.17.0 / 3.17.0 |
| `jax.devices()` | `[CudaDevice(id=0)]`, backend `gpu` |

PC x86 (plus tard, D-018) : AMD Ryzen 7 7700X, NVIDIA RTX 4070 Ti ; JAX pas encore installé.

## Fichiers impactés

- `check_setup.py` (racine du dépôt, nouveau)
- `tests/test_check_setup.py` (racine, nouveau)
- `documentation/dev.md` (commande de vérification, matériel)
- `documentation/context.md` (matériel exact)

Aucune logique existante ne fait ce travail : `train_biped.py` affiche le backend JAX au début de l'entraînement, mais seulement après avoir chargé et compilé tout le reste.

## Comportement attendu

Le script, lancé sans option :
1. affiche la plateforme (système, architecture, Python) et les versions (JAX, jaxlib, MuJoCo, MJX, NumPy) ;
2. affiche les appareils vus par JAX et vérifie qu'au moins un est un GPU ;
3. compile et exécute un petit calcul (`jit` + `vmap`) sur le GPU et vérifie le résultat ;
4. charge un petit modèle MuJoCo, le transfère vers MJX et fait quelques pas de simulation en lot (`vmap` sur plusieurs mondes) sur le GPU ; vérifie que l'état est fini (pas de `nan`) ;
5. termine par une ligne claire `OK: …` et le code de sortie 0, ou `FAILED: …` avec la cause et une piste, et un code de sortie non nul.

### Cas limites

- JAX installé sans plugin CUDA, ou GPU absent : JAX retombe sur le CPU sans erreur ; le script doit le détecter et échouer avec un message qui renvoie au guide d'installation.
- `JAX_PLATFORMS=cpu` forcé : même cas, échec explicite.
- MuJoCo ou MJX absent : échec explicite qui dit quel paquet manque.
- Première compilation lente : le script prévient qu'elle peut prendre quelques secondes.
- Pas d'écran : le script n'ouvre aucune fenêtre.

## Questions ouvertes

- [x] 1. Emplacement : à la racine, `check_setup.py`, utilisé par `INSTALL.md` pour toutes les leçons (aucune leçon n'en dépend, D-009 respectée).
- [x] 2. Rendu sans écran (EGL) : tâche à part (`rendu-sans-ecran-egl`).
- [x] 3. Affichage seul, pas de fichier de rapport.
- [x] 4. PC x86 : Ryzen 7 7700X + RTX 4070 Ti, pas encore installé ; sa validation est reportée (D-018).

## Critères d'acceptation

> La fonctionnalité est terminée quand chaque critère a sa preuve.

| N° | Critère | Preuve | État |
|---|---|---|---|
| 1 | Sur la Jetson AGX Thor, le script affiche plateforme et versions, voit le GPU, réussit le calcul JAX et la simulation MJX, et sort avec `OK` et le code 0 | Recette : lancer le script sur la Jetson, coller la sortie dans cette fiche | ⬜ à prouver |
| 2 | Sans GPU (`JAX_PLATFORMS=cpu`), le script sort avec `FAILED`, un message qui renvoie au guide d'installation, et un code non nul (EQ-06) | Test automatique `tests/test_check_setup.py` (pytest) qui lance le script avec `JAX_PLATFORMS=cpu` | ⬜ à prouver |
| 3 | Le script, ses messages et ses commentaires sont en anglais (D-007) ; il passe ruff | Relecture ; `ruff check` si installé, sinon `python3 -m py_compile` | ⬜ à prouver |
| 4 | Le matériel exact et les versions de la Jetson sont notés dans `documentation/dev.md` et `context.md` | Relecture | ⬜ à prouver |

Exigences sans objet pour cette fiche : EQ-02 (aucun secret manipulé), EQ-13 (aucune image).

## Plan d'implémentation

- [ ] Étape 1 — Écrire `check_setup.py` (anglais, sans dépendance à `models/` : le modèle de test est un petit MJCF écrit dans le script) : plateforme et versions, appareils JAX et présence d'un GPU, calcul `jit` + `vmap` vérifié, simulation MJX en lot (`vmap` sur 64 mondes, 100 pas) avec contrôle `nan`, ligne finale `OK` / `FAILED` et code de sortie. Contrôle : `python3 -m py_compile` (capteur), `ruff check` si installé (critère 3).
- [ ] Étape 2 — Lancer `check_setup.py` sur la Jetson et coller la sortie dans « Notes » (critère 1).
- [ ] Étape 3 — Écrire `tests/test_check_setup.py` : lance le script dans un sous-processus avec `JAX_PLATFORMS=cpu` et vérifie `FAILED`, le renvoi au guide d'installation et un code non nul. **Prérequis à faire par Antoine** : installer pytest dans le venv (`uv pip install pytest`), l'IA n'installant rien (profil encadré).
- [ ] Étape 4 — Lancer le test (critère 2).
- [ ] Étape 5 — Noter le matériel et les versions de la Jetson dans `dev.md` (commande `python check_setup.py`) et `context.md` (critère 4).

## Notes / Décisions
