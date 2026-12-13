# Environnement de développement

## Prérequis

- Linux avec GPU NVIDIA et CUDA (développé sur NVIDIA Jetson, aarch64).
- Un environnement virtuel Python avec JAX installé pour CUDA (le plugin CUDA de JAX doit correspondre à la version de CUDA de la machine).
- `mujoco` et `mujoco-mjx` (testé avec MuJoCo 3.17.0 et JAX 0.12.0.1) ; `mujoco-warp` et `warp-lang` pour `03_mjwarp_batch.py`.
- Un affichage graphique pour `--render` (bureau local, X11 forwarding ou bureau distant).

## Variables d'environnement

Aucune.

## Commandes courantes

Toutes les commandes se lancent **depuis la racine du dépôt**, avec le Python de l'environnement virtuel JAX (noté `python`).

```bash
# Installer (dans l'environnement virtuel, JAX CUDA déjà présent)
uv pip install mujoco mujoco-mjx numpy

# Activer le hook git du projet (une fois par clone)
git config core.hooksPath .githooks

# Étapes d'apprentissage MuJoCo
python scripts/01_verifier_modele.py
python scripts/02_simulation_cpu.py
python scripts/03_mjwarp_batch.py

# Entraîner le bipède (écrase scripts/biped_policy.npz)
python scripts/train_biped.py --train --steps 20000000

# Regarder la politique entraînée
python scripts/train_biped.py --render
```

Options d'entraînement : `--num-envs` (1024), `--rollout` (64), `--minibatch` (8192), `--epochs` (5), `--learning-rate` (3e-4), `--gamma` (0.99), `--gae-lambda` (0.95), `--log-interval` (5), `--seed` (1).

## Plugin Claude Code « kit »

Facultatif, pour les commandes `/kit:…` de `CLAUDE.md` (une fois par poste) :

```bash
git clone https://github.com/Moise-ALI/kit-projet <dossier>
claude plugin marketplace add <dossier>
claude plugin install kit@kit-projet --scope user
```

## Contrôles

Déclarés dans `documentation/capteurs.json` :

```bash
# Syntaxe d'un fichier Python modifié
python3 -m py_compile scripts/train_biped.py
```

## Tests

Aucun test automatique pour l'instant. La vérification se fait en lançant les scripts et en lisant leur sortie (récompense moyenne, longueur des épisodes). Ajouter `pytest` et `ruff` est au backlog.
