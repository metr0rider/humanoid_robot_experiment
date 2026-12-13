# Questions en attente

> Questions dont la réponse appartient au responsable du projet, pas à la technique. L'IA ne tranche pas à sa place : elle les note ici et continue sur le reste.

## Q1 — Critère de réussite de la marche du bipède
**Contexte** : la récompense actuelle donne déjà un bonus pour rester debout immobile ; sans critère chiffré, on ne sait pas quand l'expérience est réussie.
**Questions** :
1. Quelle vitesse d'avancée et quelle durée sans chute visez-vous (par exemple 0,5 m/s pendant les 16 s d'un épisode) ?
2. La qualité de l'allure compte-t-elle (pas alternés, pas de glissade), ou seulement la distance ?
**Fiche concernée** : `documentation/features/entrainement-bipede-ppo-mjx.md`
**Identifiée le** : 2026-12-13
**Réponse** (2026-12-13, cadrage phase 3) : au moins 0,5 m/s en moyenne pendant les 16 s d'un épisode, sans tomber, en alternant les pieds (marche quasi humaine). Voir `cadrage.md` → Réussite.

## Q2 — Suite après le bipède plan
**Contexte** : le README parle de robots humanoïdes ; le projet a aujourd'hui un bipède en 2D.
**Questions** :
1. Prochaine étape visée : bipède 3D, humanoïde complet, modèle d'un robot réel ?
2. Une politique doit-elle un jour tourner sur un robot physique ?
**Fiche concernée** : aucune encore (cadrage)
**Identifiée le** : 2026-12-13
**Réponse** (2026-12-13, cadrage) : suite ouverte, choisie au fil du temps (robots plus complexes, autres exercices) ; pas de robot réel dans la première version. Voir `cadrage.md` → Première version.

## Q3 — Métriques personnelles de l'auteur
**Contexte** : en plus du protocole d'évaluation des leçons (RM-03), l'auteur veut suivre d'autres métriques pour lui-même.
**Questions** :
1. Lesquelles, et à quoi servent-elles ?
2. Faut-il les calculer pendant l'entraînement, pendant l'évaluation, ou les deux ?
**Fiche concernée** : outil d'évaluation (EF-08), à créer
**Identifiée le** : 2026-12-13
**Réponse** : (à compléter par Antoine, qui les expliquera)

## Q4 — Critère de marche plus précis
**Contexte** : le relecteur critique a montré que le critère actuel est contournable (un piétinement ou une marche très accroupie passeraient ; « pieds alternés » sans seuil). Antoine veut l'affiner tranquillement, plus tard, ensemble.
**Questions** :
1. Seuils de chute figés (hauteur du bassin, inclinaison) et hauteur moyenne minimale du bassin ?
2. Nombre minimal de pas alternés par épisode, et interdiction des phases où les deux pieds sont en l'air ?
**Fiche concernée** : leçon 02 (jalon 2)
**Identifiée le** : 2026-12-13
**Réponse** : (à traiter au jalon 2)

## Q5 — Quand traiter la compatibilité x86 ?
**Contexte** : D-018 reporte la compatibilité x86 (EQ-11) après les trois leçons sur la Jetson. Le cadrage prévoyait de la vérifier avant la v1.0.
**Questions** :
1. La v1.0 attend-elle la compatibilité x86, ou sort-elle « Jetson seulement » avec un jalon 4 « compatibilité x86 » ensuite ?
**Fiche concernée** : `documentation/features/verification-gpu-jax.md` (le script servira aussi sur le PC)
**Identifiée le** : 2026-12-13
**Réponse** : (à compléter)
