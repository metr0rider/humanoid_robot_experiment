# Cadrage du projet — cahier des charges

> **À quoi sert ce fichier** : le « pourquoi » et le « jusqu'où » du projet. Chaque fonctionnalité ou expérience se rattache à une exigence et à un jalon d'ici ; ce qui n'y figure pas n'est pas dans le projet.
> **Qui le remplit** : `/kit:cadrage`, par un entretien avec le responsable du projet, qui le valide.
> **Quand le mettre à jour** : à la fin de chaque jalon, et quand une demande sort du périmètre. Les numéros (`EF-`, `EQ-`, `RM-`) ne se réattribuent jamais : une exigence abandonnée est barrée avec sa raison.

## État du cadrage

<!-- Coché au fil de l'entretien : permet de le reprendre là où il s'était arrêté. -->
Taille : moyen — Profondeur : complète — Type : données ou IA (apprentissage par renforcement en simulation) + script ou automatisation — Responsable : Antoine, porteur du projet — Profil : à l'aise en apprentissage par renforcement (PyTorch, Stable-Baselines3), débutant en MuJoCo et JAX

- [x] 1. Vision
- [x] 2. Utilisateurs et parcours
- [x] 3. Réussite
- [x] 4. Périmètre de la première version
- [x] 5. Données
- [x] 6. Règles métier
- [x] 7. Exigences de qualité
- [x] 8. Contraintes et environnement
- [x] 9. Choix techniques (décisions dans `architecture.md`)
- [x] 10. Risques et jalons

## Pourquoi ce projet

Projet d'apprentissage personnel : découvrir MuJoCo et JAX en entraînant, par apprentissage par renforcement, des robots humanoïdes et d'autres types de robots en simulation. Le porteur connaît déjà bien l'apprentissage par renforcement, PyTorch et Stable-Baselines3, mais pas MuJoCo ni JAX.

Il manque aujourd'hui un tutoriel clair et progressif pour apprendre MuJoCo et l'entraînement de robots (humanoïdes ou autres) par renforcement. Le dépôt doit donc servir aussi de **tutoriel en anglais** : chaque étape est expliquée précisément, pour que toute personne qui reprend le dépôt voie ce qui a été fait, le comprenne, et puisse apprendre à son tour.

Déclencheur : du temps disponible et l'envie d'explorer ce domaine. Pas de date imposée.

## Parties prenantes

| Qui | Rôle dans le projet |
|---|---|
| Antoine | Seul développeur ; décide, écrit le code et les explications, valide le cadrage |
| Lecteurs du dépôt public | Débutants complets (ni renforcement, ni MuJoCo, ni JAX) qui veulent découvrir l'entraînement de robots ; lisent, et rejouent s'ils ont un GPU NVIDIA |

## Utilisateurs

| Type d'utilisateur | Ce qu'il veut accomplir | Fréquence et contexte |
|---|---|---|
| Lecteur débutant | Comprendre comment on entraîne un robot en simulation, **sans connaître** l'apprentissage par renforcement, MuJoCo ni JAX | Lecture sur GitHub, à son rythme ; sans GPU NVIDIA, il doit tout comprendre et voir les résultats rien qu'en lisant |
| Lecteur qui pratique | Installer l'environnement et rejouer les leçons | Poste avec GPU NVIDIA (CUDA) |
| Auteur (Antoine) | Explorer MuJoCo et JAX, puis écrire une leçon sur ce qui a marché | Seul, sur une Jetson, selon son temps libre |

## Parcours

### Parcours du lecteur
1. Il arrive sur le README : ce qu'est le projet, ce qui a déjà été fait, le sommaire des leçons.
2. S'il le souhaite, il suit le guide d'installation (GPU NVIDIA requis pour exécuter) ; sinon, il continue en lecture seule.
3. Il suit les leçons. Chaque leçon est un exercice pour le robot : la première est la marche, les suivantes des tâches plus complexes. Le modèle du robot peut se compliquer d'une leçon à l'autre.
4. Chaque leçon se comprend sans rien exécuter : explications, code commenté, résultats montrés.
5. À la fin, il comprend à peu près comment fonctionne l'entraînement d'un robot par renforcement avec MuJoCo et JAX.

### Parcours de l'auteur
1. Il explore une idée (nouveau robot, nouvelle tâche, nouvelle technique).
2. Quand ça marche, il écrit la leçon qui explique ce qu'il a fait, en anglais.

### Langue
- **En anglais** : tout ce que voit un lecteur (README, leçons, commentaires du code, messages des scripts, messages de commit).
- **En français** : la configuration et le pilotage pour l'IA (`AGENTS.md`, `CLAUDE.md`, `documentation/`, `.claude/`) et les échanges avec Claude.

## Réussite

- **Apprentissage de l'auteur** : il a construit, avec l'aide de Claude, un modèle MuJoCo de robot, un environnement MJX et un entraînement par renforcement complet (réseau de neurones, récompense, algorithme), et sait en expliquer chaque partie lors de sa relecture des leçons (objectif personnel, non mesuré).
- **Leçons lisibles** : un débutant (ni renforcement, ni MuJoCo, ni JAX) comprend à peu près tout d'une leçon en la lisant, sans rien exécuter. Vérification : liste de contrôle à la relecture (chaque terme défini au premier usage et dans `GLOSSARY.md`, aucune notion utilisée avant d'être expliquée) ; Antoine relit tout avant publication.
- **Leçon 02, la marche** : le bipède avance à au moins 0,5 m/s en moyenne pendant un épisode complet de 16 s, sans tomber, en alternant les pieds (marche quasi humaine). Mesure proposée : évaluation sur 10 épisodes avec des graines différentes, au moins 9 réussis ; alternance vérifiée par les contacts des pieds avec le sol (chaque pied quitte le sol à tour de rôle) ; la vidéo sert d'illustration. Ce critère reste contournable (piétinement, marche accroupie) : il sera précisé plus tard (Q4).

## Exigences fonctionnelles

| N° | Exigence (« qui peut faire quoi ») | Jalon |
|---|---|---|
| EF-01 | Un lecteur peut savoir, depuis le README, ce qu'est le projet, ce qui a été fait, et trouver le sommaire des leçons | 1 |
| EF-02 | Un lecteur équipé d'un GPU NVIDIA peut installer l'environnement en suivant un guide pas à pas | 1 |
| EF-03 | Un lecteur peut apprendre les bases de MuJoCo et de JAX (modèle MJCF, simulation, `jit`, `vmap`, simulation en lot sur GPU avec MJX), l'environnement de travail et les méthodes du tutoriel avec la leçon 00, sur l'exemple du pendule | 1 |
| EF-04 | Un lecteur qui ne connaît pas l'apprentissage par renforcement peut en comprendre les notions (agent, observation, action, récompense, politique, PPO) avec la leçon 01, où un pendule motorisé apprend par PPO (`pendule_motorise.xml`) | 3 |
| EF-05 | Un lecteur peut comprendre, avec la leçon 02, comment le bipède 2D apprend à marcher : modèle du robot, environnement MJX, récompense, réseau, entraînement | 3 |
| EF-06 | Un lecteur peut voir les résultats de chaque leçon sans rien exécuter : chiffres, courbes d'apprentissage, vidéo ou GIF du robot | 1 (leçon 00), 3 (leçons 01 et 02) |
| EF-07 | Un lecteur équipé d'un GPU NVIDIA peut relancer l'entraînement et l'évaluation de chaque leçon et obtenir des résultats comparables ; une option réduit le nombre d'environnements parallèles pour les GPU à mémoire limitée | 3 |
| EF-08 | L'auteur peut évaluer une politique sur plusieurs épisodes et vérifier les critères de réussite (vitesse, chute, alternance des pieds) | 2 |
| EF-09 | L'auteur peut enregistrer une vidéo du robot sans écran, sur la Jetson | 2 |

## Règles métier

| N° | Règle | Exemple |
|---|---|---|
| RM-01 | Chaque leçon suit la même structure. Sections obligatoires : *Goal*, *Concepts*, *Results*, *Going further*. Sections si applicable : *The robot*, *The environment*, *Training*, *What went wrong* | La leçon 02 explique la récompense dans *The environment* et montre le GIF dans *Results* |
| RM-02 | Une leçon est figée à partir de la v1.0 (première version), puis dès sa publication pour les leçons suivantes : son code, son modèle et sa politique ne changent plus. Seules exceptions : un bug découvert après coup, une information manquante, ou une mise à jour de sécurité d'une dépendance ; la correction est signalée dans la leçon | Le bipède devient plus complexe pour la leçon 04 : la leçon 02 garde son propre modèle et sa politique |
| RM-03 | Les résultats publiés suivent le protocole d'évaluation : 10 épisodes, graines 0 à 9, politique déterministe (action moyenne, sans bruit d'exploration), dans l'environnement MJX utilisé pour l'entraînement ; le GIF est rendu avec MuJoCo natif (D-015) | « 9/10 épisodes sans chute, vitesse moyenne 0,62 m/s » |
| RM-04 | Chaque résultat publié est reproductible approximativement (pas à l'identique : le calcul parallèle sur GPU et la variabilité de l'apprentissage ne le garantissent pas) : la leçon donne la commande exacte, la graine, les versions de MuJoCo et JAX, le matériel et la durée d'entraînement | `python lessons/02-biped-walking/train.py --seed 1 --steps 20000000` sur Jetson AGX Thor, versions de MuJoCo et JAX du `requirements` de la leçon, 25 min |
| RM-05 | Le critère de réussite d'une leçon est fixé avant de l'écrire et vérifié par le protocole d'évaluation (RM-03) | Leçon 02 : ≥ 0,5 m/s, sans chute sur 16 s, pieds alternés, au moins 9 épisodes sur 10 |
| RM-06 | Chaque terme technique est défini à sa première apparition dans une leçon et figure dans le glossaire du tutoriel (`GLOSSARY.md`) | « *Policy*: the neural network that turns an observation into motor commands » |
| RM-07 | Les métriques personnelles de l'auteur (à préciser, Q3) peuvent être calculées en plus, mais ne sont pas nécessaires aux leçons | — |
| RM-08 | Les leçons rédigées en premier jet par l'IA sont relues et validées par Antoine avant publication ; tout chiffre, courbe ou GIF d'une leçon vient d'une exécution réelle, jamais d'une estimation | Le tableau *Results* de la leçon 02 est copié de la sortie du protocole d'évaluation |

## Exigences de qualité

Exigences par défaut des types « tous projets », « données ou IA » et « script ou automatisation » du kit. Une exigence retirée reste barrée avec la raison et la décision.

| N° | Exigence | Comment on la vérifie |
|---|---|---|
| EQ-01 | Les fonctions de l'environnement (récompense, chute, observation, remise à zéro) et du PPO (GAE, perte) sont couvertes par des tests automatisés | Tests rapides (petites tailles) avant chaque commit ; tests lourds (compilation MJX, entraînement court) en fin de jalon. Les tests vivent dans chaque leçon (`lessons/NN/tests/`) |
| EQ-02 | Aucun secret dans le code, la configuration versionnée, les journaux ni la documentation | Relecture avant commit |
| EQ-03 | Les dépendances sont connues (versions notées) et sans vulnérabilité connue au moment de la publication de la leçon | Fichier de dépendances versionné ; `pip-audit` avant publication |
| EQ-04 | Les résultats d'une expérience sont mesurés et rejouables : commande complète, graine, versions, durée, récompense moyenne et longueur d'épisode notées dans sa fiche | Relecture de la fiche ; relancer la commande donne des chiffres du même ordre |
| EQ-05 | Toute modification de l'environnement ou de l'algorithme est évaluée avant et après sur la même mesure | Comparaison chiffrée dans la fiche |
| EQ-06 | Les erreurs (simulation qui diverge, modèle introuvable, affichage absent) donnent un message clair | Recette |
| EQ-07 | Les entrées des scripts (options, fichiers de modèle, politique) sont vérifiées avant traitement ; un entraînement n'écrase pas une politique existante sans le vouloir | Tests sur des entrées invalides ; recette |
| EQ-08 | Un script relancé avec les mêmes options et la même graine donne un résultat du même ordre (EQ-10), sans effet en double (rien d'écrasé sans le vouloir) | Test d'une seconde exécution |
| EQ-09 | Le journal d'exécution d'un entraînement est lisible et conservé (réglages, progression, résultat final) | Recette |
| EQ-10 | Reproductibilité approximative (RM-04), repère : en relançant une leçon, la vitesse moyenne est à ±10 % de la valeur publiée et le nombre d'épisodes réussis est le même à 1 près | Relance de l'entraînement et du protocole d'évaluation, comparaison avec la leçon |
| EQ-11 | Le code tourne sur les deux architectures : ARM + GPU NVIDIA (Jetson) et x86_64 + GPU NVIDIA (Linux) ; le guide d'installation couvre les deux. **Reporté** (D-018) : les jalons 1 à 3 visent la Jetson seule ; la compatibilité x86 se traite après | Entraînement complet sur la Jetson AGX Thor ; sur le PC x86 (Ryzen 7 7700X, RTX 4070 Ti) : `check_setup.py`, évaluation de la politique fournie et entraînement court sans `nan` |
| EQ-12 | La durée d'entraînement n'est pas limitée, mais chaque leçon indique la durée réelle sur la Jetson et fournit la politique pré-entraînée, pour visualiser et évaluer sans réentraîner | Relecture de la leçon ; la visualisation et l'évaluation marchent avec la politique fournie |
| EQ-13 | Chaque image, courbe et GIF a un texte alternatif qui le décrit, et les résultats importants sont aussi écrits en texte | Relecture de la leçon |

Sans objet pour ce projet : authentification (aucun compte), données sensibles (aucune), disponibilité (le dépôt GitHub suffit).

## Données

Aucune donnée personnelle. Les données du projet sont les artefacts des expériences ; ce qui compte à garder, c'est **le code et les résultats** de chaque leçon.

| Artefact | Où | Règle |
|---|---|---|
| Modèles de robot (MJCF) | dépôt git | Versionnés avec la leçon qui les utilise |
| Politique finale d'une leçon (`.npz`, ~150 Ko) | dépôt git | Une par leçon, jamais écrasée ensuite |
| Politiques intermédiaires (checkpoints) | local (`checkpoints/`), hors git | Jetables |
| Journal brut d'un entraînement de référence | dépôt git en CSV s'il reste petit (quelques Ko), sinon local | Facultatif |
| Courbe d'apprentissage finale (image) | dépôt git | Une par entraînement de référence ; suffit normalement |
| GIF du robot | dépôt git, courts et compressés (2 Mo au plus chacun) | Affichés dans le README et les leçons |
| Vidéos complètes | local (`videos/`), hors git | Publication possible plus tard (Releases GitHub ou YouTube) |

Sauvegarde : le dépôt GitHub suffit.

## Première version

**Contient** : le README, le guide d'installation, la leçon 00 (bases MuJoCo et JAX sur le pendule, tout en MJX), la leçon 01 (introduction au renforcement), la leçon 02 (marche du bipède 2D) avec ses résultats montrés ; les outils d'évaluation et de vidéo qu'elles demandent (EF-01 à EF-09).

**Ne contient pas** (exclu volontairement, pour ne pas y revenir à chaque discussion) :
- l'humanoïde 3D et les autres robots plus complexes (leçons suivantes) ;
- un robot réel ;
- une version Google Colab ou une exécution sans GPU (le lecteur sans GPU lit seulement) ;
- une bibliothèque Python installable (les leçons restent des scripts) ;
- une traduction française du tutoriel ;
- MuJoCo Warp (tout passe en MJX, décision D-008).

**Après la première version** : pas encore défini ; les leçons suivantes seront choisies au fil du temps, chacune comme un nouvel exercice pour le robot.

## Contraintes

- **Délai** : aucune date imposée. Rythme irrégulier, quelques heures par semaine en moyenne ; beaucoup d'heures au début du projet, moins ensuite.
- **Budget** : zéro. Pas de service payant ni de GPU dans le cloud ; GitHub gratuit.
- **Matériel** : NVIDIA Jetson AGX Thor (ARM + GPU) pour le travail et les entraînements complets, PC personnel x86 + GPU NVIDIA pour vérifier (EQ-11) ; modèle de GPU du PC et version de JetPack à noter dans `INSTALL.md`. Lecteurs : Linux ou WSL2 (JAX avec CUDA ne tourne pas sous Windows natif).
- **Technologies imposées** : Python, MuJoCo/MJX, JAX.
- **Bibliothèques de renforcement** : la première explication du renforcement est écrite à la main (PPO en JAX), pour que le lecteur voie tout l'algorithme. Ensuite, des bibliothèques comme PyTorch ou Stable-Baselines3 pourront être utilisées (compatibilité avec MJX à étudier, voir Risques).
- **Licences** : MIT pour tout le dépôt (code, extraits, modèles MJCF, politiques, texte, images, GIF), à confirmer (D-016) ; crédits mentionnant l'usage de Claude.
- **Usage de l'IA** : le README indique que le projet est réalisé avec l'aide d'un agent Claude, pour gagner en efficacité. Claude rédige un premier jet des leçons ; Antoine les relit et les modifie avant publication.
- **Maintenance** : Antoine, seul.
- **Systèmes extérieurs** : GitHub uniquement.

## Jalons

> Un jalon se termine par quelque chose qu'on peut montrer ou utiliser. Un seul jalon « en cours » à la fois. La fin visée est une estimation (quelques heures par semaine, rythme irrégulier), corrigée à chaque fin de jalon.

| N° | Jalon | Ce qu'on pourra montrer à la fin | Exigences | Fin visée / réelle | État |
|---|---|---|---|---|---|
| 1 | Fondations + leçon 00 | JAX et MJX vérifiés sur le GPU de la Jetson (`check_setup.py`) ; README, guide d'installation testé sur la Jetson, leçon 00 publiée (environnement, méthodes, pendule en MJX), tests et ruff en place : premier parcours complet d'un lecteur | EF-01, EF-02, EF-03 | 2027-01-17 | 🔵 À faire |
| 2 | Le bipède marche | Outils d'évaluation (protocole RM-03) et de GIF, mesure de référence, puis un bipède qui passe le critère de la leçon 02, avec son GIF | EF-08, EF-09 | 2027-03-14 (incertain) | 🔵 À faire |
| 3 | Leçons 01 et 02 publiées — première version | Introduction au renforcement et leçon de la marche rédigées, relues, vérifiées sur la Jetson | EF-04, EF-05, EF-06, EF-07 | 2027-04-25 | 🔵 À faire |

Les exigences de qualité (EQ-01 à EQ-13) s'appliquent à chaque jalon. Les dates supposent beaucoup d'heures au début du projet. Les leçons ne sont figées qu'à la v1.0 (RM-02).

**Tester un jalon** : exécution sur la Jetson (le PC x86 viendra plus tard, D-018), tests pytest et ruff, relecture « débutant » de chaque leçon publiée, protocole d'évaluation pour les résultats.
**Livrer un jalon** : push sur `main` par Antoine, étiquette de version et Release GitHub (`v0.1` jalon 1, `v0.2` jalon 2, `v1.0` première version) ; retour arrière par l'étiquette précédente. Le README renvoie à la dernière version publiée, car `main` contient du travail en cours.

## Risques et inconnues

| Risque ou inconnue | Ce qu'on fait pour le lever, et quand |
|---|---|
| Le bipède n'atteint pas le critère, surtout l'alternance des pieds (la récompense actuelle ne la favorise pas) | Jalon 2, en premier : mesure de référence, puis travail sur la récompense ; si ça bloque, révision du critère par une décision notée |
| Le rendu sans écran (EGL) ne marche pas sur la Jetson AGX Thor | Essai dès le jalon 1 ; secours : rendu logiciel OSMesa |
| L'installation de JAX + CUDA diffère entre Jetson (ARM) et PC x86 | Reporté (D-018) : `check_setup.py` servira à valider le PC quand la compatibilité x86 sera traitée |
| Temps disponible irrégulier | Jalons courts, chacun montrable seul ; dates revues à chaque fin de jalon |
| Une leçon pour débutant complet demande beaucoup de texte | Premier jet par Claude, relu et modifié par Antoine (RM-08) |
| JAX et MuJoCo évoluent vite, une leçon figée peut ne plus s'installer | Versions exactes par leçon (D-011) |
| Écart de physique entre MJX (entraînement, évaluation) et MuJoCo natif (GIF) : un GIF qui ne reflète pas les chiffres | Comparer quelques épisodes dans les deux moteurs au jalon 2 ; le dire dans la leçon si l'écart est visible (D-015) |
| Critère de marche contournable (piétinement, marche accroupie) | À préciser ensemble au jalon 2 (Q4) |
| MuJoCo Warp prend peut-être de l'importance face à MJX | Vérifier l'état des deux avant de figer les leçons à la v1.0 (D-008) |
| Lecteurs sous Windows ou avec un petit GPU | Guide « Linux ou WSL2 » ; option pour réduire le nombre d'environnements parallèles (EF-07) |
| Bibliothèque de renforcement pour la suite (Brax PPO ou SB3, compatibilité avec MJX) | Décision D-014, avant la leçon qui en a besoin (après la première version) |

## Glossaire

| Terme | Définition |
|---|---|
| MJX | Réécriture de MuJoCo en JAX, qui simule des milliers d'environnements en parallèle sur GPU |
| PPO | Proximal Policy Optimization : algorithme d'apprentissage par renforcement qui limite l'écart entre deux politiques successives |
| GAE | Generalized Advantage Estimation : estimation de l'avantage de chaque action à partir des récompenses et du critique |
| Politique | Le réseau qui transforme une observation en commandes moteur |
| Plan sagittal | Le plan avant/arrière et haut/bas : le bipède ne peut ni tourner ni tomber sur le côté |
| Leçon | Un exercice pour le robot, expliqué pour un débutant, avec son code, son modèle, sa politique et ses résultats ; figée une fois publiée |
| Épisode | Une tentative du robot, de la remise à zéro jusqu'à la chute ou la limite de temps (16 s pour la leçon 02) |
| Graine | Nombre qui fixe le tirage aléatoire, pour rejouer une expérience |
| Protocole d'évaluation | La façon unique de mesurer une politique pour publier ses résultats (RM-03) |
| Politique déterministe | La politique utilisée sans bruit d'exploration : elle donne toujours la même action pour la même observation |
| Checkpoint | Politique intermédiaire sauvegardée pendant un entraînement |
