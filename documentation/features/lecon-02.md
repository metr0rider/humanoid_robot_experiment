# Feature: Lesson 02, the text: a 2D biped learns to walk

**Status**: 🟡 In progress
**Priority**: normal
**Milestone**: 3 — Lessons 01 and 02 published, first version
**Requirements covered**: EF-05, EF-06, EF-10 (lesson); RM-01 (structure), RM-03 (protocol), RM-04 (command, seed, versions, hardware, duration), RM-05 (walking criterion), RM-06 (glossary), RM-08 (first draft by Claude, reviewed by Antoine; every number from a real run; papers read in full), EQ-10 (reproducibility rate, D-050), EQ-12 (provided policies, ends the exception of D-041), EQ-13 (alt texts, results written as text)
**Depends on**: none left. The section *References* (`features/section-references.md`) and lesson 01 (`features/lecon-01.md`), which lesson 02 continues, are done. The code, the presets and the gallery are done (`features/portage-bipede.md`, `reglages-recompense.md`, `evaluation-bipede.md`, `galerie-comportements.md`, milestone 2).

## Description

Write the text of lesson 02: how the 2D biped learns to walk with the PPO of lesson 01, what is new compared with the pendulum (the robot, its 17 observed numbers and 6 motors, the fall, the reward and its terms, the mirror loss, the presets, the measure of a walk), and the gallery of five behaviours from named presets: fall, stand, limp, walk, run. Give the reference weights of the five behaviours in the lesson, their GIFs and the learning curve, the failures met while the gallery was built, and the papers the methods come from, each read in full.

## Goal

A reader who has done lesson 01 understands how the biped learns to walk (EF-05): the model of the robot, its MuJoCo Warp environment, the reward, the network, PPO written by hand in PyTorch, the training; and where the methods come from (mirror loss, parallel training on the GPU, rewards of the steps and of the gaits). Without running anything, they see the results (EF-06) and the five behaviours, with what changes between them (EF-10). With the weights given, they watch and measure each behaviour without training (EQ-12).

## What exists already

- `lessons/02-biped-walking/`: `biped.py` (`train`, `render`; `--preset`, `--save-at`), `biped_env.py` (17 observed numbers, 6 motors, reward and its settings `RewardSettings`, fall `FallSettings`, the two kinds of end), `ppo.py` (the one of lesson 01, 128 neurons per layer, `after_update`; the mirror loss), `evaluate.py` (protocol RM-03, every measure of the walk, `--behaviour`, `--native`, `--compare`), `plot.py`, `make_gif.py`, `biped.xml`, `presets/` (`stand`, `limp`, `walk`, `run`, and `trot-in-place`), tests (391 quick, 30 heavy), dependency files.
- `README.md` of the lesson: Goal and The robot in a few lines; Concepts, Results and Going further say "Being written".
- `features/galerie-comportements.md` and `galerie-comportements/`: every try of the gallery with its command, seed, duration, evaluation, often a GIF; `final/`: the three or more final seeds of each preset. Seeds published (decisions of Antoine, 2026-12-22): `stand` seed 2, `limp` seed 3, `walk` seed 4, `run` seed 5, `fall` the stage at 2 % of the walk. GIFs of 6 s in `final/` (stand 0.29 MB, limp 1.13, walk 1.16, run 1.16).
- `features/portage-bipede.md`, `reglages-recompense.md`, `evaluation-bipede.md`: the port, the terms of the reward, the measures of the walk, with their numbers. `context.md`: the ways the reward was gamed.
- `pilotage/inbox/state-of-the-art-humanoid-walking.md`: the literature search of 2026-12-22 (abstracts only); the PDFs are in `pilotage/inbox/papers/`. Already read in full for lesson 01: PPO, GAE, Rudin 2021, Heess 2017, Radosavovic 2024, SAC, Seo 2025.
- Lesson 01: `tests/test_readme_code.py` (pieces of code checked against their files, D-052), the pattern to copy (a lesson does not import another one, D-009).
- D-041: lesson 02 gives no reference weights for now; temporary exception to EQ-12, lifted when the lesson is written.

## Impacted files

- `lessons/02-biped-walking/README.md`: the whole text (Goal, Concepts, The robot, The environment, Training, Results, What went wrong, Going further, References).
- `lessons/02-biped-walking/`: the five reference policies (weights and settings, question 1) and their GIFs and curves in `results/`; `biped.py`, `evaluate.py`, `make_gif.py`: the weights given used when the reader has not trained (question 2), with their tests.
- `lessons/02-biped-walking/tests/test_readme_code.py` (new, copied from lesson 01).
- `GLOSSARY.md`: the new terms.
- `README.md` (root): lesson 02 "Available" once Antoine has approved it; its status line.
- `documentation/architecture.md` (D-041 lifted), `dev.md`, `context.md` if needed, this sheet, `tasks.md`, `history.md`.

The learning code (`ppo.py`, `biped_env.py`) and the presets do not change: the published results stay true.

## Expected behaviour

- The page follows RM-01 and reads in order: what the biped must do, then each new notion where it is first needed (what is the same as lesson 01 is only recalled, with a link), with short pieces of the folder's code, then the training, the five behaviours, the failures, the next steps.
- Every number comes from a real run: the files of `galerie-comportements/`, the sheets of milestone 2, or a run made during this task and written down here (RM-08).
- `python biped.py render`, `python evaluate.py` and `python make_gif.py` work without training, with the weights given; `--weights` chooses another behaviour.
- Each image has an alt text, and what it shows is also written in the text (EQ-13).

### Edge cases

- The reader has trained: their own weights are used, as in lesson 01; the page says how to use those of the lesson.
- A weights file given with `--weights` that does not exist, or without its settings file: a clear message (EQ-06, EQ-07).
- A reader without a screen: GIFs and curves are files, `make_gif.py` needs no window.
- A preset trained again with its seed may fail (two GPU trainings are never identical): the page gives the measured rate and says what to do (another seed) (EQ-10, D-050).
- A piece of code copied in the text no longer matches its file: caught by a test.

### Out of scope

- Any change to the learning, the reward, the presets or the published weights.
- RSL-RL (lesson 03), the 3D biped (lesson 04).
- The lock file made again in a new environment: task "Check the pinned versions…" of the backlog.

## Open questions (Questions ouvertes)

Answered by Antoine on 2026-12-27: "oui pour tes recommandations".

- [x] 1. The walk published is `final/walk-preset.seed4` (trained by `train --preset walk`, pelvis 0.90), not `walk-travel.seed4`: the command of the page gives this robot, and the fall is the stage at 2 % of this same training (`walk-preset.seed4.at02`). The five policies, weights and settings, go into `lessons/02-biped-walking/policies/` (`stand`, `limp`, `walk`, `run`, `fall`), their GIFs into `results/`.
- [x] 2. As lesson 01: `render`, `evaluate.py` and `make_gif.py` use your weights if you have trained, else those of the walk of the lesson; `--weights policies/run.npz` for another. D-041 lifted.
- [x] 3. The reproducibility rate (D-050) is measured in this task, before the text of the results: each published preset trained twice again with its seed. This part leaves the task "Check on the Jetson".
- [x] 4. Papers read in full and cited: Yu, Turk, Liu 2018 (mirror loss); Abdolhosseini et al. 2019 (symmetry compared, mirrored starts); Rudin et al. 2021 (already read); Siekmann et al. 2021 (gaits from one reward with settings); arXiv 2304.07236 (time of a foot in the air); van Marum et al. 2024 (step clock or none, evaluation); Heess et al. 2017 (already read). The optional ones (Kajita 2003, Schumacher 2023, Humanoid-Gym, arXiv 1910.10194) are not read, so not cited.
- [x] 5. *What went wrong*: 4 or 5 of the most telling failures of the gallery, each with the way the robot gamed the reward. Pictures: proposed with the plan, still pictures of one episode (`plot.py --episode`, a few tens of KB), the GIFs being kept for the five behaviours of *Results*.
- [x] 6. PPO only recalled, with a link to lesson 01; the new notions explained (the robot, 17 observed numbers, 6 motors, the fall, the terms of the reward, the mirror loss, the presets, the measure of a walk). About 600 to 700 lines.
- [x] 7. Pieces of code checked by a test: `tests/test_readme_code.py` copied from lesson 01 (D-009, D-052).

## Acceptance criteria (Critères d'acceptation)

| No. | Criterion | Proof: automatic test (name) or manual check (precise steps) | Status |
|---|---|---|---|
| 1 | The lesson has the mandatory sections, the sections that apply, and no "Being written" left | `test_every_lesson_follows_the_rules` (root); manual check: search for "Being written" and "being written" | ⬜ to prove |
| 2 | Each notion of EF-05 is explained where it is first used: robot model, MuJoCo Warp environment, reward, network, PPO by hand, training; mirror loss, parallel training, rewards of the steps and gaits, each with its paper | Manual check: the list of the notions, with the heading where each is explained, written in Notes; Antoine's review | ⬜ to prove |
| 3 | Every number of the text has its source (file of `galerie-comportements/`, sheet, or run of this task) | Manual check: each number of the page listed in Notes with its source | ⬜ to prove |
| 4 | The commands of the text run as written, and give what the text says | Run each command of the page (`train --preset`, `render` by Antoine, `evaluate.py --behaviour`, `plot.py`, `make_gif.py`, `-h`); outputs in Notes | ⬜ to prove |
| 5 | The five behaviours are shown (EF-10): for each, its preset or its stage, its GIF, its numbers from the protocol (10 then 100 episodes, RM-03), and what changes from the walk; the fall is shown as a stage of the walk's training, with how it evolves | Manual check of *Results*; numbers compared with the `evaluation.txt` files | ⬜ to prove |
| 6 | Without training, `render`, `evaluate.py` and `make_gif.py` use the weights given; `--weights` chooses another behaviour; a missing file or settings file gives a clear message (EQ-12, EQ-06, EQ-07) | Quick tests to write in the lesson's tests; `python evaluate.py --weights policies/<name>.npz --behaviour <name>` for the five | ⬜ to prove |
| 7 | The reproducibility rate of each published preset is measured and written, with what to do when a training fails (EQ-10, D-050) | Two trainings of each preset with its seed, evaluations in Notes; the sentence of the page | ⬜ to prove |
| 8 | The lesson gives the command, the seed, the versions, the hardware and the real duration of each training (RM-04) | Manual check of *Training* and *Results* | ⬜ to prove |
| 9 | Each image has its alt text, and what it shows is written in the text (EQ-13) | `tests/test_readme.py` (alt texts); manual check | ⬜ to prove |
| 10 | The pieces of code of the text match the files of the folder | Quick test `tests/test_readme_code.py` of the lesson, tried on the page and on a copy changed on purpose | ⬜ to prove |
| 11 | Each paper of *References* is read in full, and its version noted (RM-08, D-049) | Manual check: the version read written in Notes for each paper | ⬜ to prove |
| 12 | Every new term is in the glossary, well formed and sorted (RM-06) | `test_glossary_is_well_formed_and_sorted`; manual check of each term at its first use | ⬜ to prove |
| 13 | Antoine reviews and approves the text (RM-08) | Antoine's approval, dated in Notes | ⬜ to prove |
| 14 | ruff and all the tests, quick and heavy, pass | `uvx ruff@0.17.7 check`, `python -m pytest -q`, `python -m pytest -q -m heavy` | ⬜ to prove |

Not applicable: EQ-11 (milestone 4); EQ-01, EQ-05, EQ-08 (no change to the environment or the learning).

## Implementation plan (Plan d'implémentation)

Antoine checks each step before the next one (as lesson 01).

- [x] Step 1 — Policies of the lesson: the five weights and settings copied into `policies/` from `galerie-comportements/final/`; the seeds of `presets/stand.json` and `limp.json` set to the published ones (2 and 3), as was done for `walk.json` and `run.json` on 2026-12-22 (to confirm with the plan); tests first, then the weights given used by default in `biped.py render`, `evaluate.py`, `make_gif.py`, with clear messages for a missing file; each policy evaluated with its `--behaviour` (10 and 100 episodes, MuJoCo Warp), outputs in `results/`; GIFs of the five in `results/` (native MuJoCo), under 1.5 MB each; the learning curve of the walk (criteria 5, 6)
- [x] Step 2 — Reproducibility: each published preset trained twice again with its seed (`stand`, `limp`, `walk` with `--save-at 2` for `fall`, `run`; about 50 min of GPU), each evaluated with its `--behaviour`; the rate and the durations noted here (criteria 7, 8)
- [x] Step 3 — Test of the pieces of code: `tests/test_readme_code.py` copied from lesson 01, tried on a bad sample (criterion 10)
- [x] Step 4 — The five new papers read in full (Yu 2018, Abdolhosseini 2019, Siekmann 2021, arXiv 2304.07236, van Marum 2024), version and what they bring noted here (criterion 11)
- [x] Step 5 — Text, first part: Goal, Concepts (what is the same as lesson 01; the observation; the fall and the two kinds of end; the reward and its terms; the mirror loss; the larger network; the presets; the measure of a walk), The robot, The environment, Training (criteria 2, 3, 8)
- [ ] Step 6 — Text, second part: Results (the five behaviours, their GIFs and numbers, the fall as a stage of the walk, the curve, the reproducibility rate), What went wrong (4 or 5 failures of the gallery, with still pictures), Going further, References (criteria 3, 5, 9, 11)
- [ ] Step 7 — Glossary: the new terms, each checked at its first use (criterion 12)
- [ ] Step 8 — Each command of the page run as written, outputs here; `render` run by Antoine (criterion 4); list of the numbers with their sources, list of the notions with their headings (criteria 2, 3)
- [ ] Step 9 — `dev.md`, `architecture.md` (D-041 lifted), ruff, all the tests quick and heavy (criteria 1, 14)
- [ ] Step 10 — Antoine's review and approval, corrections; root README: lesson 02 "Available" (criterion 13)

## Notes / Decisions
- Plan validated by Antoine on 2026-12-27, with its two points: the seeds of `presets/stand.json` and `limp.json` set to the published ones; still pictures for *What went wrong*.
- Step 1 (2026-12-27):
  - `policies/`: `stand.npz`/`.json` (from `final/stand.seed2`), `limp` (`limp.seed3`), `walk` (`walk-preset.seed4`), `fall` (`walk-preset.seed4.at02`, its settings with `saved_at` 2 %, 983 040 actions), `run` (`run.seed5`), copied unchanged; 157 KB of weights each.
  - `presets/stand.json` seed 1 → 2, `presets/limp.json` seed 1 → 3. Every other setting of the four presets checked equal to the settings of its published policy (a setting missing from a preset keeps its default, equal to the published value).
  - Code, tests first (9 new tests failed, then passed): `biped.find_weights` uses your weights, or else `policies/walk.npz` with a message that names `--weights policies/run.npz`; the message when checkpoints/ holds only weights of a preset also names those of the lesson; "There are no weights yet" stays when neither exists. `biped.output_file`: a result about weights of `policies/` is written in `checkpoints/` (created if missing), so that `policies/` stays as given: used by `evaluate.py`, `make_gif.py`, `plot.py --episode`. `plot.py` without a log says `--log results/walk.csv`. Help texts and docstrings updated ("No weights are given with this lesson" removed). New tests: the walk of the lesson used without your weights; yours first; the output folder; the five real policies read with their settings (`fall` saved at 2 %); the evaluation of the lesson's weights written in `checkpoints/` and nothing added to `policies/`.
  - Evaluations, `python evaluate.py --weights policies/<name>.npz --behaviour <name> --out results/<name>.evaluation.txt`: the five reached (10/10 and 100/100 or 9/10 and 90/100 as their files say). `stand` and `fall` equal line for line to their files of `final/`; `walk`, `run` and `limp` give the same verdicts, with differences in the hundredths (a tilt of 0.1°, a sliding of 0.01 m/s, a return of ±13): the evaluation on the GPU is not bit for bit the same from one run to the next (lesson 01's was). To say in the lesson.
  - GIFs, `python make_gif.py --weights policies/<name>.npz --seconds 6 --out results/<name>.gif`: stand 287 KB, limp 1 131 KB, walk 1 145 KB, run 1 159 KB, fall 217 KB (episode 0 falls after 1.56 s: the GIF stops at the fall). Not byte for byte those of `final/` (same sizes within 1 %); frames of walk and fall looked at: the walk alternates its feet, the fall leans forward and falls.
  - Curve: the log of `walk-preset.seed4` copied as `results/walk.csv`; `python plot.py --log results/walk.csv` gives `results/walk.training.png`: every episode ends by a fall until about 3 M actions, almost none after 10 M; the reward per action rises to about 2.8; the episodes last 16 s from about 8 M.
  - Checks: lesson 02 quick 400 passed (391 + 9), heavy 31 passed; root quick 87 passed; ruff passed.
- Step 2 (2026-12-27), reproducibility (D-050): each preset trained twice again with its published seed, `python biped.py train --preset <name> --out checkpoints/repro/<name>.try<n>.npz` (walk with `--save-at 2`), then `python evaluate.py --weights … --behaviour <name>`; files in `checkpoints/repro/` (not versioned). All trainings ended normally.
  - stand (seed 2), 102 s and 99 s: 2/2 reached; same as the published one (height 1.00, return 1598).
  - limp (seed 3), 363 s and 368 s: **1/2**. Try 1 not reached: 0/10 and 0/100 (5 falls), the biped moves at 0.62 m/s leaning 15.1° forward (more than 10) and makes 0.06 steps/s: it slides instead of stepping; return 688. Try 2 reached (10/10, 100/100): 0.74 m/s, steps of 0.20 m in 0.23 s and 0.41 m in 0.57 s, but tilt 6.8° (published 0.6°); return 1535.
  - walk (seed 4), 440 s and 441 s: 2/2 reached (10/10, 100/100): 0.77 and 0.76 m/s, 2.63 steps/s of 0.40 m, pelvis 0.94 (published 0.90), returns 2358 and 2354 (published 2295).
  - fall (stage at 2 % of each walk): 2/2 reached: try 1 10/10 and 99/100 falls, try 2 10/10 and 100/100.
  - run (seed 5), 448 s and 450 s: 2/2 reached (10/10, 100/100), but two different runs. Try 1: 1.55 m/s with long slow strides, 1.69 steps/s of 0.70 m, both feet up 13 % (the goal asks 10 %), return 1802. Try 2: 1.62 m/s, 3.38 steps/s of 0.39 m, both feet up 33 %, return 2559, close to the published one (1.60 m/s, 3.13 steps/s of 0.44 m, 45 %).
  - Rate: 9 of 10 behaviours reached (7 of 8 trainings, and the 2 falls); 45 min of GPU in all (2711 s of training). For the lesson: a training with the same seed does not give the same biped on the GPU; limp is the fragile one (1/2); run can find another way to run. What to do when it fails: another seed (`--seed`). limp try 1 and run try 1 are telling cases for *What went wrong*.
- Step 3 (2026-12-27): `tests/test_readme_code.py` copied unchanged from lesson 01 (D-052; its samples are its own, so it needs no change): 11 passed, the page having no copied piece yet. Tried on the real page with two bad pieces added for the time of the try (`OBS_DIM = 18` from `biped_env.py`, which says 17, and a `<mujoco model="other">` from `biped.xml`): the test failed and named both ("block 1: these lines are not in biped_env.py (in this order): 'OBS_DIM = 18'…"). With the right lines (`OBS_DIM`, `ACTION_DIM` with their comments, the first line of `<mujoco` of `biped.xml`) it passed. README.md put back as it was (`git diff` empty). Lesson 02 quick 411 passed; ruff passed.
- Step 4 (2026-12-27), the five new papers read in full (D-049; `pdftotext`, every page, references included). What each brings to the lesson, and what the lesson must not claim:
  - **Yu, Turk, Liu 2018**, "Learning Symmetric and Low-Energy Locomotion", ACM TOG 37(4), article 144 — read: arXiv 1801.08093**v3** (12 May 2018). The mirror loss: L_sym = Σ‖π(s) − Ψa(π(Ψo(s)))‖², on the mean action, added to the PPO loss with a weight w (w = 4 in the paper; ours `mirror_weight` 1.0). In the loss and not in the reward, because it depends on the weights θ (policy gradient theorem). Their other half, a curriculum of helping forces (a virtual PD controller at the pelvis), is not in the lesson. Useful facts: without the curriculum, PPO "learns to either fall slowly or stand still"; their quadruped at high speed learns "either trotting or galloping, depending on the initial random seed" (as our run try 1 and try 2, step 2); 9-link biped, policy at 33 Hz, 3 layers of 64.
  - **Abdolhosseini, Ling, Xie, Peng, van de Panne 2019**, "On Learning Symmetric Locomotion", MIG '19, DOI 10.1145/3359566.3360070 — read: the authors' PDF (`2019-MIG-symmetry.pdf`, 10 pages, no arXiv version). Four ways compared: DUP (mirrored samples), LOSS (Yu's), PHASE, NET (symmetric network); LOSS the most consistent; symmetry gives better-looking gaits but "no consistent impact on the learning speed". The neutral pose: a symmetric policy cannot leave a symmetric pose (it hops); their remedy: start from a non-neutral pose, with random noise on each joint. Our `mirror_share` (half the starts with the left leg in front) is a related remedy, not theirs: to say so. They also note that Yu's loss helped only with the curriculum, and in one case (humanoid) hurt. Walker2D: 6 actions (hip, knee, ankle on each leg), like our biped.
  - **Siekmann, Godse, Fern, Hurst 2021**, "Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition", ICRA 2021 — read: arXiv 2011.01387**v2** (11 Mar 2021). One reward made of periodic costs (foot forces penalized in swing, foot speeds in stance), driven by a clock φ and offsets θ left/right; standing, walking, hopping, running, galloping, skipping from its settings; clock inputs given to the policy (LSTM), mirror loss [Abdolhosseini]. Our presets share the idea (several behaviours from the settings of one reward) but not the means: no clock in our biped. Useful sentence: reference-free rewards that are underspecified lead "to massive variance in policy behavior" across seeds.
  - **van Marum, Sabatelli, Kasaei 2023**, "Learning Perceptive Bipedal Locomotion over Irregular Terrain" — read: arXiv 2304.07236**v1** (14 Apr 2023), University of Groningen, simulation only (Cassie, MuJoCo). Starts with Siekmann's clock reward, then switches to a reward of the time each foot is in the air, r_air = Σ(t_air − 0.5) paid at the first contact, plus r_one for standing on one foot (against jumping): a fixed cadence suits rough terrain poorly. Our `lift_points` (points per second with one foot up and the other down, up to `longest_lift` 0.5 s) is close to r_one plus a bounded air time, not the same formula: to say so. Most of the paper (exteroception, teacher and student, belief encoder) is outside the lesson.
  - **van Marum, Shrestha, Duan, Dugar, Dao, Fern 2024**, "Revisiting Reward Design and Evaluation for Robust Humanoid Standing and Walking" — read: arXiv 2404.19173**v2** (30 Aug 2024), Digit. No clock; with only the command terms, the robot hops; a reward for one foot on the ground (0.2 s grace) makes it walk; feet airtime (t_air − 0.4 at each touchdown); episodes of 16 s (as ours), PPO with a mirror loss, LSTM (64, 64). Repeatable measures instead of videos (falls under pushes, rotation, speed, energy): the same spirit as our `evaluate.py` and its protocol RM-03. The clock-based controller is more accurate in speed, the no-clock one rejects pushes better; the RL gaits "stomp".
  - Consequences for the text: the mirror loss explained from Yu (with its reason: in the loss, not the reward); Abdolhosseini for the neutral pose and our mirrored starts; Siekmann and the two van Marum papers for "clock or no clock" and the rewards of a foot in the air; Yu and Siekmann for the variance between seeds (with step 2). Rudin 2021 and Heess 2017 already read (lesson 01).
- Step 5 (2026-12-27), first half of the page (339 lines with the parts still "Being written"): Goal; Concepts (*From a pendulum to a biped*, *Many robots at once*, *What walking is: a reward made of terms*, *The two legs alike: the mirror loss*, *Presets: five behaviours from one reward*, *Measuring a walk*); The robot; The environment; Training. Seven pieces of code with `# From` (biped_env.py ×4, biped.py, ppo.py, biped.xml), checked by `tests/test_readme_code.py` (11 passed). Sources of the new numbers (the full list comes at step 8):
  - computed from the code: 19 590 weights of the actor (`ppo.Policy`, counted), 6 spreads; 0.99^69 = 0.50 (1.4 s), 0.995^138 = 0.50; 50 M actions × 20 ms = 11.6 days; 35 × tanh(1) = 26.7 N·m; upright 0.91 at 10°, 0.23 at 40°; tall 0.89 at −10 cm; target 0.55 at 0.5 and 1.0 m/s; 21.4 kg (masses of `biped.xml`);
  - `portage-bipede.md`: PPO with or without the additions, mean return 1 764 against 1 807 (step 4, 3 seeds, 20 M actions); time limit counted as a failure 1 953, apart 2 060 (criteria 10, 11);
  - `galerie-comportements.md`: the reward of the lesson, 1.66 m/s, 0.03 and 1.38 steps/s (baseline); mirror gap 7.7 to 9.3 (tries 4 to 7), 0.03 to 0.06 (try 8); weights of the mirror 0.01 to 10, 97 % and 81 % (step 5d); 437 s and 338 s (tries 8 and 6); 4.4 steps/s and 2 950 points (try 8), 2 163 (try 9); the definitions of the behaviours (constants of `evaluate.py`, checked);
  - `final/*.csv` and `results/walk.csv`: 762 updates, 49 938 432 actions, 449.6 s (walk), 97.2 s, 368.2 s, 444.0 s; noise 0.61 to 0.11; 111 000 actions/s (49 938 432 / 449.6);
  - papers (step 4): Rudin 2021, Siekmann 2021, van Marum 2023 and 2024, Yu 2018, Abdolhosseini 2019; Heess 2017 not cited here (to decide at step 6).
  - Claims softened while writing: "the robots without help always limped" became "four tries in a row limped"; the mirror gap of 0.03 to 0.06 given for the first training with the loss only; the definitions of the walk said to have been made stricter during the gallery.
  - Checks: lesson 02 quick 411 passed; root tests of the lessons, the READMEs and the glossary 59 passed.
