# Project scoping — requirements

> **What this file is for**: the "why" and the "how far" of the project. Every feature or experiment is linked to a requirement and a milestone from here; what is not here is not in the project.
> **Who fills it in**: `/kit:cadrage`, through an interview with the project owner, who approves it.
> **When to update it**: at the end of each milestone, and when a request falls outside the scope. Numbers (`EF-`, `EQ-`, `RM-`) are never reassigned: an abandoned requirement is struck through with its reason.
>
> Prefixes: `EF-` functional requirement, `EQ-` quality requirement, `RM-` business rule (from the French *exigence fonctionnelle*, *exigence de qualité*, *règle métier*).

## Scoping status (État du cadrage)

<!-- Ticked during the interview: lets it resume where it stopped. -->
Size: medium — Depth: full — Type: data or AI (reinforcement learning in simulation) + script or automation — Owner: Antoine, project lead — Profile: comfortable with reinforcement learning (PyTorch, Stable-Baselines3), beginner in MuJoCo and JAX

- [x] 1. Vision
- [x] 2. Users and journeys
- [x] 3. Success
- [x] 4. Scope of the first version
- [x] 5. Data
- [x] 6. Business rules
- [x] 7. Quality requirements
- [x] 8. Constraints and environment
- [x] 9. Technical choices (decisions in `architecture.md`)
- [x] 10. Risks and milestones

## Why this project

A personal learning project: discover MuJoCo and GPU simulation with MuJoCo Warp by training humanoid robots and other kinds of robots in simulation, with reinforcement learning in PyTorch. The owner already knows reinforcement learning, PyTorch and Stable-Baselines3 well, but not MuJoCo. The project started with JAX and MJX; after a measured comparison on the biped, it moved to MuJoCo Warp + PyTorch (D-021, 2026-12-15).

There is no clear, step-by-step tutorial today to learn MuJoCo and how to train robots (humanoid or not) with reinforcement learning. The repository must therefore also be an **English tutorial**: each step is explained precisely, so that anyone who picks up the repository sees what was done, understands it, and can learn in turn.

Trigger: available time and the wish to explore this field. No imposed date.

## Stakeholders

| Who | Role in the project |
|---|---|
| Antoine | Only human developer; does the research, decides, builds the system and its code jointly with Claude, explores and changes it, reviews and edits the lessons, approves the scoping |
| Readers of the public repository | Complete beginners (no reinforcement learning, no MuJoCo, no PyTorch) who want to discover robot training; they read, and run the lessons again if they have an NVIDIA GPU |

## Users

| User type | What they want to achieve | Frequency and context |
|---|---|---|
| Beginner reader | Understand how a robot is trained in simulation, **without knowing** reinforcement learning, MuJoCo or PyTorch | Reads on GitHub, at their own pace; without an NVIDIA GPU, they must understand everything and see the results just by reading |
| Hands-on reader | Install the environment and run the lessons again | Machine with an NVIDIA GPU (CUDA) |
| Author (Antoine) | Explore MuJoCo and MuJoCo Warp, then write a lesson about what worked | Alone, on a Jetson, in their free time |

## Journeys

### Reader journey
1. They land on the README: what the project is, what has been done, the table of contents of the lessons.
2. If they wish, they follow the installation guide (an NVIDIA GPU is required to run the code); otherwise, they continue as read-only.
3. They follow the lessons. After the basics (lesson 00), each lesson is an exercise for a robot: a motorized pendulum, then a biped that walks, then more complex tasks. The robot model can become more complex from one lesson to the next.
4. Each lesson can be understood without running anything: explanations, commented code, results shown.
5. At the end, they roughly understand how training a robot with reinforcement learning, MuJoCo, MuJoCo Warp and PyTorch works.

### Author journey
1. They explore an idea (new robot, new task, new technique).
2. When it works, they write the lesson that explains what they did, in English.

### Language
- **In English**: everything in the repository (README, lessons, code comments, script messages, commit messages, `documentation/`).
- **In French**: the AI configuration (`AGENTS.md`, `CLAUDE.md`, `.claude/`, `documentation/garde-fous.json`, `documentation/capteurs.json`) and the conversations with Claude (D-019).

## Success

- **The author's learning**: with Claude's help, they have built a MuJoCo robot model, a MuJoCo Warp environment and a complete reinforcement learning training (neural network, reward, algorithm), and can explain each part when reviewing the lessons (personal goal, not measured).
- **Readable lessons**: a beginner (no reinforcement learning, no MuJoCo, no PyTorch) roughly understands everything in a lesson by reading it, without running anything. Check: a checklist at review time (each term defined at first use and in `GLOSSARY.md`, no notion used before it is explained); Antoine reviews everything before publication, and has people outside the project reread (confirmed on 2026-12-17).
- **Lesson 01, motorized pendulum**: the pendulum swings up and stays upright. Its motor (2 N·m) is too weak to lift it directly (about 8 N·m needed at the horizontal): it must build up momentum. The end stop at the top of the model is removed, otherwise the pendulum could lean on it. Goal, set before the training (Q6): 10 s episodes started hanging (±0.2 rad); less than 0.2 rad (11°) from the vertical after 6 s at the latest, until the end; 10 episodes out of 10, at least 95 out of 100 others, for each of 3 training seeds. Reached on 2026-12-17 (`features/ppo-pendule.md`).
- **Lesson 02, walking**: the biped follows a target speed between 0.5 and 1.0 m/s during a full 16 s episode, upright, without falling, alternating its feet (near-human walk). At least 9 episodes out of 10 must meet **all** the conditions at once. What is measured (the thresholds are set in milestone 2 after the baseline measurement, before the reward is changed, Q4, D-033):
  - mean speed, inside the target range;
  - mean pelvis height, as a fraction of the standing height (0.745 m): excludes a crouched walk;
  - mean and maximum tilt of the torso: excludes a walk bent forward;
  - number of steps where the rear foot passes in front of the other one, with a minimum foot height and time in the air: excludes stepping in place and contact bounces;
  - sliding of the foot on the ground;
  - share of the time with both feet in the air, with a small tolerance for bounces.
- **Lesson 02, gallery of behaviours** (revised 2026-12-19, EF-10, D-035): the same robot and the same code give five behaviours, each from a named set of settings, each judged in at least 9 episodes out of 10 of the protocol (RM-03); the numbers are set with those of the walk, after the baseline measurement (D-033). All five are required; at most ten trainings each, the three final seeds included; a behaviour is reached when its three final seeds pass (as lesson 01); a behaviour not reached after ten is decided with Antoine and recorded (2026-12-20: fifteen for the walk, five more decided by Antoine after its seven tries of exploration; 2026-12-21: fifteen for the run, five more decided by Antoine after its final seeds, accepted with three seeds out of five; twenty for the walk, five more decided by Antoine, to reach at least three seeds out of four; 2026-12-22: twenty-five for the walk, five more for a new reward setting):
  - **falls**: a robot that tries to learn to walk, with the walking reward, but falls (too short a training, or settings that hold it back): the lesson shows how it evolves during the training and explains the gap with the robot that walks; a policy never trained is not enough;
  - **stands still**: no fall, almost no speed (target speed 0), pelvis near its standing height;
  - **walks with a limp**: no fall, a walking speed, one foot makes clearly fewer steps than the other, or clearly shorter or quicker steps (revised 2026-12-21, decision of Antoine, D-046);
  - **walks well**: the walking criterion above (RM-05);
  - **runs**: no fall, faster than the walk, a clear share of the time with both feet in the air, upright.
  Aim: show that going from one behaviour to another takes a change of settings, and why.
- **Lessons 03 to 07** (after the first version; decided on 2026-12-19): what is measured is written here, the numbers are set at the start of each milestone, after a first measure, before the work on the reward:
  - lesson 03, RSL-RL: the 2D biped passes the walking criterion of lesson 02; the training time and the result are measured against the hand-written PPO, on the same Jetson, without expecting RSL-RL to be faster;
  - lesson 04, 3D: the biped walks straight 16 s, falling neither forward nor sideways, with the measures of the 2D walk (speed, alternating feet, upright); then it turns;
  - lesson 05, jump: in place (height of the jump, landing without a fall), then forward (length), then onto an object (its height);
  - lesson 06, arm: the gripper grabs a cube and lifts it, the cube always at the same place first, then anywhere in an area of the table;
  - lesson 07, uneven ground: the biped walks without falling on varied grounds, chosen among prepared tiles of many kinds (slopes, steps, stones, soft or sandy ground); a ground drawn anew at each episode only if MuJoCo Warp allows it (checked at the start of milestone 10).
- These criteria can be revised if necessary, with a recorded decision.

## Functional requirements

| No. | Requirement ("who can do what") | Milestone |
|---|---|---|
| EF-01 | A reader can learn from the README what the project is and what has been done, and find the table of contents of the lessons | 1 |
| EF-02 | A reader with an NVIDIA GPU can install the environment by following a step-by-step guide | 1 |
| EF-03 | A reader can learn the basics of MuJoCo, MuJoCo Warp and PyTorch (MJCF model, simulation on CPU, batched GPU simulation with MuJoCo Warp, PyTorch tensors on the GPU, arrays shared with PyTorch without copy, CUDA graph), the working environment and the methods of the tutorial with lesson 00, on the pendulum example; JAX and MJX are presented as the alternative, with the reasons of the choice (D-021). Revised 2026-12-16: was MuJoCo and JAX (`jit`, `vmap`, MJX) | 1 |
| EF-04 | A reader who does not know reinforcement learning can understand its notions (agent, observation, action, reward, policy, PPO) with lesson 01, where a motorized pendulum learns with PPO written by hand in PyTorch on MuJoCo Warp (`pendule_motorise.xml`, D-022); the PyTorch tools it needs (network, autograd, optimizer) are taught there | 3 |
| EF-05 | A reader can understand, with lesson 02, how the 2D biped learns to walk: robot model, MuJoCo Warp environment, reward, network, PPO written by hand in PyTorch, training (D-022); and where its methods come from, with the papers that introduced them (mirror loss, parallel training on the GPU, rewards of the steps and of the gaits; revised 2026-12-22, D-049) | 3 |
| EF-06 | A reader can see the results of each lesson without running anything: numbers, learning curves, video or GIF of the robot | 1 (lesson 00), 3 (lessons 01 and 02) |
| EF-07 | A reader with an NVIDIA GPU can run the training and the evaluation of each lesson again and get comparable results; an option reduces the number of parallel environments for GPUs with limited memory | 3 |
| EF-08 | The author can evaluate a policy over several episodes and check the success criteria (speed, fall, alternating feet) | 2 |
| EF-09 | The author can record a video of the robot without a display, on the Jetson | 2 |
| EF-10 | A reader can see, with lesson 02, the same biped fall, stand still, walk with a limp, walk well and run, each from a named set of settings, and what changes between them (D-035). Revised 2026-12-19: was walk and run, running optional; now all five are required, at most ten trainings each (Success); revised 2026-12-20: fifteen for the walk; revised 2026-12-21: fifteen for the run, twenty for the walk; revised 2026-12-22: twenty-five for the walk | 2 (training), 3 (lesson 02) |
| EF-11 | A reader can understand, with lesson 03, why to move from the hand-written PPO to RSL-RL: the standard library, maintained, documented and shared with mjlab and Isaac Lab, with what the hand-written PPO lacks (normalization of the observations, adaptive learning rate, recurrent networks); not faster on the 2D biped, where the hand-written PPO is 2.5 times faster (`features/portage-bipede.md`), and the lesson says so. The 2D biped of lesson 02 trained with it, compared on the same task (D-022) | 6 |
| EF-12 | A reader can see, with lesson 04, the biped of lesson 02 walk in 3D: a few more joints and motors in the legs, free to fall sideways | 7 |
| EF-13 | A reader can see, with lesson 05, the 3D biped jump: in place, then forward, then onto an object | 8 |
| EF-14 | A reader can see, with lesson 06, a new robot, an arm fixed to a table with a two-finger gripper, grab simple objects; more complex robots and tasks later | 9 |
| EF-15 | A reader can see, with lesson 07, the 3D biped walk on many kinds of uneven ground: not flat, sloped, rocky, sandy… | 10 |

## Business rules

| No. | Rule | Example |
|---|---|---|
| RM-01 | Every lesson follows the same structure. Mandatory sections: *Goal*, *Setup* (right after *Goal*: the commands to set up the environment of the lesson, and whether it is the same as that of another lesson; added on 2026-12-30), *Concepts*, *Results*, *Going further*. Sections if applicable: *The robot*, *The environment*, *Training*, *What went wrong*, *References* (the papers a method of the lesson comes from, one line each on what it brings; added on 2026-12-22, D-049) | Lesson 02 explains the reward in *The environment* and shows the GIF in *Results* |
| RM-02 | A lesson is frozen from v1.0 (first version) on, then as soon as it is published for the following lessons: its code, model and policy no longer change. Only exceptions: a bug found later, missing or additional information (such as a lock file made again in a new tested environment, revised on 2026-12-31), a security update of a dependency, or the support of a new platform that leaves the published results unchanged (D-037); the change is reported in the lesson | The biped becomes more complex for lesson 04: lesson 02 keeps its own model and policy |
| RM-03 | Published results follow the evaluation protocol: 10 episodes, seeds 0 to 9, deterministic policy (mean action, no exploration noise), in the MuJoCo Warp environment used for training; the GIF is rendered with native MuJoCo; the decision that a criterion is met is also checked on 100 other episodes, with other seeds, because the 10 starting postures are almost identical (the lesson says so); a common evaluator in native MuJoCo may compare policies across engines (D-023, which replaced D-015 on 2026-12-15) | "9/10 episodes without falling, mean speed 0.62 m/s" |
| RM-04 | Every published result is approximately reproducible (not identically: parallel GPU computation and the variability of learning do not guarantee it): the lesson gives the exact command, the seed, the versions of MuJoCo, MuJoCo Warp, Warp and PyTorch, the hardware and the training duration | `python lessons/02-biped-walking/train.py --seed 1 --steps 20000000` on a Jetson AGX Thor, versions from the lesson's `requirements`, 25 min |
| RM-05 | The success criterion of a lesson is set before writing it and checked with the evaluation protocol (RM-03) | Lesson 02: 0.5 to 1.0 m/s, no fall over 16 s, upright, alternating feet, at least 9 episodes out of 10 |
| RM-06 | Every technical term is defined when it first appears in a lesson and is listed in the tutorial glossary (`GLOSSARY.md`) | "*Policy*: the neural network that turns an observation into motor commands" |
| RM-07 | The author's personal metrics can be computed in addition, but are not needed by the lessons. None for now: those Antoine asked for on 2026-12-17 became the criteria of lesson 02 (Q3) | — |
| RM-08 | Lessons first drafted by the AI are reviewed and approved by Antoine before publication; every number, curve or GIF in a lesson comes from a real run, never from an estimate; a number or a claim taken from a paper is checked in the full paper, not in its abstract (D-049) | The *Results* table of lesson 02 is copied from the output of the evaluation protocol |

## Quality requirements

Default requirements of the kit types "all projects", "data or AI" and "script or automation". A removed requirement stays struck through with its reason and decision.

| No. | Requirement | How it is checked |
|---|---|---|
| EQ-01 | The environment functions (reward, fall, observation, reset) and the PPO functions (GAE, loss) are covered by automated tests | On the NVIDIA GPU (D-024). Quick tests (small sizes) before each commit; heavy tests (CUDA graph capture, short training) at the end of a milestone. Tests live in each lesson (`lessons/NN/tests/`) |
| EQ-02 | No secret in the code, the versioned configuration, the logs or the documentation | Review before commit |
| EQ-03 | Dependencies are known (versions written down) and have no known vulnerability when the lesson is published | Versioned dependency file; `pip-audit` before publication |
| EQ-04 | The results of an experiment are measured and can be replayed: full command, seed, versions, duration, mean reward and episode length written in its sheet | Review of the sheet; running the command again gives numbers of the same order |
| EQ-05 | Every change to the environment or the algorithm is evaluated before and after with the same measure | Comparison with numbers in the sheet |
| EQ-06 | Errors (diverging simulation, missing model, no display) give a clear message | Manual check |
| EQ-07 | Script inputs (options, model files, policy) are checked before use; a training run does not overwrite an existing policy by accident | Tests with invalid inputs; manual check |
| EQ-08 | A script run again with the same options and the same seed gives a result of the same order (EQ-10), with no duplicated effect (nothing overwritten by accident) | Test of a second run |
| EQ-09 | The execution log of a training run is readable and kept (settings, progress, final result) | Manual check |
| EQ-10 | Approximate reproducibility (RM-04), reference: when a lesson is run again, the mean speed is within ±10 % of the published value and the number of successful episodes is the same within 1. Two GPU trainings are never identical: when a published training does not always succeed with its own seed, the lesson gives the measured rate and says what to do when it fails (another seed); revised 2026-12-22, D-050 | Run the training and the evaluation protocol again, compare with the lesson; for lesson 02, each published preset trained twice again with its seed |
| EQ-11 | The code runs on both architectures: ARM + NVIDIA GPU (Jetson) and x86_64 + NVIDIA GPU (Linux); the installation guide covers both. **Postponed** (D-018, D-034): milestones 1 to 3 target the Jetson only; x86 compatibility is milestone 4 (`v1.1`), after the repository is opened | Full training on the Jetson AGX Thor; on the x86 PC (Ryzen 7 7700X, RTX 4070 Ti): `check_setup.py`, evaluation of the provided policy and a short training run without `nan` |
| EQ-12 | Training time is not limited, but each lesson gives the real duration on the Jetson and provides the pre-trained policy, to visualize and evaluate without training again | Review of the lesson; visualization and evaluation work with the provided policy |
| EQ-13 | Every image, curve and GIF has an alt text that describes it, and important results are also written as text | Review of the lesson |

Not applicable to this project: authentication (no accounts), sensitive data (none), availability (the GitHub repository is enough).

## Data

No personal data. The project's data are the artifacts of the experiments; what matters to keep is **the code and the results** of each lesson.

| Artifact | Where | Rule |
|---|---|---|
| Robot models (MJCF) | git repository | Versioned with the lesson that uses them |
| Final policy of a lesson (`.npz`, ~150 KB) | git repository | One per lesson (lesson 02: one per behaviour of the gallery, all given with the lesson, D-035: four trainings, stand, limp, walk and run, and the fall as the weights of the walk kept at 2 % of its training, D-046), never overwritten afterwards |
| Intermediate policies (checkpoints) | local (`checkpoints/`), outside git | Disposable |
| Raw log of a reference training run | git repository as CSV if it stays small (a few KB), otherwise local | Optional |
| Final learning curve (image) | git repository | One per reference training run; normally enough |
| GIF of the robot | git repository, short and compressed (2 MB at most each) | Shown in the README and the lessons |
| Full videos | local (`videos/`), outside git | May be published later (GitHub Releases or YouTube) |

Backup: the GitHub repository is enough.

## First version (Première version)

**Contains (Contient)**: the README, the installation guide, lesson 00 (MuJoCo, MuJoCo Warp and PyTorch basics on the pendulum), lesson 01 (introduction to reinforcement learning, PPO by hand in PyTorch), lesson 02 (the 2D biped, PPO by hand: a gallery of five behaviours, from falling to running) with its results shown; the evaluation and video tools they need (EF-01 to EF-10).

**Does not contain (Ne contient pas)** (deliberately excluded, so as not to come back to it at every discussion):
- the 3D biped, the jump, the arm, uneven ground (lessons 04 to 07, milestones 7 to 10, after the first version), the 3D humanoid and the other more complex robots (later lessons);
- a real robot;
- PCs with an x86 processor: they come in `v1.1` (D-034);
- MuJoCo 4: the first version stays on MuJoCo 3; MuJoCo 4 is explored in `v1.2` (D-036);
- a Google Colab version or a run without a GPU (a reader without a GPU only reads);
- an installable Python library (lessons stay scripts);
- a French translation of the tutorial;
- RSL-RL and mjlab: RSL-RL comes in lesson 03, after the first version and the hand-written examples; mjlab later (D-022; decided 2026-12-16);
- JAX and MJX for the lessons (presented in lesson 00 as the alternative only, D-021); the JAX code is kept as unmaintained examples in `jax-examples/` (D-026). The former exclusion "MuJoCo Warp" (D-008) was lifted on 2026-12-15.

**After the first version** (revised 2026-12-19): lesson 03 brings RSL-RL (the reference PPO library for thousands of GPU environments) on the known 2D biped, as the standard, documented tool before the larger robots; then lesson 04, the biped in 3D; lesson 05, the jump; lesson 06, an arm with a gripper fixed to a table; lesson 07, uneven ground (milestones 6 to 10, EF-11 to EF-15). The target stays a humanoid on many different tasks; mjlab later.

## Constraints

- **Deadline**: no imposed date. Many hours at the start of the project; Antoine plans to keep this pace for milestones 2 and 3 (2026-12-17).
- **Budget**: zero. No paid service and no cloud GPU; free GitHub.
- **Hardware**: NVIDIA Jetson AGX Thor (ARM + GPU) for the work and full training runs, a personal x86 PC + NVIDIA GPU for checks (EQ-11); PC GPU model and JetPack version to be written in `INSTALL.md`. Readers: Linux or WSL2; native Windows is excluded by choice, even though PyTorch and Warp run on it: a single guide to write and test (D-025).
- **Imposed technologies**: Python, MuJoCo (native and MuJoCo Warp), Warp, PyTorch (D-021, replaces MuJoCo/MJX and JAX).
- **Reinforcement learning libraries**: the first explanation of reinforcement learning is written by hand (PPO in PyTorch, lessons 01 and 02), so that the reader sees the whole algorithm; then RSL-RL used directly with MuJoCo Warp (lesson 03), mjlab later (D-022). Stable-Baselines3 is presented in lesson 00 with its limits (CPU environments).
- **Licenses**: MIT for the whole repository (code, snippets, MJCF models, policies, text, images, GIFs), confirmed on 2026-12-16 (D-016); credits mentioning the use of Claude. The robots are modelled by us (the arm of lesson 06 included); a model taken from elsewhere keeps its own license and is listed in `third-party-notices.md`.
- **Use of AI**: the README says that the project is made with Claude and who does what (revised 2026-12-17). Antoine does the research and chooses the approaches; Antoine and Claude design the architecture and build the system jointly; Antoine explores and changes it with Claude's help; Claude writes a first draft of the lessons, which Antoine reviews and edits before publication.
- **Maintenance**: Antoine, alone.
- **External systems**: GitHub only.

## Milestones

> A milestone ends with something that can be shown or used. Only one milestone "in progress" at a time. The target end is an estimate, corrected at the end of each milestone.

| No. | Milestone | What can be shown at the end | Requirements | Target / actual end | Status |
|---|---|---|---|---|---|
| 1 | Foundations + lesson 00 | PyTorch, Warp and MuJoCo Warp checked on the Jetson GPU (`check_setup.py`); README, installation guide tested on the Jetson, lesson 00 published (environment, methods, pendulum in MuJoCo Warp + PyTorch), tests and ruff in place: a first complete reader journey | EF-01, EF-02, EF-03 | Target 2027-01-17, actual end 2026-12-17 (`v0.1`) | ✅ Done |
| 2 | The biped walks | PPO written by hand in PyTorch, first on the motorized pendulum, then on the biped; evaluation (RM-03 protocol), curves and GIF; a gallery of five behaviours from named sets of settings: a biped that falls, stands still, limps, walks (the walking criterion) and runs, with their GIFs | EF-08, EF-09, EF-10 (training) | Target 2027-01-17, actual end 2026-12-22 (no version, D-048) | ✅ Done |
| 3 | Lessons 01 and 02 published — first version | Introduction to reinforcement learning and walking lesson written, with its references, reviewed, checked on the Jetson; `v1.0`, the repository becomes public (D-032) | EF-04, EF-05, EF-06, EF-07, EF-10 (lesson) | 2027-02-14 (estimate, kept on 2026-12-22: the review by people outside the project needs the margin) | 🟡 In progress |
| 4 | PCs with an x86 processor | Installation guide for Linux PCs and WSL2, each lesson checked on the x86 PC; `v1.1` | EQ-11 | to be set at the end of milestone 3 | 🔵 To do |
| 5 | Exploring MuJoCo 4 | What changes in MuJoCo 4 and MuJoCo Warp 4, measured on the robots of the lessons; decision to move or not for the next lessons; `v1.2` | EQ-04, EQ-05 | to be set at the end of milestone 4 | 🔵 To do |
| 6 | Lesson 03 — RSL-RL | The 2D biped of lesson 02 trained with RSL-RL, the reference PPO library: why and when to leave the hand-written PPO, what changes, measured against it on the same task (D-022); `v1.3` | EF-11 | to be set at the end of milestone 5 | 🔵 To do |
| 7 | Lesson 04 — The biped in 3D | The same biped with a few more joints and motors in the legs, free to fall sideways: it walks in 3D; `v1.4` | EF-12 | to be set at the end of milestone 6 | 🔵 To do |
| 8 | Lesson 05 — The jump | The 3D biped learns to jump: in place, forward, then onto an object; `v1.5` | EF-13 | to be set at the end of milestone 7 | 🔵 To do |
| 9 | Lesson 06 — An arm that grabs | A new robot, an arm fixed to a table with a two-finger gripper, learns to grab simple objects; more complex later; `v1.6` | EF-14 | to be set at the end of milestone 8 | 🔵 To do |
| 10 | Lesson 07 — Uneven ground | The 3D biped learns to walk on many kinds of uneven ground; `v1.7` | EF-15 | to be set at the end of milestone 9 | 🔵 To do |

Quality requirements (EQ-01 to EQ-13) apply to every milestone. The dates were moved forward on 2026-12-17: milestone 1 took six days, and Antoine plans to keep a similar pace. Milestone 2 took five days (2026-12-17 to 2026-12-22); the end of milestone 3 is kept, its text depends on reviewers outside the project. Lessons are only frozen at v1.0 (RM-02).

**Testing a milestone**: run on the Jetson, and from milestone 4 (`v1.1`) on the x86 PC too (D-018, D-034), pytest and ruff, a "beginner" review of each published lesson, evaluation protocol for the results.
**Delivering a milestone**: security audit of the lessons' packages (`dev.md`, "Security audit", D-027), then push to `main` by Antoine, version tag and GitHub Release (`v0.1` milestone 1, none for milestone 2 (D-048), `v1.0` first version, `v1.1` x86 PCs, `v1.2` MuJoCo 4, then `v1.3` to `v1.7` for lessons 03 to 07); rollback through the previous tag. The repository is private until `v1.0` (D-032): before that, "published" means tagged, and readers only come with `v1.0`. The README links to the latest published version, because `main` contains work in progress.

## Risks and unknowns

| Risk or unknown | What we do to remove it, and when |
|---|---|
| ~~The biped does not reach the criterion, especially the alternating feet (the current reward does not favour it)~~ | **Lifted on 2026-12-22**: the walk passes the criterion with the final preset, 3 seeds out of 4 (2 out of 3 new ones), steps of both feet alike (`features/galerie-comportements.md`, D-046) |
| Headless rendering (EGL) does not work on the Jetson AGX Thor | **Lifted on 2026-12-14**: EGL renders on the Jetson GPU, checked by `check_setup.py` (`rendu-sans-ecran-egl.md`). OSMesa software rendering stays the fallback to try on the x86 PC (D-018) |
| Installing PyTorch with CUDA differs between the Jetson (ARM) and the x86 PC; PyTorch comes from its own package index | Install guide restricted to the PyTorch index for `torch` only (done in milestone 1); x86 in milestone 4 (D-034): `check_setup.py` will validate the PC |
| Irregular available time | Short milestones, each one can be shown on its own; dates reviewed at the end of each milestone |
| A lesson for complete beginners needs a lot of text | First draft by Claude, reviewed and edited by Antoine (RM-08) |
| MuJoCo, MuJoCo Warp and PyTorch evolve fast, a frozen lesson may no longer install | Exact versions per lesson (D-011) |
| ~~Physics gap between MuJoCo Warp (training, evaluation) and native MuJoCo (GIF): a GIF that does not match the numbers~~ | **Lifted on 2026-12-19**: `evaluate.py --compare` plays the same episodes in both engines, within 0.005 m/s and 0.077 m (`features/evaluation-bipede.md`); the lesson says so (D-023) |
| ~~The walking criterion can be gamed (crouched or bent walk, stepping in place)~~ | **Lifted on 2026-12-22**: thresholds set at milestone 2 (D-043, D-046); the ways the robot gamed the reward (gliding, feet together, shuffling, diving) were each seen on a GIF, measured, and answered by a measure or a setting (`features/galerie-comportements.md`) |
| ~~The current reward pushes the biped to go as fast as possible: the policies trained with MuJoCo Warp already move at 1.65 to 1.81 m/s (`features/choix-pile.md`), too fast for a walk, with a gait never measured~~ | **Lifted on 2026-12-22**: the reward follows a target speed (`target_speed`, D-046); walk and run reached with it |
| The 3D biped must keep its balance sideways, which D-001 avoided on purpose; its training will be longer | Milestone 7, with RSL-RL (milestone 6) and its tools for harder tasks; the training time is measured; the 2D walk stays the reference to compare |
| MuJoCo has no ground that changes shape: sand cannot be simulated as it is | Imitated by a soft and slippery ground (friction and softness of the contacts); the lesson says so (milestone 10) |
| Uneven ground (height fields) may not work, or not fast, in MuJoCo Warp | Checked at the start of milestone 10, before the lesson is planned |
| Grabbing with a two-finger gripper relies on delicate contacts between the fingers and the object | Checked at the start of milestone 9 with a simple cube, before the lesson is planned |
| ~~The gallery of lesson 02 (five behaviours, running included) may take time; the robot may not be strong enough to run~~ | **Lifted on 2026-12-22**: the five behaviours are reached, milestone 2 ended before its target; the run with 3 seeds out of 5, accepted by Antoine |
| A reader who trains a published preset again with its seed may get a robot that fails: two GPU trainings are never identical, and walk and run succeed on 2 new seeds out of 3 | Milestone 3: each published preset trained twice again with its seed, the rate written in lesson 02 with what to do when it fails (EQ-10, D-050); the published weights let a reader evaluate without training (EQ-12) |
| A paper cited in a lesson says something its abstract does not (numbers, conditions) | Milestone 3: every paper of lesson 02 is read in full before it is cited (RM-08, D-049); the list to start from is `pilotage/inbox/state-of-the-art-humanoid-walking.md` |
| The 3D biped may not be strong enough to jump, onto an object especially | Each lesson has its own copy of the model: lesson 05 can make the robot stronger without changing lesson 04 (RM-02); fallback: the jump in place and forward only |
| Changing two things at once when the biped is ported would hide the cause of a gap | Port without any change first, compared with the RSL-RL numbers; then the time limit, measured before and after (EQ-05) |
| At `v1.0`, most readers with an NVIDIA GPU have a PC, not a Jetson: they can read but have no guide to run the code | Accepted by Antoine on 2026-12-17 (D-034): `v1.1` covers PCs; the README and the guide say so |
| MuJoCo Warp is recent and its API still changes between versions; the zero-copy link with PyTorch relies on Warp details (one CUDA stream, CUDA graphs) | Exact versions (D-011), kept until `v1.1` included; before the lessons are frozen at `v1.0`, only vulnerabilities and broken installs are checked (D-036) |
| Readers on Windows or with a small GPU | "Linux or WSL2" guide; option to reduce the number of parallel environments (EF-07) |
| ~~The first version relies on PPO written by hand in PyTorch, never measured~~: the stack's measured gains (1.65 to 3.7 times faster, `features/choix-pile.md`) come from RSL-RL, and a hand-written PyTorch loop may lose part of them or learn less steadily | Revised on 2026-12-17 (D-033): tried first on the motorized pendulum, at the start of milestone 2; **done on 2026-12-17, the three seeds reach the goal** (`features/ppo-pendule.md`); then watched when the biped is ported, by comparing with the RSL-RL numbers of `choix-pile.md`: **lifted on 2026-12-18**, 2.5 times faster than RSL-RL on the 2D biped (`features/portage-bipede.md`, EF-11) |
| ~~Reinforcement learning library for later (Brax PPO or SB3, compatibility with MJX)~~ | **Lifted on 2026-12-15**: settled by D-022 (PPO by hand in PyTorch, then RSL-RL) after the measured comparison of `features/choix-pile.md` |

## Glossary

| Term | Definition |
|---|---|
| MuJoCo Warp | A rewrite of MuJoCo with NVIDIA Warp, which simulates thousands of environments in parallel on a GPU; the tutorial's GPU engine (D-021) |
| Warp | NVIDIA's Python library to write GPU code; its arrays can be shared with PyTorch without copy |
| RSL-RL | A compact PPO library in PyTorch, made for thousands of GPU environments (lesson 03, D-022) |
| MJX | A rewrite of MuJoCo in JAX, also batched on GPU; the alternative presented in lesson 00 |
| PPO | Proximal Policy Optimization: a reinforcement learning algorithm that limits the gap between two successive policies |
| GAE | Generalized Advantage Estimation: an estimate of the advantage of each action from the rewards and the critic |
| Policy | The network that turns an observation into motor commands |
| Sagittal plane | The forward/backward and up/down plane: the biped can neither turn nor fall sideways |
| Lesson | An exercise for the robot, explained for a beginner, with its code, model, policy and results; frozen once published |
| Episode | One attempt of the robot, from the reset to the fall or the time limit (16 s for lesson 02) |
| Seed | A number that fixes the random draws, to replay an experiment |
| Evaluation protocol | The single way of measuring a policy to publish its results (RM-03) |
| Deterministic policy | The policy used without exploration noise: it always gives the same action for the same observation |
| Checkpoint | An intermediate policy saved during a training run |
