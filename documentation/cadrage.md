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
3. They follow the lessons. Each lesson is an exercise for the robot: the first one is walking, the next ones are more complex tasks. The robot model can become more complex from one lesson to the next.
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
- **Readable lessons**: a beginner (no reinforcement learning, no MuJoCo, no PyTorch) roughly understands everything in a lesson by reading it, without running anything. Check: a checklist at review time (each term defined at first use and in `GLOSSARY.md`, no notion used before it is explained); Antoine reviews everything before publication.
- **Lesson 02, walking**: the biped moves forward at 0.5 m/s or more on average during a full 16 s episode, without falling, alternating its feet (near-human walk). Proposed measure: evaluation over 10 episodes with different seeds, at least 9 successful; alternation checked through foot–ground contacts (each foot leaves the ground in turn); the video is an illustration. This criterion can still be gamed (stepping in place, crouched walk): it will be refined later (Q4).

## Functional requirements

| No. | Requirement ("who can do what") | Milestone |
|---|---|---|
| EF-01 | A reader can learn from the README what the project is and what has been done, and find the table of contents of the lessons | 1 |
| EF-02 | A reader with an NVIDIA GPU can install the environment by following a step-by-step guide | 1 |
| EF-03 | A reader can learn the basics of MuJoCo, MuJoCo Warp and PyTorch (MJCF model, simulation on CPU, batched GPU simulation with MuJoCo Warp, PyTorch tensors on the GPU, arrays shared with PyTorch without copy, CUDA graph), the working environment and the methods of the tutorial with lesson 00, on the pendulum example; JAX and MJX are presented as the alternative, with the reasons of the choice (D-021). Revised 2026-12-16: was MuJoCo and JAX (`jit`, `vmap`, MJX) | 1 |
| EF-04 | A reader who does not know reinforcement learning can understand its notions (agent, observation, action, reward, policy, PPO) with lesson 01, where a motorized pendulum learns with PPO written by hand in PyTorch on MuJoCo Warp (`pendule_motorise.xml`, D-022); the PyTorch tools it needs (network, autograd, optimizer) are taught there | 3 |
| EF-05 | A reader can understand, with lesson 02, how the 2D biped learns to walk: robot model, MuJoCo Warp environment, reward, network, PPO written by hand in PyTorch, training (D-022) | 3 |
| EF-06 | A reader can see the results of each lesson without running anything: numbers, learning curves, video or GIF of the robot | 1 (lesson 00), 3 (lessons 01 and 02) |
| EF-07 | A reader with an NVIDIA GPU can run the training and the evaluation of each lesson again and get comparable results; an option reduces the number of parallel environments for GPUs with limited memory | 3 |
| EF-08 | The author can evaluate a policy over several episodes and check the success criteria (speed, fall, alternating feet) | 2 |
| EF-09 | The author can record a video of the robot without a display, on the Jetson | 2 |

## Business rules

| No. | Rule | Example |
|---|---|---|
| RM-01 | Every lesson follows the same structure. Mandatory sections: *Goal*, *Concepts*, *Results*, *Going further*. Sections if applicable: *The robot*, *The environment*, *Training*, *What went wrong* | Lesson 02 explains the reward in *The environment* and shows the GIF in *Results* |
| RM-02 | A lesson is frozen from v1.0 (first version) on, then as soon as it is published for the following lessons: its code, model and policy no longer change. Only exceptions: a bug found later, missing information, or a security update of a dependency; the fix is reported in the lesson | The biped becomes more complex for lesson 04: lesson 02 keeps its own model and policy |
| RM-03 | Published results follow the evaluation protocol: 10 episodes, seeds 0 to 9, deterministic policy (mean action, no exploration noise), in the MuJoCo Warp environment used for training; the GIF is rendered with native MuJoCo; a common evaluator in native MuJoCo may compare policies across engines (D-023, which replaced D-015 on 2026-12-15) | "9/10 episodes without falling, mean speed 0.62 m/s" |
| RM-04 | Every published result is approximately reproducible (not identically: parallel GPU computation and the variability of learning do not guarantee it): the lesson gives the exact command, the seed, the versions of MuJoCo, MuJoCo Warp, Warp and PyTorch, the hardware and the training duration | `python lessons/02-biped-walking/train.py --seed 1 --steps 20000000` on a Jetson AGX Thor, versions from the lesson's `requirements`, 25 min |
| RM-05 | The success criterion of a lesson is set before writing it and checked with the evaluation protocol (RM-03) | Lesson 02: ≥ 0.5 m/s, no fall over 16 s, alternating feet, at least 9 episodes out of 10 |
| RM-06 | Every technical term is defined when it first appears in a lesson and is listed in the tutorial glossary (`GLOSSARY.md`) | "*Policy*: the neural network that turns an observation into motor commands" |
| RM-07 | The author's personal metrics (to be specified, Q3) can be computed in addition, but are not needed by the lessons | — |
| RM-08 | Lessons first drafted by the AI are reviewed and approved by Antoine before publication; every number, curve or GIF in a lesson comes from a real run, never from an estimate | The *Results* table of lesson 02 is copied from the output of the evaluation protocol |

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
| EQ-10 | Approximate reproducibility (RM-04), reference: when a lesson is run again, the mean speed is within ±10 % of the published value and the number of successful episodes is the same within 1 | Run the training and the evaluation protocol again, compare with the lesson |
| EQ-11 | The code runs on both architectures: ARM + NVIDIA GPU (Jetson) and x86_64 + NVIDIA GPU (Linux); the installation guide covers both. **Postponed** (D-018): milestones 1 to 3 target the Jetson only; x86 compatibility is handled afterwards | Full training on the Jetson AGX Thor; on the x86 PC (Ryzen 7 7700X, RTX 4070 Ti): `check_setup.py`, evaluation of the provided policy and a short training run without `nan` |
| EQ-12 | Training time is not limited, but each lesson gives the real duration on the Jetson and provides the pre-trained policy, to visualize and evaluate without training again | Review of the lesson; visualization and evaluation work with the provided policy |
| EQ-13 | Every image, curve and GIF has an alt text that describes it, and important results are also written as text | Review of the lesson |

Not applicable to this project: authentication (no accounts), sensitive data (none), availability (the GitHub repository is enough).

## Data

No personal data. The project's data are the artifacts of the experiments; what matters to keep is **the code and the results** of each lesson.

| Artifact | Where | Rule |
|---|---|---|
| Robot models (MJCF) | git repository | Versioned with the lesson that uses them |
| Final policy of a lesson (`.npz`, ~150 KB) | git repository | One per lesson, never overwritten afterwards |
| Intermediate policies (checkpoints) | local (`checkpoints/`), outside git | Disposable |
| Raw log of a reference training run | git repository as CSV if it stays small (a few KB), otherwise local | Optional |
| Final learning curve (image) | git repository | One per reference training run; normally enough |
| GIF of the robot | git repository, short and compressed (2 MB at most each) | Shown in the README and the lessons |
| Full videos | local (`videos/`), outside git | May be published later (GitHub Releases or YouTube) |

Backup: the GitHub repository is enough.

## First version (Première version)

**Contains (Contient)**: the README, the installation guide, lesson 00 (MuJoCo, MuJoCo Warp and PyTorch basics on the pendulum), lesson 01 (introduction to reinforcement learning, PPO by hand in PyTorch), lesson 02 (walking of the 2D biped, PPO by hand) with its results shown; the evaluation and video tools they need (EF-01 to EF-09).

**Does not contain (Ne contient pas)** (deliberately excluded, so as not to come back to it at every discussion):
- the 3D humanoid and the other more complex robots (later lessons);
- a real robot;
- a Google Colab version or a run without a GPU (a reader without a GPU only reads);
- an installable Python library (lessons stay scripts);
- a French translation of the tutorial;
- RSL-RL and mjlab: RSL-RL comes in lesson 03, after the first version and the hand-written examples; mjlab later (D-022; decided 2026-12-16);
- JAX and MJX for the lessons (presented in lesson 00 as the alternative only, D-021); the JAX code is kept as unmaintained examples in `jax-examples/` (D-026). The former exclusion "MuJoCo Warp" (D-008) was lifted on 2026-12-15.

**After the first version**: lesson 03 brings RSL-RL (the reference PPO library for thousands of GPU environments) on a known task; the other lessons will be chosen over time, each one as a new exercise for the robot (target: a humanoid on many different tasks).

## Constraints

- **Deadline**: no imposed date. Irregular pace, a few hours a week on average; many hours at the start of the project, fewer afterwards.
- **Budget**: zero. No paid service and no cloud GPU; free GitHub.
- **Hardware**: NVIDIA Jetson AGX Thor (ARM + GPU) for the work and full training runs, a personal x86 PC + NVIDIA GPU for checks (EQ-11); PC GPU model and JetPack version to be written in `INSTALL.md`. Readers: Linux or WSL2; native Windows is excluded by choice, even though PyTorch and Warp run on it: a single guide to write and test (D-025).
- **Imposed technologies**: Python, MuJoCo (native and MuJoCo Warp), Warp, PyTorch (D-021, replaces MuJoCo/MJX and JAX).
- **Reinforcement learning libraries**: the first explanation of reinforcement learning is written by hand (PPO in PyTorch, lessons 01 and 02), so that the reader sees the whole algorithm; then RSL-RL used directly with MuJoCo Warp (lesson 03), mjlab later (D-022). Stable-Baselines3 is presented in lesson 00 with its limits (CPU environments).
- **Licenses**: MIT for the whole repository (code, snippets, MJCF models, policies, text, images, GIFs), confirmed on 2026-12-16 (D-016); credits mentioning the use of Claude.
- **Use of AI**: the README says that the project is made with Claude and who does what (revised 2026-12-17). Antoine does the research and chooses the approaches; Antoine and Claude design the architecture and build the system jointly; Antoine explores and changes it with Claude's help; Claude writes a first draft of the lessons, which Antoine reviews and edits before publication.
- **Maintenance**: Antoine, alone.
- **External systems**: GitHub only.

## Milestones

> A milestone ends with something that can be shown or used. Only one milestone "in progress" at a time. The target end is an estimate (a few hours a week, irregular pace), corrected at the end of each milestone.

| No. | Milestone | What can be shown at the end | Requirements | Target / actual end | Status |
|---|---|---|---|---|---|
| 1 | Foundations + lesson 00 | PyTorch, Warp and MuJoCo Warp checked on the Jetson GPU (`check_setup.py`); README, installation guide tested on the Jetson, lesson 00 published (environment, methods, pendulum in MuJoCo Warp + PyTorch), tests and ruff in place: a first complete reader journey | EF-01, EF-02, EF-03 | 2027-01-17 (kept on 2026-12-16 after the stack change) | 🟡 In progress |
| 2 | The biped walks | Evaluation (RM-03 protocol) and GIF tools, baseline measurement, then a biped that passes the lesson 02 criterion, with its GIF | EF-08, EF-09 | 2027-03-14 (uncertain) | 🔵 To do |
| 3 | Lessons 01 and 02 published — first version | Introduction to reinforcement learning and walking lesson written, reviewed, checked on the Jetson | EF-04, EF-05, EF-06, EF-07 | 2027-04-25 | 🔵 To do |

Quality requirements (EQ-01 to EQ-13) apply to every milestone. The dates assume many hours at the start of the project. Lessons are only frozen at v1.0 (RM-02).

**Testing a milestone**: run on the Jetson (the x86 PC will come later, D-018), pytest and ruff, a "beginner" review of each published lesson, evaluation protocol for the results.
**Delivering a milestone**: security audit of the lessons' packages (`dev.md`, "Security audit", D-027), then push to `main` by Antoine, version tag and GitHub Release (`v0.1` milestone 1, `v0.2` milestone 2, `v1.0` first version); rollback through the previous tag. The README links to the latest published version, because `main` contains work in progress.

## Risks and unknowns

| Risk or unknown | What we do to remove it, and when |
|---|---|
| The biped does not reach the criterion, especially the alternating feet (the current reward does not favour it) | Milestone 2, first: baseline measurement, then work on the reward; if it gets stuck, revise the criterion with a recorded decision |
| Headless rendering (EGL) does not work on the Jetson AGX Thor | **Lifted on 2026-12-14**: EGL renders on the Jetson GPU, checked by `check_setup.py` (`rendu-sans-ecran-egl.md`). OSMesa software rendering stays the fallback to try on the x86 PC (D-018) |
| Installing PyTorch with CUDA differs between the Jetson (ARM) and the x86 PC; PyTorch comes from its own package index | Install guide restricted to the PyTorch index for `torch` only (backlog, milestone 1); x86 postponed (D-018): `check_setup.py` will validate the PC when x86 compatibility is handled |
| Irregular available time | Short milestones, each one can be shown on its own; dates reviewed at the end of each milestone |
| A lesson for complete beginners needs a lot of text | First draft by Claude, reviewed and edited by Antoine (RM-08) |
| MuJoCo, MuJoCo Warp and PyTorch evolve fast, a frozen lesson may no longer install | Exact versions per lesson (D-011) |
| Physics gap between MuJoCo Warp (training, evaluation) and native MuJoCo (GIF): a GIF that does not match the numbers | Measured on 2026-12-15 on the biped: about 1e-3 after 0.1 s, 2e-2 after 1 s (same order as MJX). Compare a few episodes in both engines at milestone 2; say so in the lesson if the gap is visible (D-023) |
| The walking criterion can be gamed (stepping in place, crouched walk) | To be refined together at milestone 2 (Q4) |
| MuJoCo Warp is recent and its API still changes between versions; the zero-copy link with PyTorch relies on Warp details (one CUDA stream, CUDA graphs) | Exact versions (D-011); check the state of MuJoCo Warp, PyTorch and RSL-RL before freezing the lessons at v1.0 (backlog, milestone 3, D-021) |
| Readers on Windows or with a small GPU | "Linux or WSL2" guide; option to reduce the number of parallel environments (EF-07) |
| The first version relies on PPO written by hand in PyTorch, never measured: the stack's measured gains (1.65 to 3.7 times faster, `features/choix-pile.md`) come from RSL-RL, and a hand-written PyTorch loop may lose part of them or learn less steadily | Accepted on 2026-12-16 (no dedicated trial): watched when the biped is ported (milestone 2), by comparing with the RSL-RL numbers of `choix-pile.md`; written in lesson 02 if the gap is large |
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
