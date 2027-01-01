# Changelog

What each published version brings to readers, the most recent first.

## v1.0 — 2027-01-01

First version of the tutorial: lessons 01 and 02 join lesson 00. The repository becomes public.

**What you can read**, without a GPU or an installation: every number, curve and animation comes from a real run

- [Lesson 01](lessons/01-reinforcement-learning-pendulum/README.md): an introduction to reinforcement learning. A motorized pendulum, too weak to lift itself at once, learns to swing up and stay upright with PPO, written by hand in PyTorch and explained step by step.
- [Lesson 02](lessons/02-biped-walking/README.md): a 2D biped learns to walk with the same PPO. The same robot and the same code also give four other behaviours (fall, stand still, limp, run), each from a named set of settings, with what went wrong on the way.
- The [glossary](GLOSSARY.md), now 86 terms.

**What you can run**, on an NVIDIA Jetson with JetPack 7.x

- Each lesson starts with a section *Setup*: the commands to install it. Lessons 00, 01 and 02 share the same environment.
- The trained weights are given with each lesson: you can watch and evaluate the robots without training them. Training again takes about 2 minutes for the pendulum and 7.5 minutes for the walk on a Jetson AGX Thor. The pendulum gives the same weights again; the biped gives a close robot, not the same one, and the lesson says how often each behaviour is reached again.
- The commands of the lessons write their outputs into `checkpoints/`: the files given with the lessons are never changed.

**Good to know**

- Tested on one machine, a Jetson AGX Thor with JetPack 7.2.2. Linux PCs with an NVIDIA GPU and WSL2 come with `v1.1`.
- The lessons are final: they only change to fix an error, add missing information or a security update, and each lesson says so at the end of its results.
- Pillow 13.0.0 has a known vulnerability with no fixed version yet, which the tutorial cannot meet (it never uses `ImageMath`): see the [installation guide](INSTALL.md), step 5.
- If you installed `v0.1`: clone `v1.0` as the guide says, in a new folder, then follow the section *Setup* of lesson 01 or 02.

## v0.1 — 2026-12-17

First published version: the foundations of the tutorial and its first lesson.

**What you can read**

- [Lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md): MuJoCo, MuJoCo Warp and PyTorch basics, on a pendulum. All its results are shown: no GPU and no installation needed.
- The [glossary](GLOSSARY.md) of the words used in the lessons.

**What you can run**, on an NVIDIA Jetson with JetPack 7.x

- The [installation guide](INSTALL.md), with exact versions and a troubleshooting section.
- [`check_setup.py`](check_setup.py), which tells whether your installation is ready.
- The seven scripts of lesson 00.

**Good to know**

- Tested on one machine, a Jetson AGX Thor with JetPack 7.2.2. Linux PCs and WSL2 will be covered later.
- Lessons 01 (introduction to reinforcement learning) and 02 (a 2D biped learns to walk) are not written yet.
- The content of lesson 00 is final: it only changes to fix an error or a security problem, and the lesson says so.
