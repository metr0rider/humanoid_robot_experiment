# Lessons

Each lesson of the tutorial lives in its own folder here, numbered in reading order: `00-…`, `01-…`, `02-…`. Open a lesson's `README.md` to read it: every lesson shows its explanations and results, so you can follow it without running anything.

The list of the lessons, with what you learn in each one and which ones are available, is in the [README of the repository](../README.md#lessons).

## What a lesson folder contains

```
lessons/NN-name/
  README.md              the lesson itself (text, results, images)
  *.py                   the lesson's code
  *.xml                  the MuJoCo models it uses
  requirements-jetson.txt       the packages it asks for, with their exact versions
  requirements-jetson-lock.txt  every package of the environment it was tested in
  pytest.ini             its test settings (copied from the template)
  results/               curves, GIFs, numbers produced by real runs
  policy.npz, policies/  the trained weights given with the lesson, to use without training
  presets/               named sets of settings of a training, when the lesson has them
  checkpoints/           not versioned: where the commands of the lesson write (your trainings, pictures)
  tests/                 tests of the lesson's code
```

- **Name**: two digits, a dash, then a short name in lowercase words joined by dashes, for example `00-mujoco-warp-pytorch-basics`.
- **Standalone**: a lesson uses only the files of its own folder. It never imports code or loads a model from another lesson, so changing a later lesson cannot break an earlier one. Some code is therefore copied from one lesson to the next, on purpose.
- **Frozen once published**: after a lesson is published, its code, models and results no longer change. The only exceptions are a bug found later, missing or additional information, or a security update of a package; the fix is then reported in the lesson, at the end of *Results*, under "Changes since the first version".
- **Exact versions**: each lesson lists the package versions it was run with, so it stays installable when PyTorch, Warp or MuJoCo change. `requirements-jetson.txt` holds the versions tested on the NVIDIA Jetson (JetPack 7, CUDA 13): it is the only file you install. `requirements-jetson-lock.txt` is the full list of the tested environment, with the packages `pip` added by itself; it is checked for known vulnerabilities before each public version, and helps to find what changed if an install breaks one day. `requirements-x86.txt`, for a PC with an NVIDIA GPU, will come later, since the packages and their versions can differ there.
- **Real results only**: every number, curve or GIF in a lesson comes from a real run. The lesson gives what is needed to get a similar result again: the exact command, the seed, the MuJoCo, MuJoCo Warp and PyTorch versions, the hardware and the training duration. Results are close, not identical, because parallel GPU computation and learning itself vary.

## The text of a lesson

Every lesson follows the same structure, so that you always know where to look. Start a new lesson from [`_template/README.md`](_template/README.md): it lists the sections and what goes in each.

- Mandatory sections: **Goal**, **Setup** (right after *Goal*: the commands to set up the environment of the lesson, and whether it is the same as that of other lessons), **Concepts**, **Results**, **Going further**.
- Sections when they apply: **The robot**, **The environment**, **Training**, **What went wrong**, **References** (at the end: the papers a method of the lesson comes from).

Each technical term is defined where it first appears in a lesson and added to the [glossary](../GLOSSARY.md).

## Running a lesson's tests

With the virtual environment activated (see [`INSTALL.md`](../INSTALL.md)):

```bash
python -m pytest                             # from the root: root tests, then the quick tests of every lesson
python -m pytest -m heavy                    # from the root: the heavy tests (MuJoCo Warp on the GPU, short training)
cd lessons/NN-name && python -m pytest       # the quick tests of one lesson only
```

Each lesson is tested **in its own pytest process**, with its own [`pytest.ini`](_template/pytest.ini). That is how a lesson stays standalone in its tests too: its tests write `import env` and always get the `env.py` of their own lesson, even when another lesson has a file with the same name. From the root, `python -m pytest` starts these processes one lesson after the other.

Heavy tests take minutes and are run at the end of a milestone; the quick ones take seconds and are run before each commit.
