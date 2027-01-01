"""Draw the learning curve of a training into a picture (PNG).

    python plot.py                                  your training: checkpoints/policy.csv
    python plot.py --log results/training.csv --out checkpoints/training.png
                                                    the training of the lesson

Two curves, against the number of actions already learned from: the mean
reward per action, and the noise of the actions (how much the policy still
tries things at random). Written next to the log: policy.training.png for
policy.csv, or the file given with --out.

No window is opened: the picture is a file.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

# matplotlib normally opens a window to show a figure. The "Agg" backend
# draws into a file instead: no screen is needed (lesson 00).
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402 (imported after matplotlib.use on purpose)

from pendulum import TRAINED  # noqa: E402

COLUMNS = ("steps", "mean_reward", "noise")  # the columns of the log used here


def read_log(path: Path) -> dict[str, list[float]]:
    """The columns of a log of `python pendulum.py train`, or stop with a clear message."""
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as error:
        sys.exit(f"Could not read the log {path}: {error}")
    # The first line holds the settings, after "# "; then a table with a title line.
    if not lines or not lines[0].startswith("# "):
        sys.exit(f"{path} is not a log of python pendulum.py train: its first line should hold the settings.")
    rows = list(csv.DictReader(lines[1:]))
    if not rows:
        sys.exit(f"The log {path} has no line of results yet: the training wrote nothing more.")
    if missing := [name for name in COLUMNS if name not in rows[0]]:
        sys.exit(f"The log {path} lacks the columns {', '.join(missing)}.")
    try:
        log = {name: [float(row[name]) for row in rows] for name in COLUMNS}
        # nan or infinity would break the curves.
        if not all(math.isfinite(value) for values in log.values() for value in values):
            raise ValueError("nan or infinity")
        return log
    except (TypeError, ValueError) as error:  # TypeError: a short line gives None
        sys.exit(f"The log {path} holds a value that is not a number: {error}")


def training_curves(log: dict[str, list[float]]) -> dict[str, list[float]]:
    """What is drawn, one value per update of the networks.

    The mean reward is that of the training itself, where each pendulum
    starts from any position: it is higher than the one measured from
    hanging by evaluate.py.
    """
    return {
        "millions of actions": [steps / 1e6 for steps in log["steps"]],
        "mean reward per action": log["mean_reward"],
        "noise of the actions": log["noise"],
    }


def draw_training(log: Path, out: Path) -> None:
    """The two curves of a training, one above the other."""
    curves = training_curves(read_log(log))
    names = list(curves)
    figure, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True, layout="constrained")  # size in inches
    for axis, name in zip(axes, names[1:]):
        axis.plot(curves[names[0]], curves[name])
        axis.set_ylabel(name)
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel(names[0])
    axes[0].set_title(f"Training: {log.name}")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)  # checkpoints/, before any training
        figure.savefig(out, dpi=100)
    except OSError as error:
        sys.exit(f"Could not write the picture {out}: {error}")
    finally:
        plt.close(figure)  # free its memory
    print(f"Written: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the learning curve of a training.")
    parser.add_argument("--log", type=Path, help="log of a training; by default yours, checkpoints/policy.csv")
    parser.add_argument("--out", type=Path, help="file of the picture, .png; by default next to the log")
    args = parser.parse_args()
    if args.out is not None and args.out.suffix != ".png":
        sys.exit(f"The picture must end with .png: {args.out}")
    log = args.log or TRAINED.with_suffix(".csv")
    if not log.is_file():
        sys.exit(f"Log not found: {log}. Train the pendulum first: python pendulum.py train; "
                 "or draw the training of the lesson: "
                 "python plot.py --log results/training.csv --out checkpoints/training.png")
    draw_training(log, args.out or log.with_suffix(".training.png"))


if __name__ == "__main__":
    main()
