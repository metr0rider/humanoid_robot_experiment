"""Draw the curves of a training, or of one episode, into pictures (PNG).

    python plot.py                       the training: checkpoints/policy.csv
    python plot.py --log other.csv       the log of another training
    python plot.py --episode 0           episode 0 of your trained biped, its first 4 seconds
    python plot.py --episode 3 --seconds 16 --weights other.npz

The training: the mean reward per action, the length of the episodes, and
the share of them that end by a fall, against the number of actions already
learned from. Written next to the log: policy.training.png.

An episode: the forward speed, the height of the pelvis, and the height of
each foot, against the time. It is played in native MuJoCo on the CPU, as the
window plays it (no GPU needed), with the rules of the training. Written next
to the weights: policy.episode0.png for episode 0; for the weights of the
lesson (policies/), in checkpoints/.

No window is opened: the pictures are files.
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
import torch  # noqa: E402

import biped_env as benv  # noqa: E402
import evaluate  # noqa: E402
import ppo  # noqa: E402
from biped import TRAINED, find_weights, output_file, rules_of, seed_number  # noqa: E402

COLUMNS = ("steps", "mean_reward", "falls", "time_limits", "diverged", "actions")  # the columns of the log used here


# --- The training ------------------------------------------------------------


def read_log(path: Path) -> dict[str, list[float]]:
    """The columns of a log of `python biped.py train`, or stop with a clear message.

    Also gives "robots", the number of robots of the training, read from its settings (first line).
    """
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as error:
        sys.exit(f"Could not read the log {path}: {error}")
    # The first line holds the settings, after "# "; then a table with a title line.
    if not lines or not lines[0].startswith("# "):
        sys.exit(f"{path} is not a log of python biped.py train: its first line should hold the settings.")
    rows = list(csv.DictReader(lines[1:]))
    if not rows:
        sys.exit(f"The log {path} has no line of results yet: the training wrote nothing more.")
    if missing := [name for name in COLUMNS if name not in rows[0]]:
        sys.exit(f"The log {path} lacks the columns {', '.join(missing)}.")
    settings = dict(word.split("=", 1) for word in lines[0][2:].split() if "=" in word)
    try:
        robots = int(settings["num_envs"])
        if robots < 1:
            raise ValueError(f"num_envs={robots}")
        log = {name: [float(row[name]) for row in rows] for name in COLUMNS}
        # nan or infinity would break the curves; no action at all, the length of the episodes.
        if not all(math.isfinite(value) for values in log.values() for value in values):
            raise ValueError("nan or infinity")
        if min(log["actions"]) <= 0:
            raise ValueError(f"actions={min(log['actions']):g}")
        return log | {"robots": [robots]}
    except KeyError:
        sys.exit(f"The settings of the log {path} (its first line) do not give num_envs.")
    except (TypeError, ValueError) as error:  # TypeError: a short line gives None
        sys.exit(f"The log {path} holds a value that is not a number: {error}")


def training_curves(log: dict[str, list[float]]) -> dict[str, list[float]]:
    """What is drawn for a training, one value per collection of experience.

    The falls and the ends of the 16 seconds are counted since the previous
    line; with no episode ended, the share of falls is not defined: nan, and
    matplotlib leaves a gap.

    The length of the episodes is all the actions of the robots, shared
    between the episodes that ended. One collection (64 actions per robot) is
    too short for that: when the robots all fall at once, they start again
    together and end together, 16 s later, and most collections see no end at
    all. The actions and the ends are added over the last 16 seconds of each
    robot (13 collections), where each robot ends at least once.
    """
    ended = [sum(ends) for ends in zip(log["falls"], log["time_limits"], log["diverged"])]
    per_robot = log["actions"][0] / log["robots"][0]  # actions of each robot in one collection
    window = max(1, math.ceil(benv.EPISODE_STEPS / per_robot))
    lengths = []
    for end in range(1, len(ended) + 1):
        start = max(0, end - window)
        count = sum(ended[start:end])
        lengths.append(sum(log["actions"][start:end]) / count * benv.ACTION_SECONDS if count else float("nan"))
    return {
        "millions of actions": [steps / 1e6 for steps in log["steps"]],
        "mean reward per action": log["mean_reward"],
        "episode length (s)": lengths,
        "episodes ended by a fall (%)": [100 * falls / count if count else float("nan")
                                         for falls, count in zip(log["falls"], ended)],
    }


def draw_training(log: Path, out: Path) -> None:
    """The three curves of a training, one above the other."""
    curves = training_curves(read_log(log))
    names = list(curves)
    figure, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True, layout="constrained")  # size in inches
    for axis, name in zip(axes, names[1:]):
        axis.plot(curves[names[0]], curves[name])
        axis.set_ylabel(name)
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel(names[0])
    axes[0].set_title(f"Training: {log.name}")
    save(figure, out)


# --- One episode -------------------------------------------------------------


def episode_curves(episodes: evaluate.Episodes, seconds: float) -> dict[str, torch.Tensor]:
    """What is drawn for the first episode of `episodes`, during its first `seconds`."""
    count = min(int(episodes.valid[:, 0].sum()), round(seconds / benv.ACTION_SECONDS) + 1)
    positions = episodes.positions[:count, 0]
    _, feet = benv.feet_of(positions)
    # The speed between two states, 20 ms apart; the first state has none.
    speed = (positions[1:, benv.X] - positions[:-1, benv.X]) / benv.ACTION_SECONDS
    return {
        "time (s)": torch.arange(count) * benv.ACTION_SECONDS,
        "forward speed (m/s)": torch.cat([torch.tensor([float("nan")]), speed]),
        "height of the pelvis (m)": benv.height_of(positions),
        "left foot (m)": feet[:, 0],
        "right foot (m)": feet[:, 1],
    }


def draw_episode(path: Path, seed: int, seconds: float, out: Path) -> None:
    """Play episode `seed` of the weights in native MuJoCo, and draw it."""
    policy = ppo.load_policy(path, benv.OBS_DIM, benv.ACTION_DIM)
    reward, fall = rules_of(path)
    episodes = evaluate.play_native(policy.best_action, range(seed, seed + 1), reward, fall)
    curves = episode_curves(episodes, seconds)
    time = curves["time (s)"]
    figure, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True, layout="constrained")
    axes[0].plot(time, curves["forward speed (m/s)"])
    axes[0].axhspan(evaluate.SLOWEST, evaluate.FASTEST, color="green", alpha=0.15, label="speed asked for a walk")
    axes[0].set_ylabel("forward speed (m/s)")
    axes[1].plot(time, curves["height of the pelvis (m)"])
    axes[1].axhline(benv.STANDING_HEIGHT, color="gray", linestyle="--", label="standing")
    axes[1].set_ylabel("height of the pelvis (m)")
    axes[2].plot(time, curves["left foot (m)"], label="left foot")
    axes[2].plot(time, curves["right foot (m)"], label="right foot")
    axes[2].axhline(evaluate.LIFT_HEIGHT, color="gray", linestyle="--", label="in the air above this")
    axes[2].set_ylabel("height of the foot (m)")
    axes[2].set_xlabel("time (s)")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(loc="upper right", fontsize="small")
    end = "fell" if episodes.fell[0] else "16 s without a fall"
    axes[0].set_title(f"Episode {seed} of {path.name} ({end})")
    save(figure, out)


def save(figure, out: Path) -> None:
    """Write the picture, or stop with a clear message."""
    try:
        out.parent.mkdir(parents=True, exist_ok=True)  # checkpoints/, before any training
        figure.savefig(out, dpi=100)
    except OSError as error:
        sys.exit(f"Could not write the picture {out}: {error}")
    finally:
        plt.close(figure)  # free its memory
    print(f"Written: {out}")


def positive_seconds(text: str) -> float:
    """A duration of at least one action (0.02 s) and at most an episode (16 s), for --seconds."""
    number = float(text)
    if not benv.ACTION_SECONDS <= number <= benv.EPISODE_STEPS * benv.ACTION_SECONDS:
        raise argparse.ArgumentTypeError(f"must be at least 0.02 (one action) and at most 16, not {number}")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the curves of a training, or of one episode.")
    parser.add_argument("--log", type=Path, help="log of a training; by default yours, checkpoints/policy.csv")
    parser.add_argument("--episode", type=seed_number, help="draw this episode instead of the training")
    parser.add_argument("--weights", type=Path, help="with --episode: the weights; by default yours")
    parser.add_argument("--seconds", type=positive_seconds, default=4.0,
                        help="with --episode: how many seconds to draw, from the start (default: 4)")
    parser.add_argument("--out", type=Path, help="file of the picture, .png; by default next to the log or the weights")
    args = parser.parse_args()
    if args.out is not None and args.out.suffix != ".png":
        sys.exit(f"The picture must end with .png: {args.out}")

    if args.episode is None:
        if args.weights is not None:
            parser.error("--weights goes with --episode; the training is drawn from its log (--log)")
        log = args.log or TRAINED.with_suffix(".csv")
        if not log.is_file():
            sys.exit(f"Log not found: {log}. Train the biped first: python biped.py train; "
                     "after a training with a preset, give its log, such as after --preset walk: "
                     "python plot.py --log checkpoints/walk.csv; "
                     "or draw the training of the walk of the lesson: "
                     "python plot.py --log results/walk.csv --out checkpoints/walk.training.png")
        draw_training(log, args.out or log.with_suffix(".training.png"))
    else:
        if args.log is not None:
            parser.error("--log goes with the training, not with --episode")
        path = find_weights(args.weights)
        out = args.out or output_file(path, f".episode{args.episode}.png")
        draw_episode(path, args.episode, args.seconds, out)


if __name__ == "__main__":
    main()
