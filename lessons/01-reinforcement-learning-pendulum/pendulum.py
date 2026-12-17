"""Train the motorized pendulum, or watch it.

    python pendulum.py train     train the networks from zero, and save their weights
    python pendulum.py render    open a window, and show the pendulum driven by the saved weights

All the options are explained by: python pendulum.py -h

train saves the weights in checkpoints/policy.npz, next to the log of the
training, checkpoints/policy.csv. render uses them if they exist, or else the
weights given with the lesson. Measure the result with: python evaluate.py
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, fields
from pathlib import Path

import mujoco
import torch

import pendulum_env
import ppo

HERE = Path(__file__).resolve().parent
TRAINED = HERE / "checkpoints" / "policy.npz"  # what you train yourself
REFERENCE = HERE / "policy.npz"  # the weights given with the lesson


# --- Which files -------------------------------------------------------------


def find_weights(chosen: Path | None = None) -> Path:
    """The weights to use: the chosen file, or else yours, or else those of the lesson."""
    if chosen is not None:
        return chosen  # ppo.load_policy checks that it exists
    for path in (TRAINED, REFERENCE):
        if path.is_file():
            return path
    sys.exit("There are no weights yet. Train the pendulum first: python pendulum.py train")


def keep_previous(path: Path) -> None:
    """Rename an existing file, policy.npz to policy.previous.npz, before a new one takes its place."""
    if path.is_file():
        previous = path.with_name(f"{path.stem}.previous{path.suffix}")
        path.replace(previous)
        print(f"The previous {path.name} is kept as {previous}")


# --- Training ----------------------------------------------------------------


class Log:
    """Shows the progress on the screen, and writes every update into a CSV file.

    CSV is a table in plain text, that any spreadsheet opens. Its first line,
    after a #, says how the training was started.
    """

    def __init__(self, path: Path, description: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        # newline="" is what the csv module asks for; buffering=1 writes each
        # line at once, so the log can be read during the training.
        self.file = open(path, "w", newline="", buffering=1)
        self.file.write(f"# {description}\n")
        self.table = None
        self.began = time.time()

    def add(self, numbers: dict) -> None:
        """One update is over: called by ppo.train with the numbers to show."""
        seconds = time.time() - self.began
        row = {**numbers, "seconds": round(seconds, 1)}
        if self.table is None:  # the first row gives the names of the columns
            # Without lineterminator, csv ends its lines as Windows does, and git complains.
            self.table = csv.DictWriter(self.file, row.keys(), lineterminator="\n")
            self.table.writeheader()
        self.table.writerow(row)
        if numbers["update"] % 10 == 0 or numbers["update"] in (1, numbers["updates"]):
            print(f"Update {numbers['update']}/{numbers['updates']} | {numbers['steps']:,} steps "
                  f"| mean reward {numbers['mean_reward']:.3f} | noise {numbers['noise']:.2f} "
                  f"| {numbers['steps'] / seconds:,.0f} steps/s | {seconds:.0f} s")
        if numbers["failed"]:
            raise ppo.TrainingDiverged(f"{numbers['failed']} simulation(s) gave impossible numbers.")

    def close(self) -> None:
        self.file.close()


def train(args: argparse.Namespace) -> None:
    """Train a new policy from zero with the settings of the command line, and save it."""
    if args.out.suffix != ".npz":
        sys.exit(f"The output file must end with .npz: {args.out}")
    if args.out.is_dir():  # found now rather than after the training
        sys.exit(f"The output file is an existing folder: {args.out}")
    # vars turns the options into a dictionary; the settings of PPO are picked from it by name.
    settings = ppo.Settings(**{f.name: vars(args)[f.name] for f in fields(ppo.Settings)})
    try:
        settings.check(args.num_envs)
    except ValueError as error:
        sys.exit(f"Impossible settings: {error}")

    print(f"GPU: {pendulum_env.start_gpu()}")
    options = {"start": args.start, "seed": args.seed, "steps": args.steps, "num_envs": args.num_envs}
    description = " ".join(f"{name}={value}" for name, value in {**options, **asdict(settings)}.items())
    description += f" | PyTorch {torch.__version__}, MuJoCo {mujoco.__version__}"
    print(f"Training: {description}")

    # The log has another name during the training: an interrupted training must
    # not replace the log of the last complete one.
    running = args.out.with_suffix(".running.csv")
    log = Log(running, description)
    try:
        env = pendulum_env.PendulumEnv(args.num_envs, start=args.start, seed=args.seed, spread_ends=True)
        policy = ppo.train(env, settings, args.steps, args.seed, report=log.add)
    except ppo.TrainingDiverged as error:
        sys.exit(f"Training stopped: {error} Nothing was saved. Its log: {running}")
    except KeyboardInterrupt:  # Ctrl+C
        sys.exit(f"\nTraining interrupted. Nothing was saved. Its log: {running}")
    finally:  # in every case, even after an error
        log.close()

    keep_previous(args.out)
    ppo.save_policy(policy, args.out)
    final_log = args.out.with_suffix(".csv")
    keep_previous(final_log)
    running.replace(final_log)
    print(f"Weights saved: {args.out}")
    print(f"Log saved: {final_log}")
    print(f"Duration: {time.time() - log.began:.0f} s")


# --- Watching ----------------------------------------------------------------


def starting_points(args: argparse.Namespace) -> Iterator[tuple[str, float, float]]:
    """The title, the angle (rad) and the speed of each episode to show, without end."""
    # yield gives one value, then waits until the next one is asked for.
    # count gives args.seed, args.seed + 1, args.seed + 2... without end.
    for seed in itertools.count(args.seed):
        if args.angle is None:
            yield f"Episode {seed}", *pendulum_env.episode_start(args.start, seed)
        else:
            yield f"Start at {args.angle:g} degrees, at rest", math.radians(args.angle), 0.0


def play_episodes(window, model: mujoco.MjModel, data: mujoco.MjData, policy: ppo.Policy,
                  starts: Iterator[tuple[str, float, float]]) -> None:
    """Play one episode after another, at their real speed, until the window is closed."""
    action_seconds = model.opt.timestep * pendulum_env.PHYSICS_STEPS
    for title, angle, speed in starts:
        pendulum_env.put_at(model, data, angle, speed)
        print(title)
        next_time = time.perf_counter()
        for _ in range(pendulum_env.EPISODE_STEPS):
            if not window.is_running():  # closed by the user
                return
            pendulum_env.act_once(model, data, policy.best_action)
            window.sync()  # draw the new position
            # Wait for the moment of the next action, to show the real speed.
            next_time += action_seconds
            time.sleep(max(0, next_time - time.perf_counter()))


def render(args: argparse.Namespace) -> None:
    """Show the pendulum in a window, one episode after another, until the window is closed.

    Nothing is learned here, and no GPU is needed for the computation: one
    pendulum, simulated by native MuJoCo on the CPU.
    """
    # Without a screen, MuJoCo would stop with a message hard to understand.
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        sys.exit("No screen was found, so no window can be opened (for example over SSH). "
                 "Make a GIF instead: python make_gif.py")
    path = find_weights(args.weights)
    policy = ppo.load_policy(path, pendulum_env.OBS_DIM, pendulum_env.ACTION_DIM)
    print(f"Weights: {path}")

    import mujoco.viewer  # only here: the training needs no window

    model = pendulum_env.load_model()
    data = mujoco.MjData(model)
    print("Close the window, or press Ctrl+C here, to stop. The mouse turns the view.")
    others = set(threading.enumerate())
    # "passive": the window only draws, in a thread of its own (a part of the
    # program that runs at the same time). Our loop moves the pendulum.
    with mujoco.viewer.launch_passive(model, data) as window:
        # Look at the pivot from the side, as the camera of the model does.
        window.cam.lookat[:] = (0, 0, 0.5)
        window.cam.distance, window.cam.azimuth, window.cam.elevation = 2.5, 90, 0
        try:
            play_episodes(window, model, data, policy, starting_points(args))
        except KeyboardInterrupt:  # Ctrl+C in the terminal: close the window too
            print()
    # Leaving "with" asks the window to close, but does not wait. If the program
    # ended while its thread is still drawing, it could freeze instead of ending.
    for thread in set(threading.enumerate()) - others:
        thread.join(timeout=5)  # wait for its end, 5 seconds at most


# --- Command line ------------------------------------------------------------


def positive(text: str) -> int:
    """A whole number of at least 1, for the options that need one."""
    number = int(text)  # not a number: ValueError, that argparse turns into a message
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {number}")
    return number


def seed_number(text: str) -> int:
    """A number that PyTorch accepts as a seed, for --seed."""
    number = int(text)
    if not 0 <= number < 2**32:
        raise argparse.ArgumentTypeError(f"must be between 0 and {2**32 - 1}, not {number}")
    return number


def degrees(text: str) -> float:
    """An angle in degrees, for --angle."""
    number = float(text)
    if not math.isfinite(number):  # float accepts the words "nan" and "inf"
        raise argparse.ArgumentTypeError(f"must be a number, not {text}")
    return number


# What each setting of PPO does, in one line, for the help. More in ppo.py, class Settings.
SETTINGS_HELP = {
    "steps_per_collection": "actions of each pendulum before each update of the networks",
    "epochs": "how many times each collection is used to learn",
    "batches": "in how many parts a collection is cut; one change of the weights per part",
    "learning_rate": "size of each change of the weights; too large, the training becomes unstable",
    "reward_scale": "the rewards are multiplied by this for the learning",
    "gamma": "how much the future counts, from 0 to 1; closer to 1 looks further ahead",
    "gae_lambda": "how far the real rewards are followed before trusting the critic, from 0 to 1",
    "clip": "beyond this change in the probability of an action, the actor gains nothing more; 0.2 is 20 percent",
    "max_change": "a batch is skipped while the policy has moved further than this during the update",
    "value_weight": "weight of the error of the critic in the total loss",
    "entropy_weight": "bonus for keeping some noise in the actions; 0 is no bonus",
}

EXAMPLES = """examples:
  python pendulum.py train                                  the training of the lesson
  python pendulum.py train --start upright --steps 12000000 the easy case: only stay up
  python pendulum.py train --seed 2 --learning-rate 0.001   another seed, another setting
  python pendulum.py render                                 watch the result
  python pendulum.py render --start anywhere --seed 5       from any position
  python pendulum.py render --angle 90                      from the horizontal
"""


def command_line() -> argparse.ArgumentParser:
    """Describe the commands and their options; argparse reads them and writes the help."""
    # The "Raw" formatter keeps the lines of the examples as they are written.
    parser = argparse.ArgumentParser(description="Train the motorized pendulum, or watch it.",
                                     usage="python pendulum.py {train,render} [options]",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", metavar="command")

    summary = "train the networks from zero, and save their weights"
    command = commands.add_parser("train", help=summary, description=f"train: {summary}.",
                                  usage="python pendulum.py train [options]")
    # argparse writes the default value in place of %(default)s.
    command.add_argument("--start", choices=pendulum_env.STARTS, default="anywhere",
                         help="where the episodes begin; upright is the easy case: only stay up "
                              "(default: %(default)s)")
    command.add_argument("--seed", type=seed_number, default=1, metavar="N",
                         help="another number gives another training (default: %(default)s)")
    command.add_argument("--steps", type=positive, default=20_000_000, metavar="N",
                         help="actions in all, every pendulum together; fewer is faster, but learns less "
                              "(default: %(default)s)")
    command.add_argument("--num-envs", type=positive, default=1024, metavar="N",
                         help="pendulums simulated together; lower it if the GPU lacks memory "
                              "(default: %(default)s)")
    command.add_argument("--out", type=Path, metavar="FILE",
                         help="file of the weights, the log goes next to it "
                              "(default: checkpoints/policy.npz, in the folder of the lesson)")
    command.set_defaults(run=train, out=TRAINED)
    # One option per setting of PPO, with its type and default value: gae_lambda gives --gae-lambda.
    group = command.add_argument_group("settings of PPO")
    for field in fields(ppo.Settings):
        group.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default,
                           metavar="N" if type(field.default) is int else "X",
                           help=SETTINGS_HELP[field.name] + " (default: %(default)s)")

    summary = "open a window, and show the pendulum driven by the saved weights"
    watch = commands.add_parser("render", help=summary, description=f"render: {summary}.",
                                usage="python pendulum.py render [options]")
    watch.set_defaults(run=render)
    watch.add_argument("--weights", type=Path, metavar="FILE",
                       help="file of the weights (default: yours if you have trained, or else those of the lesson)")
    # One or the other: argparse refuses the two together.
    position = watch.add_mutually_exclusive_group()
    position.add_argument("--start", choices=pendulum_env.STARTS, default="hanging",
                          help="where the episodes begin, at random around it (default: hanging)")
    position.add_argument("--angle", type=degrees, metavar="DEGREES",
                          help="begin exactly here, at rest: 0 hangs down, 90 is horizontal, 180 is upright, "
                               "-90 is horizontal on the other side")
    watch.add_argument("--seed", type=seed_number, default=0, metavar="N",
                       help="number of the first episode, with --start (default: 0)")

    # The general help also shows the options of both commands: one page for everything.
    parser.epilog = "\n".join([command.format_help(), watch.format_help(), EXAMPLES])
    return parser


def main() -> None:
    parser = command_line()
    args = parser.parse_args()
    if args.command is None:  # nothing was asked: show what can be
        parser.print_help()
    else:
        args.run(args)


if __name__ == "__main__":
    main()
