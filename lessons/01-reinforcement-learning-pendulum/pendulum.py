"""Train the motorized pendulum.

    python pendulum.py train      train the networks from zero, and save their weights
    python pendulum.py train -h   the settings that can be changed

The weights are saved in checkpoints/policy.npz, next to the log of the
training, checkpoints/policy.csv. Measure the result with: python evaluate.py
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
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


# --- Command line ------------------------------------------------------------


def positive(text: str) -> int:
    """A whole number of at least 1, for the options that need one."""
    number = int(text)  # not a number: ValueError, that argparse turns into a message
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {number}")
    return number


def command_line() -> argparse.ArgumentParser:
    """Describe the commands and their options; argparse reads them and writes the help."""
    parser = argparse.ArgumentParser(description="Train the motorized pendulum.")
    commands = parser.add_subparsers(dest="command", metavar="command")

    command = commands.add_parser("train", help="train the networks from zero, and save their weights",
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    command.set_defaults(run=train)
    command.add_argument("--start", choices=pendulum_env.STARTS, default="anywhere",
                         help="where the episodes begin; upright is the easy case: only stay up")
    command.add_argument("--seed", type=int, default=1, help="another number gives another training")
    command.add_argument("--steps", type=positive, default=20_000_000, help="actions in all, every pendulum together")
    command.add_argument("--num-envs", type=positive, default=1024,
                         help="pendulums simulated together; lower it if the GPU lacks memory")
    command.add_argument("--out", type=Path, default=TRAINED, help="file of the weights; the log goes next to it")
    # One option per setting of PPO, with its type and default value: gae_lambda gives --gae-lambda.
    group = command.add_argument_group("settings of PPO (explained in ppo.py, class Settings)")
    for field in fields(ppo.Settings):
        kind = type(field.default)
        group.add_argument("--" + field.name.replace("_", "-"), type=kind, default=field.default, help=kind.__name__)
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
