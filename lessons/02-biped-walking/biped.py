"""Train the biped to move forward, or watch it.

    python biped.py train     train the networks from zero, and save their weights
    python biped.py render    open a window, and show the biped driven by the saved weights

All the options are explained by: python biped.py -h

train saves the weights in checkpoints/policy.npz, next to the log of the
training, checkpoints/policy.csv, and to its settings, checkpoints/policy.json.
train --preset walk starts from the settings saved in presets/walk.json, and
saves in checkpoints/walk.npz; a policy.json copied into presets/ is a preset.
render uses the weights, and the settings of the fall: yours if you have
trained, or else the walk given with the lesson, policies/walk.npz. The
lesson gives one policy per behaviour in policies/ (stand, limp, walk, run,
fall): --weights policies/run.npz chooses one. To measure and draw the biped:
evaluate.py, plot.py and make_gif.py.
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import mujoco
import torch

import biped_env
import ppo

HERE = Path(__file__).resolve().parent
TRAINED = HERE / "checkpoints" / "policy.npz"  # what you train yourself
LESSON = HERE / "policies"  # the weights given with the lesson, one file per behaviour
LESSON_WALK = LESSON / "walk.npz"  # used when you have not trained yet
PRESETS = HERE / "presets"  # the saved sets of settings: python biped.py train --preset walk
NUM_ENVS = 1024  # robots simulated together, by default

# The settings of PPO for this robot; the others are those of lesson 01. The
# pendulum needed two additions to learn: smaller rewards, and a limit on the
# change of the policy. Compared on the biped, they brought no clear gain: they
# are turned off here (1 changes nothing, and nothing is above inf, infinity).
SETTINGS = ppo.Settings(gamma=0.99, entropy_weight=0.005, reward_scale=1.0, max_change=math.inf)


# --- Which files -------------------------------------------------------------


def find_weights(chosen: Path | None = None) -> Path:
    """The weights to use: the chosen file, or else yours, or else the walk of the lesson."""
    if chosen is not None:
        return chosen  # ppo.load_policy checks that it exists
    if TRAINED.is_file():
        return TRAINED
    others = sorted(path.name for path in TRAINED.parent.glob("*.npz"))
    if others:  # trained with --preset: the weights carry the name of the preset
        sys.exit(f"There is no {TRAINED.name}, but {TRAINED.parent} holds {', '.join(others)}. "
                 f"Choose one with --weights, as --weights checkpoints/{others[0]}, "
                 f"or those of the lesson, as --weights policies/{LESSON_WALK.name}")
    if LESSON_WALK.is_file():
        print(f"You have not trained yet: the weights of the lesson are used, policies/{LESSON_WALK.name} "
              "(the walk). Another behaviour: --weights policies/run.npz (stand, limp, walk, run, fall)")
        return LESSON_WALK
    sys.exit("There are no weights yet. Train the walk of the lesson first (about 7.5 minutes): "
             "python biped.py train --preset walk")


def output_file(weights: Path, suffix: str) -> Path:
    """Where a result about these weights is written: next to them, policy.npz gives policy.gif.

    For the weights of the lesson, in checkpoints/ instead: policies/ stays as it
    was given, and policies/run.npz gives checkpoints/run.gif.
    """
    folder = TRAINED.parent if weights.resolve().parent == LESSON.resolve() else weights.parent
    return folder / (weights.stem + suffix)


def settings_file(weights: Path) -> Path:
    """The file of the settings of a training, next to its weights: policy.npz gives policy.json."""
    return weights.with_suffix(".json")


def whole_number(name: str, value, kind) -> int:
    """A whole number read from a settings file, checked as its option checks it (kind: positive, seed_number)."""
    if type(value) is not int:  # type, not isinstance: True and False are kinds of int in Python
        raise ValueError(f"{name} must be a whole number, not {value!r}")
    try:
        return kind(str(value))
    except argparse.ArgumentTypeError as error:
        raise ValueError(f"{name} {error}") from None


def same_type(name: str, value, default):
    """A setting read from a file, a number of the type of its default value: a float accepts a whole number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, not {value!r}")
    if isinstance(default, int) and not isinstance(value, int):
        raise ValueError(f"{name} must be a whole number, not {value!r}")
    return value  # too large or not finite: the check of its settings says so


@dataclass(frozen=True)
class MirrorSettings:
    """A setting of the learning, not of the robot: it is never given to BipedEnv."""

    mirror_weight: float = 0.0  # weight of the mirror loss (see mirror_loss); 0: the legs are free to differ

    def check(self) -> None:
        """Stop with ValueError if a setting is impossible."""
        biped_env.check_numbers(self)
        if self.mirror_weight < 0:
            raise ValueError(f"mirror_weight cannot be negative, not {self.mirror_weight}: 0 switches it off.")


def mirror_parts(policy: ppo.Policy, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The actions in each situation, the mirror of the actions in the mirrored situation, the noise of both."""
    actions = policy.actor(obs)
    mirrored = biped_env.mirror_action(policy.actor(biped_env.mirror_obs(obs)))
    noise = policy.log_std.exp()
    return actions, mirrored, noise * biped_env.mirror_action(noise)


@torch.no_grad()  # a measure: nothing is learned from it
def mirror_gap(policy: ppo.Policy, obs: torch.Tensor) -> torch.Tensor:
    """How far the policy is from acting alike with both legs, in noise widths, for each motor on average.

    0 when the policy answers the mirror of a situation with the mirror of its
    answer. The robots of tries 4 to 7 of the gallery: about 8.
    """
    actions, mirrored, noise = mirror_parts(policy, obs)
    return ((actions - mirrored).abs() / noise.sqrt()).mean()


def mirror_loss(policy: ppo.Policy, obs: torch.Tensor) -> torch.Tensor:
    """The mirror loss: 0 when both legs act alike, larger otherwise (decision D-045).

    For each situation of the batch, the gap between the actions and the
    mirror of the actions in the mirrored situation, squared and divided by
    the noise: the same scale while the noise drops during the training, as
    PPO. The noise in this division is not learned (detach): otherwise more
    noise would lower the loss. Then the gap between the noise of the two legs.
    """
    actions, mirrored, noise = mirror_parts(policy, obs)
    gap = ((actions - mirrored) ** 2 / (2 * noise.detach())).sum(-1).mean()
    log_std = policy.log_std
    return gap + ((log_std - biped_env.mirror_action(log_std)) ** 2).sum()


def mirror_term(weight: float, gaps: list) -> Callable[[ppo.Policy, torch.Tensor], torch.Tensor]:
    """The function given to ppo.train as extra_loss: the mirror loss times its weight.

    It also measures the mirror gap of each batch, into `gaps`, whatever the
    weight: the log compares trainings with and without the loss.
    """
    def extra_loss(policy: ppo.Policy, obs: torch.Tensor) -> torch.Tensor:
        gaps.append(mirror_gap(policy, obs))
        if not weight:
            return torch.zeros((), device=obs.device)  # adding 0 changes nothing to the learning
        return weight * mirror_loss(policy, obs)

    return extra_loss


# What a settings file holds: three numbers, then five parts of settings with
# the values of the lesson for what they do not give. The lambdas find seed_number,
# positive and SETTINGS when they are called: they are written further down.
WHOLE_NUMBERS = {"seed": lambda text: seed_number(text), "steps": lambda text: positive(text),
                 "num_envs": lambda text: positive(text)}
PARTS = {"ppo": lambda: SETTINGS, "reward": biped_env.RewardSettings, "fall": biped_env.FallSettings,
         "start": biped_env.StartSettings, "mirror": lambda: MirrorSettings()}
NOT_SETTINGS = {"versions", "preset", "saved_at"}  # written by train, to read for a person only


def read_settings(path: Path, needed: tuple[str, ...] = ()) -> dict:
    """The settings saved in a file, a preset or the policy.json of a training, all checked.

    Gives the numbers found (seed, steps, num_envs) and the five parts (ppo,
    reward, fall, start, mirror), complete: what the file does not give keeps the value of the
    lesson. A part of needed must be in the file. Stops with ValueError or KeyError.
    """
    if path.stat().st_size > 100_000:  # a few hundred bytes are expected: not read
        raise ValueError("the file is far too large")
    everything = json.loads(path.read_text())
    if not isinstance(everything, dict):
        raise ValueError("it does not hold names and values")
    # repr puts quotes and shows strange characters as codes, instead of sending them to the terminal.
    if unknown := sorted(set(everything) - set(WHOLE_NUMBERS) - set(PARTS) - NOT_SETTINGS):
        raise ValueError(f"unknown parts: {', '.join(map(repr, unknown))}")
    for part in needed:
        everything[part]  # KeyError if it is missing
    settings = {name: whole_number(name, everything[name], kind)
                for name, kind in WHOLE_NUMBERS.items() if name in everything}
    for part, lesson in PARTS.items():
        values = everything.get(part, {})
        if not isinstance(values, dict):
            raise ValueError(f"its part \"{part}\" is not a list of names and values")
        defaults = lesson()
        names = {field.name for field in fields(defaults)}
        if unknown := sorted(set(values) - names):  # := names the result, to use it in the message
            raise ValueError(f"unknown settings of the {part}: {', '.join(map(repr, unknown))}")
        checked = {name: same_type(name, value, getattr(defaults, name)) for name, value in values.items()}
        settings[part] = replace(defaults, **checked)  # a missing setting keeps the value of the lesson
    for name, value in asdict(settings["ppo"]).items():  # the other parts check this in their own check
        # Only max_change may be infinite (inf: no limit); 1e999 in a file is read as infinite.
        if name == "max_change" and value == math.inf:
            continue
        if abs(value) > 1e12 or not math.isfinite(value):  # abs first: math.isfinite(10**400) fails
            raise ValueError(f"{name} must be a finite number of a sensible size, not {value}")
    settings["ppo"].check(settings.get("num_envs", NUM_ENVS))
    settings["reward"].check()
    settings["fall"].check()
    settings["start"].check()
    settings["mirror"].check()
    return settings


# JSONDecodeError and UnicodeDecodeError are kinds of ValueError; KeyError: a missing part;
# RecursionError: brackets nested thousands of times, more than json can read.
READING_ERRORS = (OSError, ValueError, KeyError, RecursionError)


def rules_of(weights: Path) -> tuple[biped_env.RewardSettings, biped_env.FallSettings]:
    """The settings of the reward and of the fall the weights were trained with, read from their settings file.

    A robot is watched and measured with the rules of its training: a robot
    trained with a stricter fall would otherwise seem to fall less. Weights
    without a settings file (trained before it existed) get the rules of the lesson.
    """
    path = settings_file(weights)
    if not path.is_file():
        print(f"No settings file next to the weights ({path.name}): the rules of the lesson are used.")
        return biped_env.RewardSettings(), biped_env.FallSettings()
    try:
        settings = read_settings(path, needed=("reward", "fall"))
    except READING_ERRORS as error:
        sys.exit(f"Could not read the settings file {path}: {error}")
    return settings["reward"], settings["fall"]


def find_preset(text: str) -> Path:
    """The file of a preset: a path ending in .json, or a name looked for in presets/, next to this file."""
    if text.endswith(".json"):
        return Path(text)
    # Letters, digits and - only: a name cannot lead out of presets/ (no / nor ..).
    if not re.fullmatch(r"[A-Za-z0-9-]+", text):
        sys.exit(f"A preset is a name of letters, digits and -, or a file ending in .json, not {text!r}")
    return PRESETS / f"{text}.json"


def preset_defaults(text: str) -> dict:
    """The settings of a preset, as default values of the options of train: an option given still wins."""
    path = find_preset(text)
    if not path.is_file():
        known = sorted(found.stem for found in PRESETS.glob("*.json"))
        sys.exit(f"No preset {path}. The presets of the lesson: {', '.join(known) or 'none'}")
    try:
        settings = read_settings(path)
    except READING_ERRORS as error:
        sys.exit(f"Could not read the preset {path}: {error}")
    defaults = {name: value for name, value in settings.items() if name in WHOLE_NUMBERS}
    for part in PARTS:
        defaults.update(asdict(settings[part]))
    # Only the name of the file is kept in policy.json: a full path would show the folders of the person.
    defaults.update(preset=path.name, out=HERE / "checkpoints" / f"{path.stem}.npz")
    return defaults


def stage_file(weights: Path, percent: float) -> Path:
    """The weights saved at a percent of the training: walk.npz at 5 % gives walk.at05.npz."""
    return weights.with_name(f"{weights.stem}.at{percent:02g}.npz")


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
        # How long an episode lasts, in actions: all the actions, shared between
        # the episodes that ended. None when none did (an empty cell in the file).
        ended = numbers["falls"] + numbers["time_limits"] + numbers["diverged"]
        length = round(numbers["actions"] / ended) if ended else None
        row = {**numbers, "episode_length": length, "seconds": round(seconds, 1)}
        if self.table is None:  # the first row gives the names of the columns
            # Without lineterminator, csv ends its lines as Windows does, and git complains.
            self.table = csv.DictWriter(self.file, row.keys(), lineterminator="\n")
            self.table.writeheader()
        self.table.writerow(row)
        if numbers["update"] % 10 == 0 or numbers["update"] in (1, numbers["updates"]):
            print(f"Update {numbers['update']}/{numbers['updates']} | {numbers['steps']:,} steps "
                  f"| mean reward {numbers['mean_reward']:.3f} | episodes of {length or '?'} actions "
                  f"| noise {numbers['noise']:.2f} "
                  f"| {numbers['steps'] / seconds:,.0f} steps/s | {seconds:.0f} s")

    def close(self) -> None:
        self.file.close()


def train(args: argparse.Namespace) -> None:
    """Train a new policy from zero with the settings of the command line, and save it."""
    if args.out.suffix != ".npz":
        sys.exit(f"The output file must end with .npz: {args.out}")
    if args.out.is_dir():  # found now rather than after the training
        sys.exit(f"The output file is an existing folder: {args.out}")
    preset_file = getattr(args, "preset_file", None)
    if preset_file is not None and settings_file(args.out).resolve() == preset_file.resolve():
        sys.exit(f"The settings of the training would replace the preset {preset_file}: choose another --out")
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)  # the folder of the output, made now
    except OSError as error:
        sys.exit(f"Cannot make the folder of the output file {args.out}: {error}")
    # vars turns the options into a dictionary; the settings are picked from it by name.
    settings, reward, fall, start, mirror = (
        kind(**{f.name: vars(args)[f.name] for f in fields(kind)})
        for kind in (ppo.Settings, biped_env.RewardSettings, biped_env.FallSettings, biped_env.StartSettings,
                     MirrorSettings))
    try:
        settings.check(args.num_envs)
        reward.check()
        fall.check()
        start.check()
        mirror.check()
    except ValueError as error:
        sys.exit(f"Impossible settings: {error}")

    print(f"GPU: {biped_env.start_gpu()}")
    options = {"seed": args.seed, "steps": args.steps, "num_envs": args.num_envs}
    everything = {**options, "ppo": asdict(settings), "reward": asdict(reward), "fall": asdict(fall),
                  "start": asdict(start), "mirror": asdict(mirror), "versions": {"PyTorch": torch.__version__, "MuJoCo": mujoco.__version__}}
    if args.preset is not None:
        everything["preset"] = args.preset
        print(f"Preset: {args.preset}")
    description = " | ".join([
        " ".join(f"{name}={value}" for name, value in {**options, **asdict(settings)}.items()),
        "reward: " + " ".join(f"{name}={value}" for name, value in asdict(reward).items()),
        "fall: " + " ".join(f"{name}={value}" for name, value in asdict(fall).items()),
        "start: " + " ".join(f"{name}={value}" for name, value in asdict(start).items()),
        "mirror: " + " ".join(f"{name}={value}" for name, value in asdict(mirror).items()),
        f"PyTorch {torch.__version__}, MuJoCo {mujoco.__version__}"])
    print(f"Training: {description}")

    # The log has another name during the training: an interrupted training must
    # not replace the log of the last complete one.
    running = args.out.with_suffix(".running.csv")
    log = Log(running, description)
    try:
        env = biped_env.BipedEnv(args.num_envs, seed=args.seed, reward=reward, fall=fall, start=start)

        gaps = []  # the mirror gap of each batch used in the update
        extra_loss = mirror_term(mirror.mirror_weight, gaps)

        def report(numbers: dict) -> None:
            """One update is over: add what the environment counted, and write the log."""
            actions = args.num_envs * settings.steps_per_collection
            # One number for the update: the mean of its batches, read from the GPU once.
            gap = torch.stack(gaps).mean().item() if gaps else math.nan
            gaps.clear()
            log.add({**numbers, "mirror_gap": gap, **env.take_counts(), "actions": actions})

        # The update at which each percent of the training is reached, computed as ppo.train does.
        steps_per_update = args.num_envs * settings.steps_per_collection
        updates = max(1, args.steps // steps_per_update)
        stages = {percent: max(1, round(percent / 100 * updates)) for percent in args.save_at}
        kept = {}  # percent: (actions done, a copy of the policy then)

        def keep_stages(number: int, policy: ppo.Policy) -> None:
            """Copy the policy at the updates of --save-at; written at the end, with the final weights."""
            for percent, update in stages.items():
                if update == number:
                    kept[percent] = number * steps_per_update, copy.deepcopy(policy)

        policy = ppo.train(env, settings, args.steps, args.seed, report, keep_stages, extra_loss)
    except ppo.TrainingDiverged as error:
        sys.exit(f"Training stopped: {error} Nothing was saved. Its log: {running}")
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"The GPU lacks memory for {args.num_envs} robots: lower --num-envs. Nothing was saved.")
    except KeyboardInterrupt:  # Ctrl+C
        sys.exit(f"\nTraining interrupted. Nothing was saved. Its log: {running}")
    finally:  # in every case, even after an error
        log.close()

    keep_previous(args.out)
    ppo.save_policy(policy, args.out)
    # The settings go with the weights, kept and replaced together.
    keep_previous(settings_file(args.out))
    # inf (max_change) is written Infinity: Python reads it back, strict JSON readers may not.
    settings_file(args.out).write_text(json.dumps(everything, indent=2) + "\n")
    # The early stages, with their settings: evaluate.py, plot.py and make_gif.py read them as any weights.
    for percent, (steps, stage) in kept.items():
        path = stage_file(args.out, percent)
        keep_previous(path)
        ppo.save_policy(stage, path)
        keep_previous(settings_file(path))
        settings_file(path).write_text(json.dumps({**everything, "saved_at": {"percent": percent, "steps": steps}},
                                                  indent=2) + "\n")
        print(f"Weights at {percent:g} % of the training ({steps:,} actions): {path}")
    final_log = args.out.with_suffix(".csv")
    keep_previous(final_log)
    running.replace(final_log)
    print(f"Weights saved: {args.out}")
    print(f"Settings saved: {settings_file(args.out)}")
    print(f"Log saved: {final_log}")
    print(f"Duration: {time.time() - log.began:.0f} s")


# --- Watching ----------------------------------------------------------------


def play_episodes(window, model: mujoco.MjModel, data: mujoco.MjData, policy: ppo.Policy, first: int,
                  fall: biped_env.FallSettings) -> None:
    """Play one episode after another, at their real speed, until the window is closed.

    Each episode ends by the rules of the training, those of biped_env.py: a
    fall (by the settings `fall`), the end of the 16 seconds, or a diverged
    simulation.
    """
    action_seconds = model.opt.timestep * biped_env.PHYSICS_STEPS
    # count gives first, first + 1, first + 2... without end.
    for seed in itertools.count(first):
        biped_env.put_at(model, data, biped_env.episode_start(seed))
        # The rules count with tensors, one value per robot: here, a single one.
        falling_steps, steps = torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)
        next_time = time.perf_counter()
        while True:
            if not window.is_running():  # closed by the user
                return
            positions, speeds = biped_env.act_once(model, data, policy.best_action)
            steps += 1
            falling_steps = biped_env.count_falling_steps(falling_steps, positions, fall)
            diverged = biped_env.has_diverged(positions, speeds)
            fallen, time_over = biped_env.how_episodes_end(falling_steps, steps, diverged, fall)
            window.sync()  # draw the new position
            # Wait for the moment of the next action, to show the real speed.
            next_time += action_seconds
            time.sleep(max(0, next_time - time.perf_counter()))
            if diverged | fallen | time_over:
                break
        seconds = int(steps) * action_seconds
        if diverged:
            print(f"Episode {seed}: the simulation diverged after {seconds:.1f} s; the next episode begins")
        else:
            end = "fell" if fallen else "time over"
            print(f"Episode {seed}: {data.qpos[biped_env.X]:.1f} m in {seconds:.1f} s, {end}")


def render(args: argparse.Namespace) -> None:
    """Show the biped in a window, one episode after another, until the window is closed.

    Nothing is learned here, and no GPU is needed for the computation: one
    biped, simulated by native MuJoCo on the CPU.
    """
    # Without a screen, MuJoCo would stop with a message hard to understand.
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        sys.exit("No screen was found, so no window can be opened (for example over SSH). "
                 "Run this command on the computer itself, or with a remote desktop.")
    path = find_weights(args.weights)
    policy = ppo.load_policy(path, biped_env.OBS_DIM, biped_env.ACTION_DIM)
    print(f"Weights: {path}")
    _, fall = rules_of(path)  # _: the reward, not needed to watch
    print("Fall: " + " ".join(f"{name}={value}" for name, value in asdict(fall).items()))

    import mujoco.viewer  # only here: the training needs no window

    model = biped_env.load_model()
    data = mujoco.MjData(model)
    print("Close the window, or press Ctrl+C here, to stop. The mouse turns the view.")
    others = set(threading.enumerate())
    # "passive": the window only draws, in a thread of its own (a part of the
    # program that runs at the same time). Our loop moves the robot.
    with mujoco.viewer.launch_passive(model, data) as window:
        # Seen from the side, and following the pelvis as the robot walks away.
        window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        window.cam.trackbodyid = model.body("pelvis").id
        window.cam.distance, window.cam.azimuth, window.cam.elevation = 3.0, 90, -10
        try:
            play_episodes(window, model, data, policy, args.seed, fall)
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


def percents(text: str) -> list[float]:
    """Percents of the training, separated by commas, for --save-at: 2,5,10,25."""
    values = sorted({float(part) for part in text.split(",")})  # not a number: ValueError, a message of argparse
    for value in values:
        if not 0 < value < 100:  # nan is not between them either
            raise argparse.ArgumentTypeError(f"each percent must be above 0 and below 100, not {value:g}")
    return values


def seed_number(text: str) -> int:
    """A number that PyTorch accepts as a seed, for --seed."""
    number = int(text)
    if not 0 <= number < 2**32:
        raise argparse.ArgumentTypeError(f"must be between 0 and {2**32 - 1}, not {number}")
    return number


# What each setting of PPO does, in one line, for the help. More in ppo.py, class Settings.
SETTINGS_HELP = {
    "steps_per_collection": "actions of each robot before each update of the networks",
    "epochs": "how many times each collection is used to learn",
    "batches": "in how many parts a collection is cut; one change of the weights per part",
    "learning_rate": "size of each change of the weights; too large, the training becomes unstable",
    "reward_scale": "the rewards are multiplied by this for the learning",
    "gamma": "how much the future counts, from 0 to 1; closer to 1 looks further ahead",
    "gae_lambda": "how far the real rewards are followed before trusting the critic, from 0 to 1",
    "clip": "beyond this change in the probability of an action, the actor gains nothing more; 0.2 is 20 percent",
    "max_change": "a batch is skipped while the policy has moved further than this during the update; inf is no limit",
    "value_weight": "weight of the error of the critic in the total loss",
    "entropy_weight": "bonus for keeping some noise in the actions; 0 is no bonus",
}

# What each setting of the reward and of the fall does. More in biped_env.py.
REWARD_HELP = {
    "pitch_strictness": "how fast the points drop when the torso leans",
    "height_strictness": "how fast the points drop when the pelvis is not at its standing height",
    "alive_points": "points for each action (50 per second), standing still included",
    "speed_points": "points for each m/s forward, at each action",
    "slowest": "m/s: going back faster than this costs nothing more",
    "fastest": "m/s: going faster than this brings nothing more",
    "target_points": "points for each action at the target speed, fewer away from it; 0: off",
    "target_speed": "m/s: the speed asked by target_points; 0 asks the robot to stand still",
    "target_width": "m/s: this far from the target speed, about a third of the points",
    "order_cost": "cost of strong orders to the motors",
    "rocking_cost": "cost of rocking the torso back and forth",
    "step_points": "points for each step: the foot behind passes in front",
    "step_gap": "m: a step counts when the foot passes in front by at least this",
    "step_lift": "s: a step pays only if its foot was in the air this long since the last step; 0: always",
    "step_travel": "m: a step pays only if the feet went forward this much since the last step; 0: always",
    "pause_gap": "m: a step pays nothing if, since the last step, both feet stood on the ground this close; 0: off",
    "pause_cost": "points lost for each second with both feet on the ground, side by side",
    "pause_width": "m: feet closer than this, forward, are side by side (for pause_cost)",
    "flight_points": "points for each second with both feet in the air, as in a run",
    "lift_points": "points for each second with one foot in the air and the other on the ground",
    "lift_height": "m: a foot higher than this is in the air",
    "longest_lift": "s: a foot in the air longer than this brings nothing more",
    "symmetry_cost": "cost of a step unlike the previous one, in length and in duration",
}
FALL_HELP = {
    "lowest_height": "m: a pelvis lower than this is falling",
    "largest_pitch": "rad: a torso leaning more than this is falling",
    "fall_steps": "actions in a row spent falling that make a fall",
    "fall_penalty": "points lost at a fall",
}
MIRROR_HELP = {
    "mirror_weight": "weight of the mirror loss, which asks both legs to act alike; 0: off",
}
START_HELP = {
    "mirror_share": "share of the starts with the left leg in front, the mirror of the others; "
                    "0.5: as many on each side",
}

EXAMPLES = """examples:
  python biped.py train --preset walk                    the training of the walk of the lesson
  python biped.py train                                  the default reward: it pays the speed
  python biped.py train --seed 2 --learning-rate 0.001   another seed, another setting
  python biped.py train --num-envs 256                   for a GPU with little memory; slower
  python biped.py train --order-cost 0 --fall-steps 5    another reward, another fall
  python biped.py train --preset walk --seed 2           the settings of presets/walk.json, another seed
  python biped.py train --save-at 5,25                   also the weights at 5 % and 25 % of the training
  python biped.py render                                 watch the robot you trained
  python biped.py render --seed 5                        from other starting positions
"""


def add_settings(command: argparse.ArgumentParser, title: str, defaults, helps: dict) -> None:
    """One option per setting, with its type and default value: gae_lambda gives --gae-lambda."""
    group = command.add_argument_group(title)
    for name, value in asdict(defaults).items():
        group.add_argument("--" + name.replace("_", "-"), type=type(value), default=value,
                           metavar="N" if isinstance(value, int) else "X",
                           help=helps[name] + " (default: %(default)s)")


def command_line(preset: dict | None = None) -> argparse.ArgumentParser:
    """Describe the commands and their options; argparse reads them and writes the help.

    preset: default values that replace those of the lesson, read from a preset.
    """
    # The "Raw" formatter keeps the lines of the examples as they are written.
    parser = argparse.ArgumentParser(description="Train the biped to move forward, or watch it.",
                                     usage="python biped.py {train,render} [options]",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", metavar="command")

    summary = "train the networks from zero, and save their weights"
    command = commands.add_parser("train", help=summary, description=f"train: {summary}.",
                                  usage="python biped.py train [options]")
    # argparse writes the default value in place of %(default)s.
    command.add_argument("--seed", type=seed_number, default=1, metavar="N",
                         help="another number gives another training (default: %(default)s)")
    command.add_argument("--steps", type=positive, default=50_000_000, metavar="N",
                         help="actions in all, every robot together; fewer is faster, but learns less "
                              "(default: %(default)s)")
    command.add_argument("--num-envs", type=positive, default=NUM_ENVS, metavar="N",
                         help="robots simulated together; lower it if the GPU lacks memory "
                              "(default: %(default)s)")
    command.add_argument("--out", type=Path, metavar="FILE",
                         help="file of the weights, the log and the settings go next to it "
                              "(default: checkpoints/policy.npz, in the folder of the lesson)")
    command.add_argument("--save-at", type=percents, default=[], metavar="P,P",
                         help="also save the weights at these percents of the training, as policy.at05.npz "
                              "for 5: the robot at an early stage (default: none)")
    command.add_argument("--preset", metavar="NAME",
                         help="start from the settings of presets/NAME.json (or of a file ending in .json); "
                              "the other options still change them; the weights go to checkpoints/NAME.npz")
    command.set_defaults(run=train, out=TRAINED)
    add_settings(command, "settings of PPO", SETTINGS, SETTINGS_HELP)
    add_settings(command, "settings of the reward (points, a cost or a strictness at 0: term off)", biped_env.RewardSettings(), REWARD_HELP)
    add_settings(command, "settings of the fall", biped_env.FallSettings(), FALL_HELP)
    add_settings(command, "settings of the starts of the training", biped_env.StartSettings(), START_HELP)
    add_settings(command, "settings of the mirror loss", MirrorSettings(), MIRROR_HELP)
    command.set_defaults(**(preset or {}))  # after the options: the preset replaces their default values

    summary = "open a window, and show the biped driven by the saved weights"
    watch = commands.add_parser("render", help=summary, description=f"render: {summary}.",
                                usage="python biped.py render [options]")
    watch.set_defaults(run=render)
    watch.add_argument("--weights", type=Path, metavar="FILE",
                       help="file of the weights (default: checkpoints/policy.npz, the ones you trained, "
                            "or else policies/walk.npz, the walk of the lesson)")
    watch.add_argument("--seed", type=seed_number, default=0, metavar="N",
                       help="number of the first episode; each one begins a little differently (default: 0)")

    # The general help also shows the options of both commands: one page for everything.
    parser.epilog = "\n".join([command.format_help(), watch.format_help(), EXAMPLES])
    return parser


def main() -> None:
    parser = command_line()
    args = parser.parse_args()
    if getattr(args, "preset", None) is not None:
        # Read a second time, the preset giving the default values: the options given still win.
        args = command_line(preset_defaults(args.preset)).parse_args()
        args.preset_file = find_preset(args.preset)
        args.preset = args.preset_file.name  # the name of the file only, for policy.json
    if args.command is None:  # nothing was asked: show what can be
        parser.print_help()
    else:
        args.run(args)


if __name__ == "__main__":
    main()
