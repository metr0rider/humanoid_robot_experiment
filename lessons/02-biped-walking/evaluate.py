"""Measure a trained biped: does it really walk?

    python evaluate.py                       your weights, checkpoints/policy.npz
    python evaluate.py --weights other.npz   other weights
    python evaluate.py --native              in native MuJoCo on the CPU, as the window plays them
    python evaluate.py --compare             episodes 0 to 9 in both engines, and their gaps
    python evaluate.py --behaviour stand     judged as a robot that should stand still

The protocol of the lessons (RM-03): 10 episodes, seeds 0 to 9, then 100 others,
seeds 100 to 199, all played together in MuJoCo Warp, the environment of the
training. Episode number n begins as episode n of the window (python biped.py
render --seed n). The policy acts without noise. The reward and the fall are
those of the training, read from the settings file next to the weights. The
results are shown and written next to the weights: policy.evaluation.txt.

Each episode is judged by the definition of a behaviour (BEHAVIOURS below),
the walk by default; the goal is reached with at least 9 successful episodes
out of 10, and 90 out of the 100 others. The walk is the goal of the lesson
(RM-05): no fall in 16 s, a mean speed between 0.5 and 1.0 m/s, upright, the
pelvis high, alternating the feet, without sliding. The four other behaviours
of the gallery (documentation/features/galerie-comportements.md): the robot
falls, stands still, walks with a limp, or runs.

The measures of an episode, from the state of the robot before each action:
- distance and mean speed (m/s);
- mean height of the pelvis, as a fraction of the standing height: a crouched
  walk has a low one;
- mean and largest tilt of the torso (degrees): a walk bent forward has a
  large one;
- steps per second, of both feet and of each foot: the foot behind passes in
  front by at least 0.10 m (as the reward counts them), and it was in the air
  at least 0.1 s: shuffling, stepping in place and bounces are not steps. A
  walk alternates its feet: as many steps of the left foot as of the right one;
- the mean length and duration of the steps of each foot: a robot that limps
  makes steps of one foot longer or slower than those of the other;
- sliding: the mean forward speed of the heel or the toe of a sole while it
  touches the ground (under 5 mm, now and one action before), m/s: a foot
  that rolls on its toe, or swings just above the ground, does not slide;
- share of the time with both feet in the air, bounces shorter than 0.04 s
  aside: running has some, walking none;
- share of the time with the feet side by side (closer than 0.10 m, forward)
  and both on the ground: a walk that stops feet together between its steps
  has some, a walk whose foot passes the other in one move none.

The numbers that decide what a step, a lifted foot, a contact or a bounce is
were set with the first measures of trained robots
(documentation/features/galerie-comportements.md).
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import torch

import biped_env as benv
import ppo
from biped import find_weights, output_file, rules_of

DT = benv.ACTION_SECONDS
# The measure has its own numbers: a change of the reward must not change it (EQ-05).
STEP_GAP = 0.10  # m: a step, the foot passes in front by at least this (the step_gap of the reward, by default)
LIFT_HEIGHT = 0.03  # m: a foot higher than this is in the air
SHORTEST_LIFT = 0.1  # s: a step counts if its foot stayed in the air at least this long
SHORTEST_FLIGHT = 2  # actions: both feet in the air for fewer actions than this is a bounce
CONTACT_HEIGHT = 0.005  # m: a heel or a toe lower than this touches the ground

FIRST_SEEDS, OTHER_SEEDS = range(10), range(100, 200)
NEEDED_FIRST, NEEDED_OTHERS = 9, 90  # successful episodes needed
SLOWEST, FASTEST = 0.5, 1.0  # m/s: the mean speed asked for a walk (D-035)
# The numbers of the behaviours (documentation/features/galerie-comportements.md).
MOST_TILT, LARGEST_TILT = 10.0, 30.0  # degrees: upright, the mean tilt and the largest one at most
LOWEST_HEIGHT = 0.85  # fraction of the standing height: a mean height lower than this is crouched
FEWEST_STEPS = 0.5  # steps per second of each foot, at least, to walk
ALTERNATION = 0.7  # the foot that steps less makes at least this share of the steps of the other
MOST_SLIDING = 0.10  # m/s at most
SHORTEST_STEP, MOST_STEPS = 0.25, 3.0  # a walk: steps of 0.25 m at least for each foot, 3 per second at most
LIKENESS = 0.9  # a walk: the steps of one foot are at least this share of those of the other, in length and duration
MOST_IN_AIR = 0.05  # share of the time with both feet in the air, at most, for a walk
MOST_TOGETHER = 0.10  # share of the time with the feet side by side on the ground, at most, for a walk
STILL_SPEED, STILL_HEIGHT = 0.1, 0.90  # standing still: slower than this both ways, and this high
LIMP = 0.5  # a limp: one foot makes less than this share of the steps of the other...
LIMP_LIKENESS = 0.7  # ...or steps shorter or quicker than this share of those of the other
RUN_SPEED, RUN_HEIGHT, RUN_IN_AIR = 1.3, 0.80, 0.10  # m/s at least, height at least, share in the air at least
DEVICE = "cuda"  # where the policy computes: the GPU, as the robots


def body_measures(positions: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Distance, speed, height and tilt of each episode.

    positions: the 9 positions of each robot before each action, shape
    (actions, episodes, 9). valid: which of them belong to the episode, shape
    (actions, episodes); true from the first action to the last one, false after.
    Every result has one value per episode.
    """
    count = valid.sum(dim=0)  # states of each episode
    last = (count - 1).clamp(min=0)
    episodes = torch.arange(positions.shape[1])
    distance = positions[last, episodes, benv.X] - positions[0, :, benv.X]
    # From the first state to the last one: count - 1 actions.
    seconds = (count - 1).clamp(min=1) * DT
    height = benv.STANDING_HEIGHT + positions[..., benv.Z]
    tilt = positions[..., benv.PITCH].abs().rad2deg()
    # where(valid, ..., 0) leaves out the states after the end, which may hold anything.
    return {
        "distance": distance,
        "speed": distance / seconds,
        "height": torch.where(valid, height, 0).sum(dim=0) / count / benv.STANDING_HEIGHT,
        "tilt": torch.where(valid, tilt, 0).sum(dim=0) / count,
        "largest_tilt": torch.where(valid, tilt, 0).amax(dim=0),
    }


def gait_measures(forward: torch.Tensor, height: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Steps and both feet in the air, for each episode.

    forward, height: the forward position and the height of each foot (see
    biped_env.feet_of), left then right, shape (actions, episodes, 2).

    The robots are followed together, action after action. A step begins when
    another foot comes in front by STEP_GAP; it is judged when the next one
    begins, or at the end of the episode: it counts if its foot was in the air
    at least SHORTEST_LIFT during one lift, between the previous step and the
    next one: the lift that carried it in front, even if it landed just before
    passing the other foot by STEP_GAP, or a lift after. Its length is the widest gap between
    the feet during it, its duration the time until the next step; the first
    step of an episode, begun from the feet together, has neither.
    """
    actions, episodes = valid.shape
    zeros = torch.zeros(episodes)
    ahead = zeros.clone()  # +1 left foot in front, -1 right foot, 0 not yet
    since, widest = zeros.clone(), zeros.clone()  # actions and widest gap since the last step
    air = torch.zeros(episodes, 2)  # actions in the air of each foot, in a row until now
    recent = torch.zeros(episodes, 2)  # longest lift of each foot since the last step, in actions
    foot = torch.full((episodes,), -1)  # the foot of the step being made: 0 left, 1 right, -1 none
    lift = zeros.clone()  # its longest lift, in actions
    known = torch.zeros(episodes, dtype=torch.bool)  # its length and duration are known
    steps = torch.zeros(episodes, 2)  # counted steps, of the left and of the right foot
    totals, numbers = torch.zeros(2, episodes, 2), torch.zeros(episodes, 2)  # length and duration, per foot
    flight, flying = zeros.clone(), zeros.clone()  # both feet in the air: counted, and in a row until now
    rows = torch.arange(episodes)

    def judge(ending: torch.Tensor, length: torch.Tensor | None = None, duration: torch.Tensor | None = None) -> None:
        """Count the steps being made by the robots where `ending` is true.

        With no length nor duration, at the end of the episodes, the step is
        counted but not complete.
        """
        # Counted in actions: 5 x 0.02 in float32 numbers gives 0.0999999, just under 0.1.
        made = ending & (foot >= 0) & (lift >= SHORTEST_LIFT / DT - 1e-6)
        side = foot.clamp(min=0)
        # index_put_ with accumulate adds at (row, side), here only where made is true.
        steps.index_put_((rows, side), made.float(), accumulate=True)
        if length is None:
            return
        complete = made & known
        totals[0].index_put_((rows, side), torch.where(complete, length, 0), accumulate=True)
        totals[1].index_put_((rows, side), torch.where(complete, duration, 0), accumulate=True)
        numbers.index_put_((rows, side), complete.float(), accumulate=True)

    for t in range(actions):
        now_valid = valid[t]
        up = height[t] > LIFT_HEIGHT
        air = torch.where(now_valid[:, None], torch.where(up, air + 1, 0), air)
        recent = torch.maximum(recent, air)
        carried = air[rows, foot.clamp(min=0)]
        lift = torch.where(now_valid & (foot >= 0), torch.maximum(lift, carried), lift)

        gap = forward[t, :, 0] - forward[t, :, 1]
        now = torch.where(gap.abs() >= STEP_GAP, gap.sign(), 0)
        stepped = now_valid & (now != 0) & (now != ahead)
        judge(stepped, widest, (since + 1) * DT)
        new_foot = torch.where(now > 0, 0, 1)
        foot = torch.where(stepped, new_foot, foot)
        lift = torch.where(stepped, recent[rows, new_foot], lift)
        recent = torch.where(stepped[:, None], air, recent)  # from this step on; a lift going on still counts
        known = torch.where(stepped, ahead != 0, known)
        ahead = torch.where(stepped, now, ahead)
        widest = torch.where(stepped, gap.abs(), torch.where(now_valid, torch.maximum(widest, gap.abs()), widest))
        since = torch.where(stepped, 0, torch.where(now_valid, since + 1, since))

        both = now_valid & up.all(dim=1)
        landed = now_valid & ~both
        flight += torch.where(landed & (flying >= SHORTEST_FLIGHT), flying, 0)
        flying = torch.where(both, flying + 1, torch.where(now_valid, 0, flying))

    judge(foot >= 0)  # the last step of each episode, never complete
    flight += torch.where(flying >= SHORTEST_FLIGHT, flying, 0)
    count = valid.sum(dim=0)
    seconds = (count - 1).clamp(min=1) * DT
    # A foot with no complete step has no mean: nan, "not a number".
    means = totals / numbers.where(numbers > 0, torch.nan)
    return {
        "steps_per_second": steps.sum(dim=1) / seconds,
        "left_steps_per_second": steps[:, 0] / seconds, "right_steps_per_second": steps[:, 1] / seconds,
        "left_length": means[0, :, 0], "right_length": means[0, :, 1],
        "left_duration": means[1, :, 0], "right_duration": means[1, :, 1],
        "both_feet_up": flight / count.clamp(min=1),
    }


def sliding_of(forward: torch.Tensor, height: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """The sliding of each episode: the mean speed of a corner of a sole touching the ground (m/s).

    forward, height: the heel and the toe of each sole (see
    biped_env.sole_corners), shape (actions, episodes, 4). A corner counts
    when it touches the ground now and one action before; 0 if none ever does.
    """
    touching = (height < CONTACT_HEIGHT) & valid[..., None]
    both = touching[1:] & touching[:-1]  # now and one action before
    moved = (forward[1:] - forward[:-1]).abs() / DT
    return torch.where(both, moved, 0).sum(dim=(0, 2)) / both.sum(dim=(0, 2)).clamp(min=1)


def together_of(forward: torch.Tensor, height: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """The share of the actions of each episode with the feet side by side and both on the ground.

    forward, height: the feet (see biped_env.feet_of), shape (actions, episodes, 2).
    Side by side: closer than STEP_GAP forward, the gap under which no step counts.
    """
    side_by_side = (forward[..., 0] - forward[..., 1]).abs() < STEP_GAP
    down = (height <= LIFT_HEIGHT).all(dim=-1)
    together = side_by_side & down & valid
    return together.sum(dim=0) / valid.sum(dim=0).clamp(min=1)


def measure(positions: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every measure of each episode (see the top of this file), on the CPU.

    positions: shape (actions, episodes, 9), the state before each action;
    valid: shape (actions, episodes), see body_measures.
    """
    positions, valid = positions.cpu().float(), valid.cpu()
    actions, episodes, _ = positions.shape
    forward, height = benv.feet_of(positions.reshape(-1, 9))
    forward, height = forward.reshape(actions, episodes, 2), height.reshape(actions, episodes, 2)
    corner_x, corner_z = (value.reshape(actions, episodes, 4) for value in benv.sole_corners(positions.reshape(-1, 9)))
    return (body_measures(positions, valid) | gait_measures(forward, height, valid)
            | {"sliding": sliding_of(corner_x, corner_z, valid), "feet_together": together_of(forward, height, valid)})


def mean_of(values: torch.Tensor) -> float:
    """The mean of the values that are numbers (nan left out), or nan if there is none."""
    kept = values[~values.isnan()]
    return kept.mean().item() if len(kept) else math.nan



# --- The protocol ------------------------------------------------------------


@dataclass
class Episodes:
    """What was seen of a batch of episodes, one per seed, on the CPU.

    positions: the state before each action, shape (actions, episodes, 9);
    valid: which states belong to the episode, shape (actions, episodes);
    returns: the sum of the rewards of each episode; fell: the episodes ended by a fall.
    """

    positions: torch.Tensor
    valid: torch.Tensor
    returns: torch.Tensor
    fell: torch.Tensor


@torch.no_grad()  # nothing is learned here
def play(act: Callable, seeds: range, reward: benv.RewardSettings, fall: benv.FallSettings) -> Episodes:
    """One episode per seed, all together in MuJoCo Warp; `act` gives the actions from the observations.

    BipedEnv starts a new episode as soon as one ends: only the first one of
    each robot is kept, and the play stops when they have all ended.
    """
    env = benv.BipedEnv(len(seeds), reward=reward, fall=fall)
    obs = env.reset_to(torch.stack([benv.episode_start(seed) for seed in seeds]))
    device = env.positions.device
    running = torch.ones(len(seeds), dtype=torch.bool, device=device)
    returns = torch.zeros(len(seeds), device=device)
    fell = torch.zeros(len(seeds), dtype=torch.bool, device=device)
    states, valid = [], []
    for _ in range(benv.EPISODE_STEPS):
        states.append(env.positions.clone())  # clone: env.positions changes at each step
        valid.append(running.clone())
        obs, score, failed, timed_out, final_obs = env.step(act(obs))
        # BipedEnv gives a final observation of zeros for a diverged simulation:
        # a real one never is (its first number is the height of the pelvis).
        diverged = running & failed & (final_obs == 0).all(dim=1)
        if diverged.any():
            seed = seeds[int(diverged.nonzero()[0])]
            sys.exit(f"The simulation of episode {seed} diverged (impossible numbers): "
                     "the evaluation is worth nothing.")
        returns += torch.where(running, score, 0)
        fell |= running & failed
        running &= ~(failed | timed_out)
        if not running.any():
            break
    return Episodes(torch.stack(states).cpu(), torch.stack(valid).cpu(), returns.cpu(), fell.cpu())


@torch.no_grad()
def play_native(act: Callable, seeds: range, reward: benv.RewardSettings, fall: benv.FallSettings) -> Episodes:
    """The same episodes as play, one after the other in native MuJoCo on the CPU, as the window plays them.

    The rules are those of BipedEnv.step, for one robot: the same fall, the
    same reward, the same end. Slower than play (about two minutes for 110
    episodes), but it needs no GPU, and it shows the gap between the engines.
    """
    model = benv.load_model()
    data = mujoco.MjData(model)
    positions = torch.full((benv.EPISODE_STEPS, len(seeds), 9), torch.nan)
    valid = torch.zeros(benv.EPISODE_STEPS, len(seeds), dtype=torch.bool)
    returns, fell = torch.zeros(len(seeds)), torch.zeros(len(seeds), dtype=torch.bool)
    chosen = []  # the last action, kept for the reward, which looks at the orders to the motors

    def acting(obs: torch.Tensor) -> torch.Tensor:
        chosen[:] = [act(obs)]
        return chosen[0]

    for i, seed in enumerate(seeds):
        benv.put_at(model, data, benv.episode_start(seed))
        gait = benv.Gait.start(1)
        falling_steps, steps = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
        for t in range(benv.EPISODE_STEPS):
            positions[t, i], valid[t, i] = benv.state_of(data)[0][0], True
            now, speeds = benv.act_once(model, data, acting)
            steps += 1
            if benv.has_diverged(now, speeds).any():
                sys.exit(f"The simulation of episode {seed} diverged (impossible numbers): "
                         "the evaluation is worth nothing.")
            falling_steps = benv.count_falling_steps(falling_steps, now, fall)
            fallen, time_over = benv.how_episodes_end(falling_steps, steps, torch.zeros(1, dtype=torch.bool), fall)
            score = benv.reward(now, speeds, benv.orders_of(chosen[0]), reward)
            walk, gait = benv.gait_reward(gait, *benv.feet_of(now), reward)
            returns[i] += (score + walk - fall.fall_penalty * fallen).item()
            if fallen.any() or time_over.any():
                fell[i] = bool(fallen)
                break
    return Episodes(positions, valid, returns, fell)


def compare(act_warp: Callable, act_native: Callable, reward: benv.RewardSettings,
            fall: benv.FallSettings) -> list[str]:
    """Episodes 0 to 9 in MuJoCo Warp and in native MuJoCo: the mean of each measure, and the gap.

    The two engines compute the same physics with different numbers (float32
    on the GPU, float64 on the CPU) and a different order of the sums: a
    walk drifts a little from one to the other, more as time goes on (D-023).
    """
    results = []
    for player, act in (play, act_warp), (play_native, act_native):
        episodes = player(act, FIRST_SEEDS, reward, fall)
        values = measure(episodes.positions, episodes.valid)
        values["return"], values["falls"] = episodes.returns, episodes.fell.float()
        values["seconds"] = episodes.valid.sum(dim=0) * DT
        results.append(values)
    warp, native = results
    lines = [f"Comparison of the engines, seeds {FIRST_SEEDS[0]} to {FIRST_SEEDS[-1]}:",
             f"  {'measure':22} {'MuJoCo Warp':>12} {'native':>12} {'gap':>9} {'largest gap':>12}"]
    for name in warp:
        gaps = (warp[name] - native[name]).abs()
        gaps = gaps[~gaps.isnan()]
        largest = gaps.max().item() if len(gaps) else math.nan
        mean_warp, mean_native = mean_of(warp[name]), mean_of(native[name])
        lines.append(f"  {name:22} {mean_warp:12.3f} {mean_native:12.3f} {mean_warp - mean_native:9.3f} "
                     f"{largest:12.3f}")
    lines.append("  (largest gap: the largest difference of one episode between the engines; "
                 "nan: a measure that has no value in one of them, a foot with no complete step)")
    return lines


def upright(values: dict[str, float], lowest: float = LOWEST_HEIGHT) -> str | None:
    """None if the robot stays upright and high, or else why not."""
    if values["tilt"] > MOST_TILT:
        return f"leans {values['tilt']:.1f} deg on average, more than {MOST_TILT:g}"
    if values["largest_tilt"] > LARGEST_TILT:
        return f"leans up to {values['largest_tilt']:.1f} deg, more than {LARGEST_TILT:g}"
    if values["height"] < lowest:
        return f"crouched: height {values['height']:.2f}, lower than {lowest:g}"
    return None


def steps_of(values: dict[str, float]) -> tuple[float, float]:
    """The steps per second of the foot that steps less, and of the one that steps more."""
    left, right = values["left_steps_per_second"], values["right_steps_per_second"]
    return min(left, right), max(left, right)


def alternating(values: dict[str, float]) -> str | None:
    """None if both feet step, about as often each, or else why not."""
    fewer, more = steps_of(values)
    if fewer < FEWEST_STEPS:
        return f"a foot makes {fewer:.2f} steps/s, fewer than {FEWEST_STEPS:g}"
    if fewer < ALTERNATION * more:
        return f"the feet do not alternate: {fewer:.2f} and {more:.2f} steps/s"
    return None


def walking_speed(values: dict[str, float]) -> str | None:
    """None if the mean speed is the one of a walk, or else why not."""
    if values["speed"] < SLOWEST:
        return f"slower than {SLOWEST} m/s"
    if values["speed"] > FASTEST:
        return f"faster than {FASTEST} m/s"
    return None


def first_of(*reasons: str | None) -> str | None:
    """The first reason of a failure, or None if there is none."""
    return next((reason for reason in reasons if reason is not None), None)


def real_steps(values: dict[str, float]) -> str | None:
    """None if the steps are long enough and not too many, or else why not: a robot can trot on the spot."""
    for side in "left", "right":
        length = values[f"{side}_length"]
        if not length >= SHORTEST_STEP:  # nan (no complete step) is not either
            return f"the steps of the {side} foot are {length:.2f} m, shorter than {SHORTEST_STEP:g}"
    if values["steps_per_second"] > MOST_STEPS:
        return f"{values['steps_per_second']:.1f} steps/s, more than {MOST_STEPS:g}"
    return None


def alike_steps(values: dict[str, float]) -> str | None:
    """None if both feet make steps of about the same length and duration, or else why not: a limp."""
    for measure, unit in ("length", "m"), ("duration", "s"):
        left, right = values[f"left_{measure}"], values[f"right_{measure}"]
        if not min(left, right) >= LIKENESS * max(left, right):  # nan: not either
            return (f"the steps of the two feet differ in {measure}: {left:.2f} and {right:.2f} {unit}, "
                    f"less than {100 * LIKENESS:.0f} %")
    return None


def judge_walk(values: dict[str, float]) -> str | None:
    return first_of(walking_speed(values), upright(values), alternating(values), real_steps(values),
                    alike_steps(values),
                    f"stops with the feet together {100 * values['feet_together']:.0f} % of the time, more than "
                    f"{100 * MOST_TOGETHER:.0f} %" if values["feet_together"] > MOST_TOGETHER else None,
                    f"slides {values['sliding']:.2f} m/s, more than {MOST_SLIDING:g}"
                    if values["sliding"] > MOST_SLIDING else None,
                    f"both feet in the air {100 * values['both_feet_up']:.0f} % of the time, more than "
                    f"{100 * MOST_IN_AIR:.0f} %" if values["both_feet_up"] > MOST_IN_AIR else None)


def judge_stand(values: dict[str, float]) -> str | None:
    if abs(values["speed"]) >= STILL_SPEED:
        return f"moves at {values['speed']:.2f} m/s, not slower than {STILL_SPEED:g} both ways"
    return upright(values, STILL_HEIGHT)


def judge_limp(values: dict[str, float]) -> str | None:
    fewer, more = steps_of(values)
    return first_of(walking_speed(values), upright(values),
                    f"a foot makes {more:.2f} steps/s, fewer than {FEWEST_STEPS:g}" if more < FEWEST_STEPS else None,
                    None if fewer < LIMP * more or unlike_steps(values) else
                    f"no limp: {fewer:.2f} and {more:.2f} steps/s, steps alike at {100 * LIMP_LIKENESS:.0f} % at least")


def unlike_steps(values: dict[str, float]) -> bool:
    """True if the steps of one foot are clearly shorter or quicker than those of the other: a limp."""
    for measure in "length", "duration":
        left, right = values[f"left_{measure}"], values[f"right_{measure}"]
        if min(left, right) < LIMP_LIKENESS * max(left, right):  # nan (no complete step): False
            return True
    return False


def judge_run(values: dict[str, float]) -> str | None:
    return first_of(f"slower than {RUN_SPEED:g} m/s" if values["speed"] < RUN_SPEED else None,
                    upright(values, RUN_HEIGHT), alternating(values),
                    f"both feet in the air {100 * values['both_feet_up']:.0f} % of the time, less than "
                    f"{100 * RUN_IN_AIR:.0f} %" if values["both_feet_up"] < RUN_IN_AIR else None)


@dataclass(frozen=True)
class Behaviour:
    """A behaviour of the gallery: what it asks, and the judge of an episode that did not fall.

    judge gives None for a success, or the reason of the failure.
    """

    summary: str
    judge: Callable[[dict[str, float]], str | None]
    falls: bool = False  # True: the episode must end by a fall


BEHAVIOURS = {
    "walk": Behaviour("no fall, 0.5 to 1.0 m/s, upright, alternating feet of 0.25 m at least, 3 steps/s at most, "
                      "alike steps of both feet, no stop feet together, no sliding", judge_walk),
    "fall": Behaviour("falls before the end of the 16 s", lambda values: None, falls=True),
    "stand": Behaviour("no fall, slower than 0.1 m/s both ways, upright and high", judge_stand),
    "limp": Behaviour("no fall, 0.5 to 1.0 m/s, upright, one foot makes less than half of the steps of the other "
                      "or steps shorter or quicker than 70 % of those of the other",
                      judge_limp),
    "run": Behaviour("no fall, 1.3 m/s or more, upright, alternating feet, both feet in the air 10 % of the time",
                     judge_run),
}


def verdict(behaviour: str, fell: bool, values: dict[str, float]) -> str:
    """Success, or the reason of the failure, of one episode judged as the behaviour."""
    asked = BEHAVIOURS[behaviour]
    if asked.falls:
        return "success" if fell else "failure (did not fall)"
    if fell:
        return "failure (fell)"
    reason = asked.judge(values)
    return "success" if reason is None else f"failure ({reason})"


def describe(values: dict[str, float]) -> str:
    """The measures of an episode, or their means, in one line."""
    def step(side: str) -> str:
        length, duration = values[f"{side}_length"], values[f"{side}_duration"]
        size = "" if math.isnan(length) else f" of {length:.2f} m {duration:.2f} s"
        return f"{side} {values[f'{side}_steps_per_second']:.2f}{size}"

    return (f"{values['speed']:.2f} m/s | height {values['height']:.2f} | "
            f"tilt {values['tilt']:.1f} deg ({values['largest_tilt']:.1f} at most) | "
            f"{values['steps_per_second']:.2f} steps/s ({step('left')}, {step('right')}) | "
            f"sliding {values['sliding']:.2f} m/s | both feet up {100 * values['both_feet_up']:.0f} % | "
            f"feet together {100 * values['feet_together']:.0f} % | "
            f"return {values['return']:.0f}")


def report(seeds: range, episodes: Episodes, details: bool, behaviour: str = "walk") -> tuple[list[str], int]:
    """The lines that describe the episodes, and the number of successes."""
    results = measure(episodes.positions, episodes.valid)
    results["return"] = episodes.returns
    seconds = episodes.valid.sum(dim=0) * DT
    lines, successes = [], 0
    for i, seed in enumerate(seeds):
        values = {name: value[i].item() for name, value in results.items()}
        fell = bool(episodes.fell[i])
        judged = verdict(behaviour, fell, values)
        successes += judged == "success"
        if details:
            end = f"fell after {seconds[i]:.1f} s" if fell else f"{seconds[i]:.0f} s"
            lines.append(f"  seed {seed}: {end} | {describe(values)} -> {judged}")
    means = {name: mean_of(value) for name, value in results.items()}
    lines.append(f"Seeds {seeds[0]} to {seeds[-1]}: {successes}/{len(seeds)} successes, "
                 f"{int(episodes.fell.sum())} falls; mean: {describe(means)}")
    return lines, successes


def evaluate(act: Callable, reward: benv.RewardSettings, fall: benv.FallSettings,
             player: Callable = play, behaviour: str = "walk") -> list[str]:
    """The whole protocol; returns the lines of the result. player: play, or play_native."""
    first, first_count = report(FIRST_SEEDS, player(act, FIRST_SEEDS, reward, fall), True, behaviour)
    others, other_count = report(OTHER_SEEDS, player(act, OTHER_SEEDS, reward, fall), False, behaviour)
    lines = first + others
    reached = first_count >= NEEDED_FIRST and other_count >= NEEDED_OTHERS
    lines.append(f"Goal of the behaviour {behaviour} ({BEHAVIOURS[behaviour].summary}; {NEEDED_FIRST}/10 "
                 f"and at least {NEEDED_OTHERS}/100): {'reached' if reached else 'not reached'}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a trained biped with the protocol of the lessons.")
    parser.add_argument("--weights", type=Path, help="weights file; by default yours, checkpoints/policy.npz, "
                        "or else the walk of the lesson, policies/walk.npz")
    parser.add_argument("--out", type=Path, help="file of the results, .txt; by default next to the weights: "
                        "policy.evaluation.txt for policy.npz, policy.native-evaluation.txt with --native, "
                        "policy.comparison.txt with --compare; in checkpoints/ for the weights of the lesson")
    engine = parser.add_mutually_exclusive_group()  # one or the other, not both
    engine.add_argument("--native", action="store_true",
                        help="simulate with native MuJoCo on the CPU, as the window: no GPU needed, slower")
    engine.add_argument("--compare", action="store_true",
                        help="play episodes 0 to 9 in both engines, and show the gap of each measure")
    parser.add_argument("--behaviour", default="walk", metavar="NAME",
                        help=f"judge as this behaviour: {', '.join(BEHAVIOURS)} (default: walk)")
    args = parser.parse_args()
    if args.behaviour not in BEHAVIOURS:
        sys.exit(f"Unknown behaviour {args.behaviour!r}: choose among {', '.join(BEHAVIOURS)}")
    if args.out is not None and args.out.suffix != ".txt":
        sys.exit(f"The file of the results must end with .txt: {args.out}")

    path = find_weights(args.weights)
    policy = ppo.load_policy(path, benv.OBS_DIM, benv.ACTION_DIM)
    reward, fall = rules_of(path)
    suffix = ".comparison.txt" if args.compare else ".native-evaluation.txt" if args.native else ".evaluation.txt"
    out = args.out or output_file(path, suffix)
    on_cpu = policy.best_action  # load_policy gives the policy on the CPU
    if not args.native:
        benv.start_gpu()
        on_gpu = copy.deepcopy(policy).to(DEVICE).best_action  # a copy: to() moves the networks themselves
    engine = "both engines" if args.compare else "native MuJoCo (CPU)" if args.native else "MuJoCo Warp (GPU)"
    lines = [f"Weights: {path}", f"Simulated with {engine}, policy without noise"]
    print("\n".join(lines), flush=True)
    if args.compare:
        results = compare(on_gpu, on_cpu, reward, fall)
    elif args.native:
        results = evaluate(on_cpu, reward, fall, play_native, args.behaviour)
    else:
        results = evaluate(on_gpu, reward, fall, behaviour=args.behaviour)
    print("\n".join(results))
    try:
        if args.out is None:
            out.parent.mkdir(parents=True, exist_ok=True)  # checkpoints/, before any training
        out.write_text("\n".join(lines + results) + "\n")
    except OSError as error:
        sys.exit(f"Could not write the results in {out}: {error}")
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
