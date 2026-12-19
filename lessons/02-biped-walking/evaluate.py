"""Measure a trained biped: does it really walk?

    python evaluate.py                       your weights, checkpoints/policy.npz
    python evaluate.py --weights other.npz   other weights
    python evaluate.py --native              in native MuJoCo on the CPU, as the window plays them
    python evaluate.py --compare             episodes 0 to 9 in both engines, and their gaps

The protocol of the lessons (RM-03): 10 episodes, seeds 0 to 9, then 100 others,
seeds 100 to 199, all played together in MuJoCo Warp, the environment of the
training. Episode number n begins as episode n of the window (python biped.py
render --seed n). The policy acts without noise. The reward and the fall are
those of the training, read from the settings file next to the weights. The
results are shown and written next to the weights: policy.evaluation.txt.

The goal of the lesson, set before the training (RM-05): no fall in 16 s, at
a mean speed between 0.5 and 1.0 m/s, upright, alternating the feet, in at
least 9 episodes out of 10 (and 90 out of the 100 others). For now only the
fall and the speed are judged: the thresholds of the other measures are set
at task 4 (documentation/features/evaluation-bipede.md), they are only shown.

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
- sliding: the mean forward speed of a foot standing on the ground (m/s);
- share of the time with both feet in the air, bounces shorter than 0.04 s
  aside: running has some, walking none.

The numbers that decide what a step, a lifted foot or a bounce is are
provisional: they are set with the first measure of the trained robot
(documentation/features/evaluation-bipede.md, task 4).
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
from biped import find_weights, rules_of

DT = benv.ACTION_SECONDS
# The measure has its own numbers: a change of the reward must not change it (EQ-05).
STEP_GAP = 0.10  # m: a step, the foot passes in front by at least this (the step_gap of the reward, by default)
LIFT_HEIGHT = 0.03  # m: a foot higher than this is in the air
SHORTEST_LIFT = 0.1  # s: a step counts if its foot stayed in the air at least this long
SHORTEST_FLIGHT = 2  # actions: both feet in the air for fewer actions than this is a bounce

FIRST_SEEDS, OTHER_SEEDS = range(10), range(100, 200)
NEEDED_FIRST, NEEDED_OTHERS = 9, 90  # successful episodes needed
SLOWEST, FASTEST = 0.5, 1.0  # m/s: the mean speed asked for a walk (D-035)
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
    """Steps, sliding and both feet in the air, for each episode.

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
    slide, on_ground = zeros.clone(), zeros.clone()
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

        # Sliding: a foot on the ground now and before, how fast it moved forward.
        if t > 0:
            standing = now_valid[:, None] & ~up & (height[t - 1] <= LIFT_HEIGHT)
            moved = (forward[t] - forward[t - 1]).abs() / DT
            slide += torch.where(standing, moved, 0).sum(dim=1)
            on_ground += standing.sum(dim=1)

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
        "sliding": slide / on_ground.clamp(min=1),
        "both_feet_up": flight / count.clamp(min=1),
    }


def measure(positions: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every measure of each episode (see the top of this file), on the CPU.

    positions: shape (actions, episodes, 9), the state before each action;
    valid: shape (actions, episodes), see body_measures.
    """
    positions, valid = positions.cpu().float(), valid.cpu()
    actions, episodes, _ = positions.shape
    forward, height = benv.feet_of(positions.reshape(-1, 9))
    forward, height = forward.reshape(actions, episodes, 2), height.reshape(actions, episodes, 2)
    return body_measures(positions, valid) | gait_measures(forward, height, valid)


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


def verdict(fell: bool, speed: float) -> str:
    """Success, or the reason of the failure, judged on what has a threshold now: the fall and the speed."""
    if fell:
        return "failure (fell)"
    if speed < SLOWEST:
        return f"failure (slower than {SLOWEST} m/s)"
    if speed > FASTEST:
        return f"failure (faster than {FASTEST} m/s)"
    return "success"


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
            f"return {values['return']:.0f}")


def report(seeds: range, episodes: Episodes, details: bool) -> tuple[list[str], int]:
    """The lines that describe the episodes, and the number of successes."""
    results = measure(episodes.positions, episodes.valid)
    results["return"] = episodes.returns
    seconds = episodes.valid.sum(dim=0) * DT
    lines, successes = [], 0
    for i, seed in enumerate(seeds):
        values = {name: value[i].item() for name, value in results.items()}
        fell = bool(episodes.fell[i])
        judged = verdict(fell, values["speed"])
        successes += judged == "success"
        if details:
            end = f"fell after {seconds[i]:.1f} s" if fell else f"{seconds[i]:.0f} s"
            lines.append(f"  seed {seed}: {end} | {describe(values)} -> {judged}")
    means = {name: mean_of(value) for name, value in results.items()}
    lines.append(f"Seeds {seeds[0]} to {seeds[-1]}: {successes}/{len(seeds)} successes, "
                 f"{int(episodes.fell.sum())} falls; mean: {describe(means)}")
    return lines, successes


def evaluate(act: Callable, reward: benv.RewardSettings, fall: benv.FallSettings,
             player: Callable = play) -> list[str]:
    """The whole protocol; returns the lines of the result. player: play, or play_native."""
    first, first_count = report(FIRST_SEEDS, player(act, FIRST_SEEDS, reward, fall), details=True)
    others, other_count = report(OTHER_SEEDS, player(act, OTHER_SEEDS, reward, fall), details=False)
    lines = first + others
    reached = first_count >= NEEDED_FIRST and other_count >= NEEDED_OTHERS
    lines.append(f"Goal for now ({NEEDED_FIRST}/10 and at least {NEEDED_OTHERS}/100 without a fall, "
                 f"{SLOWEST} to {FASTEST} m/s; the other measures are judged from task 4): "
                 f"{'reached' if reached else 'not reached'}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a trained biped with the protocol of the lessons.")
    parser.add_argument("--weights", type=Path, help="weights file; by default yours, checkpoints/policy.npz")
    parser.add_argument("--out", type=Path, help="file of the results, .txt; by default next to the weights: "
                        "policy.evaluation.txt for policy.npz, policy.native-evaluation.txt with --native, "
                        "policy.comparison.txt with --compare")
    engine = parser.add_mutually_exclusive_group()  # one or the other, not both
    engine.add_argument("--native", action="store_true",
                        help="simulate with native MuJoCo on the CPU, as the window: no GPU needed, slower")
    engine.add_argument("--compare", action="store_true",
                        help="play episodes 0 to 9 in both engines, and show the gap of each measure")
    args = parser.parse_args()
    if args.out is not None and args.out.suffix != ".txt":
        sys.exit(f"The file of the results must end with .txt: {args.out}")

    path = find_weights(args.weights)
    policy = ppo.load_policy(path, benv.OBS_DIM, benv.ACTION_DIM)
    reward, fall = rules_of(path)
    suffix = ".comparison.txt" if args.compare else ".native-evaluation.txt" if args.native else ".evaluation.txt"
    out = args.out or path.with_suffix(suffix)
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
        results = evaluate(on_cpu, reward, fall, play_native)
    else:
        results = evaluate(on_gpu, reward, fall)
    print("\n".join(results))
    try:
        out.write_text("\n".join(lines + results) + "\n")
    except OSError as error:
        sys.exit(f"Could not write the results in {out}: {error}")
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
