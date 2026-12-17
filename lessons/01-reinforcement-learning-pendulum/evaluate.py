"""Measure a trained pendulum: does it really swing up and stay up?

    python evaluate.py                    the swing-up, from hanging
    python evaluate.py --start upright    the easy case: only stay up
    python evaluate.py --baseline rest    for comparison: a motor that does nothing
    python evaluate.py --native           without MuJoCo Warp nor GPU, as the window shows it

An episode succeeds if the pendulum is upright (less than 0.2 rad, 11 degrees,
from the vertical) 6 seconds after the start at the latest, and stays upright
until the end, at 10 seconds. In the easy case, it must be upright all along.

The protocol: 10 episodes, seeds 0 to 9, then 100 others, seeds 100 to 199. The
policy acts without noise. The goal is reached with 10 out of 10, and at least
95 out of 100. It was set before the first training.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import mujoco
import torch

import pendulum_env as penv
import ppo
from pendulum import find_weights

UPRIGHT = 0.2  # rad from the vertical
TIME_TO_GET_UP = {"hanging": 6.0, "upright": 0.0}  # seconds, for each start
ACTION_SECONDS = 10 / penv.EPISODE_STEPS
FIRST_SEEDS, OTHER_SEEDS = range(10), range(100, 200)
NEEDED_FIRST, NEEDED_OTHERS = 10, 95


def upright_since(distances: torch.Tensor) -> torch.Tensor:
    """From what time each pendulum stays upright until the end, in seconds.

    `distances` holds the angle from the vertical after each action: shape
    (actions, episodes). The result is infinite if it is not upright at the end.
    """
    # "not below" rather than "above": an impossible number (nan) is neither, and
    # must count as a failure.
    late = ~(distances.abs() < UPRIGHT)
    # The number of the last action after which it is not upright (0 if there is
    # none): numbers from 1 to 500, kept where `late` is true.
    numbers = torch.arange(1, len(distances) + 1, device=distances.device)[:, None]
    last_late = (numbers * late).amax(0)
    # It is upright again after the next action: hence + 1.
    since = torch.where(last_late == 0, 0.0, (last_late + 1) * ACTION_SECONDS)
    return torch.where(last_late == len(distances), torch.inf, since)


@torch.no_grad()
def play(act: Callable, start: str, seeds: range) -> tuple[torch.Tensor, torch.Tensor]:
    """One full episode per seed, all together on the GPU.

    `act` gives the actions from the observations. Returns the angle from the
    vertical after each action, and the rewards: shape (actions, episodes).
    """
    env = penv.PendulumEnv(len(seeds))
    # zip(*...) turns the list of (angle, speed) into a list of angles and a list of speeds.
    angles, speeds = zip(*(penv.episode_start(start, seed) for seed in seeds))
    obs = env.reset_to(angles, speeds)
    distances, rewards = [], []
    for _ in range(penv.EPISODE_STEPS):
        obs, reward, failed, _, final_obs = env.step(act(obs))
        if failed.any():
            raise SystemExit("A simulation gave impossible numbers: the evaluation is worth nothing.")
        # final_obs, and not obs: after the last action, obs is already the
        # start of another episode. atan2 finds the angle from its sine and cosine.
        distances.append(penv.distance_from_top(torch.atan2(final_obs[:, 0], final_obs[:, 1])))
        rewards.append(reward)
    return torch.stack(distances), torch.stack(rewards)


def play_native(act: Callable, start: str, seeds: range) -> tuple[torch.Tensor, torch.Tensor]:
    """The same episodes one by one in native MuJoCo, on the CPU; same results as play."""
    model = penv.load_model()
    data = mujoco.MjData(model)
    distances, rewards = torch.empty(2, penv.EPISODE_STEPS, len(seeds))
    for i, seed in enumerate(seeds):
        penv.put_at(model, data, *penv.episode_start(start, seed))
        for step in range(penv.EPISODE_STEPS):
            penv.act_once(model, data, act)
            angle, speed, torque = torch.tensor([data.qpos[0], data.qvel[0], data.ctrl[0]])
            distances[step, i] = penv.distance_from_top(angle)
            rewards[step, i] = penv.reward(angle, speed, torque)
    return distances, rewards


def measure(act: Callable, start: str, seeds: range, details: bool, native: bool = False) -> int:
    """Play the episodes and show the result; return the number of successes."""
    distances, rewards = (play_native if native else play)(act, start, seeds)
    since = upright_since(distances)
    success = since <= TIME_TO_GET_UP[start]
    if details:
        for seed, time, ok in zip(seeds, since.tolist(), success.tolist()):
            text = "not upright at the end" if time == torch.inf else f"upright for good after {time:.2f} s"
            print(f"  seed {seed}: {text} -> {'success' if ok else 'failure'}")
    count = int(success.sum())
    print(f"Seeds {seeds[0]} to {seeds[-1]}: {count}/{len(seeds)} successes, "
          f"mean reward per action {rewards.mean():.3f}", end="")
    if count:
        print(f", upright after {since[success].mean():.2f} s on average, {since[success].max():.2f} s at most")
    else:
        print()
    return count


def choose_policy(args: argparse.Namespace, device: str) -> Callable:
    """The way to act that was asked for: trained weights, or a comparison."""
    if args.baseline == "rest":
        print("Policy: none, the motor does nothing")
        return lambda obs: torch.zeros(len(obs), penv.ACTION_DIM, device=obs.device)
    if args.baseline == "untrained":
        print("Policy: networks that have learned nothing (seed 0)")
        torch.manual_seed(0)
        return ppo.Policy(penv.OBS_DIM, penv.ACTION_DIM).to(device).best_action
    path = find_weights(args.weights)
    policy = ppo.load_policy(path, penv.OBS_DIM, penv.ACTION_DIM).to(device)
    print(f"Policy: {path}")
    return policy.best_action


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a trained pendulum.")
    parser.add_argument("--weights", type=Path, help="weights file; by default yours, or else those of the lesson")
    parser.add_argument("--start", choices=TIME_TO_GET_UP, default="hanging", help="where the episodes begin")
    parser.add_argument("--baseline", choices=("rest", "untrained"), help="measure this instead of trained weights")
    parser.add_argument("--native", action="store_true", help="simulate with native MuJoCo on the CPU, without GPU")
    args = parser.parse_args()

    if not args.native:
        penv.start_gpu()
    act = choose_policy(args, device="cpu" if args.native else "cuda")
    print(f"Start: {args.start} | simulated with {'native MuJoCo (CPU)' if args.native else 'MuJoCo Warp (GPU)'}")
    first = measure(act, args.start, FIRST_SEEDS, details=True, native=args.native)
    others = measure(act, args.start, OTHER_SEEDS, details=False, native=args.native)
    reached = first >= NEEDED_FIRST and others >= NEEDED_OTHERS
    print(f"Goal ({NEEDED_FIRST}/10 and at least {NEEDED_OTHERS}/100): {'reached' if reached else 'not reached'}")


if __name__ == "__main__":
    main()
