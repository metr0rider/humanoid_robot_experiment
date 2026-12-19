"""Measure a trained biped: does it really walk?

The measures of an episode, from the state of the robot before each action:
- distance and mean speed (m/s);
- mean height of the pelvis, as a fraction of the standing height: a crouched
  walk has a low one;
- mean and largest tilt of the torso (degrees): a walk bent forward has a
  large one;
- steps per second: the foot behind passes in front by at least 0.10 m (as
  the reward counts them), and it was in the air at least 0.1 s: shuffling,
  stepping in place and bounces are not steps;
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

import math

import torch

import biped_env as benv

DT = benv.ACTION_SECONDS
STEP_GAP = benv.RewardSettings().step_gap  # m: a step, the foot passes in front by at least this
LIFT_HEIGHT = 0.03  # m: a foot higher than this is in the air
SHORTEST_LIFT = 0.1  # s: a step counts if its foot stayed in the air at least this long
SHORTEST_FLIGHT = 2  # actions: both feet in the air for fewer actions than this is a bounce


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
    at least SHORTEST_LIFT during one lift, from the lift that carried it in
    front (begun before) to the next step. Its length is the widest gap between
    the feet during it, its duration the time until the next step; the first
    step of an episode, begun from the feet together, has neither.
    """
    actions, episodes = valid.shape
    zeros = torch.zeros(episodes)
    ahead = zeros.clone()  # +1 left foot in front, -1 right foot, 0 not yet
    since, widest = zeros.clone(), zeros.clone()  # actions and widest gap since the last step
    air = torch.zeros(episodes, 2)  # actions in the air of each foot, in a row until now
    foot = torch.full((episodes,), -1)  # the foot of the step being made: 0 left, 1 right, -1 none
    lift = zeros.clone()  # its longest lift, in actions
    known = torch.zeros(episodes, dtype=torch.bool)  # its length and duration are known
    steps = zeros.clone()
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
        steps.add_(made.float())
        if length is None:
            return
        complete = made & known
        side = foot.clamp(min=0)
        # index_put_ with accumulate adds at (row, side) only where complete is true.
        totals[0].index_put_((rows, side), torch.where(complete, length, 0), accumulate=True)
        totals[1].index_put_((rows, side), torch.where(complete, duration, 0), accumulate=True)
        numbers.index_put_((rows, side), complete.float(), accumulate=True)

    for t in range(actions):
        now_valid = valid[t]
        up = height[t] > LIFT_HEIGHT
        air = torch.where(now_valid[:, None], torch.where(up, air + 1, 0), air)
        carried = air[rows, foot.clamp(min=0)]
        lift = torch.where(now_valid & (foot >= 0), torch.maximum(lift, carried), lift)

        gap = forward[t, :, 0] - forward[t, :, 1]
        now = torch.where(gap.abs() >= STEP_GAP, gap.sign(), 0)
        stepped = now_valid & (now != 0) & (now != ahead)
        judge(stepped, widest, (since + 1) * DT)
        new_foot = torch.where(now > 0, 0, 1)
        foot = torch.where(stepped, new_foot, foot)
        lift = torch.where(stepped, air[rows, new_foot], lift)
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
        "steps_per_second": steps / seconds,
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
