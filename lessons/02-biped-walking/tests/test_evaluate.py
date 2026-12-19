"""Tests of evaluate.py: the measures of a walk, on made-up movements."""

import math

import pytest
import torch

import biped_env as benv
import evaluate

DT = benv.ACTION_SECONDS


def feet(places, heights=None):
    """The feet of one robot, action after action: their forward positions
    [left, right] and their heights (both on the ground by default).
    Returns forward, height and valid, as gait_measures expects them."""
    count = len(places)
    places = torch.tensor(places, dtype=torch.float32)[:, None]
    heights = torch.zeros(count, 2) if heights is None else torch.tensor(heights, dtype=torch.float32)
    return places, heights[:, None], torch.ones(count, 1, dtype=torch.bool)


def apart(gaps, forward=None):
    """Forward positions of feet with these gaps (left minus right), around `forward` (0 by default)."""
    forward = [0.0] * len(gaps) if forward is None else forward
    return [[middle + gap / 2, middle - gap / 2] for gap, middle in zip(gaps, forward)]


def walking(*steps, lift=12, up=0.05):
    """Feet of a walk: steps given as (length in m, actions), left foot in front first.

    At each step, one foot goes in front of the other by the length of the
    step, while the other stands still. It is in the air for `lift` actions,
    half before the moment it comes in front, half after (the first step, from
    the start: after only). Returns the forward positions and the heights.
    """
    left, right = 0.0, 0.0
    places, heights = [], []
    for number, (length, actions) in enumerate(steps):
        side = number % 2  # 0: the left foot comes in front, 1: the right one
        if side == 0:
            left = right + length
        else:
            right = left + length
        places += [[left, right]] * actions
        heights += [[0.0, 0.0] for _ in range(actions)]
        begin = len(heights) - actions
        for t in range(max(0, begin - lift // 2), min(begin + lift - lift // 2, len(heights))):
            heights[t][side] = up
    return places, heights


def measured(places, heights=None):
    """The gait measures of one robot, as plain numbers."""
    return {name: value.item() for name, value in evaluate.gait_measures(*feet(places, heights)).items()}


def test_a_steady_walk():
    result = measured(*walking(*[(0.3, 25)] * 8))
    # 8 steps in 199 actions: from the first state to the last one.
    assert result["steps_per_second"] == pytest.approx(8 / (199 * DT))
    # The first step has no length (begun from the feet together), the last one no end.
    for name in "left_length", "right_length":
        assert result[name] == pytest.approx(0.3)
    for name in "left_duration", "right_duration":
        assert result[name] == pytest.approx(0.5)
    assert result["sliding"] == 0 and result["both_feet_up"] == 0


def test_a_limp_shows_in_the_steps_of_each_foot():
    result = measured(*walking(*[(0.3, 25), (0.5, 30)] * 4))
    assert result["left_length"] == pytest.approx(0.3) and result["left_duration"] == pytest.approx(0.5)
    assert result["right_length"] == pytest.approx(0.5) and result["right_duration"] == pytest.approx(0.6)


@pytest.mark.parametrize("places, heights", [
    (apart([0.0] * 200), None),  # standing still
    (walking(*[(0.3, 25)] * 8)[0], None),  # shuffling: the feet pass, but never leave the ground
    (walking(*[(0.3, 25)] * 8, lift=4)[0], walking(*[(0.3, 25)] * 8, lift=4)[1]),  # bounces of 0.08 s
    (walking(*[(0.05, 25)] * 8)[0], walking(*[(0.05, 25)] * 8)[1]),  # tiny steps, under 0.10 m
    (apart([0.0] * 200), walking(*[(0.3, 25)] * 8)[1]),  # stepping in place: lifted, but no foot in front
])
def test_what_is_not_a_step(places, heights):
    result = measured(places, heights)
    assert result["steps_per_second"] == 0
    assert math.isnan(result["left_length"]) and math.isnan(result["right_duration"])


def test_a_foot_lifted_long_enough_makes_a_step():
    # 5 actions in the air, 0.1 s: just enough. The first step only has 3, after the start.
    assert measured(*walking(*[(0.3, 25)] * 8, lift=5))["steps_per_second"] == pytest.approx(7 / (199 * DT))
    assert measured(*walking(*[(0.3, 25)] * 8, lift=4))["steps_per_second"] == 0


def test_sliding_is_the_speed_of_a_foot_on_the_ground():
    actions = torch.arange(100) * DT
    # Both feet on the ground, carried forward at 0.5 m/s.
    assert measured(apart([0.0] * 100, (0.5 * actions).tolist()))["sliding"] == pytest.approx(0.5, rel=1e-4)
    # The left foot in the air moves at 2 m/s, the right one stands still: no sliding.
    places = [[2.0 * time, 0.0] for time in actions.tolist()]
    assert measured(places, [[0.05, 0.0]] * 100)["sliding"] == 0


def test_both_feet_in_the_air_bounces_aside():
    heights = [[0.0, 0.0] for _ in range(100)]
    for t in [10] + list(range(30, 35)) + list(range(97, 100)):  # 1 action, a bounce; then 5; then 3 at the end
        heights[t] = [0.05, 0.05]
    assert measured(apart([0.0] * 100), heights)["both_feet_up"] == pytest.approx(8 / 100)


def test_the_states_after_the_end_of_an_episode_are_left_out():
    forward, height, valid = feet(*walking(*[(0.3, 25)] * 8))
    # A second robot, the same walk, but its episode ends after 100 actions; then anything.
    forward, height = forward.repeat(1, 2, 1), height.repeat(1, 2, 1)
    valid = valid.repeat(1, 2)
    valid[100:, 1] = False
    forward[100:, 1], height[100:, 1] = torch.nan, 5.0
    both = evaluate.gait_measures(forward, height, valid)
    alone = evaluate.gait_measures(forward[:100, 1:], height[:100, 1:], valid[:100, 1:])
    for name, values in both.items():
        assert values[1].item() == pytest.approx(alone[name].item(), nan_ok=True), name
        assert not math.isnan(values[0].item()), name


def test_the_body_measures():
    actions = 100
    positions = torch.zeros(actions, 2, 9)
    positions[:, :, benv.X] = (torch.arange(actions) * DT)[:, None]  # 1 m/s
    positions[:, :, benv.Z] = -0.1  # 10 cm lower than standing: crouched
    positions[:, :, benv.PITCH] = torch.tensor([0.1, -0.2]).repeat(actions // 2)[:, None]  # bent forward, back
    valid = torch.ones(actions, 2, dtype=torch.bool)
    valid[50:, 1] = False  # the second episode ends after 50 actions
    positions[50:, 1] = torch.nan
    result = evaluate.body_measures(positions, valid)
    assert result["distance"].tolist() == pytest.approx([99 * DT, 49 * DT])
    assert result["speed"].tolist() == pytest.approx([1.0, 1.0])
    assert result["height"].tolist() == pytest.approx([0.645 / 0.745] * 2)
    assert result["tilt"].tolist() == pytest.approx([math.degrees(0.15)] * 2)
    assert result["largest_tilt"].tolist() == pytest.approx([math.degrees(0.2)] * 2)


def test_a_robot_standing_at_its_start():
    # The real feet of the lesson's robot, standing still for 1 s at the start of episode 0.
    positions = benv.episode_start(0).expand(50, 1, 9)
    result = evaluate.measure(positions, torch.ones(50, 1, dtype=torch.bool))
    assert result["speed"].item() == 0 and result["steps_per_second"].item() == 0
    assert result["height"].item() == pytest.approx(1.0)
    assert result["sliding"].item() == 0 and result["both_feet_up"].item() == 0
    assert math.isnan(result["left_length"].item())


def test_mean_of_leaves_out_what_is_not_a_number():
    assert evaluate.mean_of(torch.tensor([1.0, math.nan, 3.0])) == 2.0
    assert math.isnan(evaluate.mean_of(torch.tensor([math.nan])))
