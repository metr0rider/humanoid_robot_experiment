"""Tests of evaluate.py: the measures of a walk, on made-up movements."""

import json
import math

import pytest
import torch

import biped_env as benv
import evaluate
import ppo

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
    assert result["both_feet_up"] == 0


def test_a_limp_shows_in_the_steps_of_each_foot():
    result = measured(*walking(*[(0.3, 25), (0.5, 30)] * 4))
    assert result["left_length"] == pytest.approx(0.3) and result["left_duration"] == pytest.approx(0.5)
    assert result["right_length"] == pytest.approx(0.5) and result["right_duration"] == pytest.approx(0.6)


def test_the_steps_of_each_foot_are_counted():
    # Alternating feet: 4 steps of each foot.
    result = measured(*walking(*[(0.3, 25)] * 8))
    assert result["left_steps_per_second"] == result["right_steps_per_second"] == pytest.approx(4 / (199 * DT))
    # The left foot drags at its last step (the seventh of the walk, at action 150): it passes in front
    # without leaving the ground. The steps of the left foot begin at actions 0, 50, 100 and 150.
    places, heights = walking(*[(0.3, 25)] * 8)
    for t in range(125, 200):
        heights[t][0] = 0.0
    result = measured(places, heights)
    assert result["right_steps_per_second"] == pytest.approx(4 / (199 * DT))
    assert result["left_steps_per_second"] == pytest.approx(3 / (199 * DT))
    assert result["steps_per_second"] == pytest.approx(7 / (199 * DT))


def test_a_foot_that_lands_just_before_passing_in_front_makes_a_step():
    # The foot is lifted 6 actions (0.12 s), and lands 2 actions before it passes the other one by 0.10 m.
    places, heights = walking(*[(0.3, 25)] * 8, lift=0)
    for begin in range(25, 200, 25):
        side = (begin // 25) % 2
        for t in range(begin - 8, begin - 2):
            heights[t][side] = 0.05
    assert measured(places, heights)["steps_per_second"] == pytest.approx(7 / (199 * DT))  # all but the first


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


def sliding(forward, height):
    """The sliding of one episode: forward and height of the 4 corners of the soles at each action."""
    forward, height = torch.tensor(forward).float()[:, None], torch.tensor(height).float()[:, None]
    return evaluate.sliding_of(forward, height, torch.ones(len(forward), 1, dtype=torch.bool)).item()


def test_sliding_is_the_speed_of_a_corner_on_the_ground():
    times = (torch.arange(100) * DT).tolist()
    on_ground = [[0.0] * 4] * 100
    # The 4 corners on the ground, carried forward at 0.5 m/s.
    assert sliding([[0.5 * s] * 4 for s in times], on_ground) == pytest.approx(0.5, rel=1e-4)
    # Standing still: no sliding.
    assert sliding([[0.0] * 4] * 100, on_ground) == 0
    # Only the left heel touches and slides at 1 m/s; the other corners move fast in the air.
    heights = [[0.0, 0.05, 0.05, 0.05]] * 100
    assert sliding([[s, 3 * s, 3 * s, 3 * s] for s in times], heights) == pytest.approx(1.0, rel=1e-4)


def test_a_foot_rolling_on_its_toe_does_not_slide():
    # The heel rises and moves forward, the toe stays where it touches the ground.
    times = (torch.arange(100) * DT).tolist()
    forward = [[0.2 + 0.1 * s, 0.3, 0.0, 0.1] for s in times]
    heights = [[0.01 + 0.02 * s, 0.0, 0.0, 0.0] for s in times]  # the heel already off the ground
    assert sliding(forward, heights) == 0


def test_a_foot_just_above_the_ground_does_not_slide():
    # 1 cm above the ground: above the contact height of 5 mm, but under the lift height of 3 cm.
    times = (torch.arange(100) * DT).tolist()
    assert sliding([[2.0 * s] * 4 for s in times], [[0.01] * 4] * 100) == 0
    assert evaluate.CONTACT_HEIGHT < evaluate.LIFT_HEIGHT


def test_the_corners_of_the_soles_match_the_feet():
    generator = torch.Generator().manual_seed(1)
    positions = benv.episode_start(0).expand(200, 9) + 0.3 * torch.randn(200, 9, generator=generator)
    forward, height = benv.feet_of(positions)
    corner_x, corner_z = benv.sole_corners(positions)
    # The middle of the sole is halfway between the heel and the toe; its lowest corner gives the height of the foot.
    assert torch.allclose(forward, (corner_x[:, 0::2] + corner_x[:, 1::2]) / 2, atol=1e-6)
    assert torch.allclose(height, torch.minimum(corner_z[:, 0::2], corner_z[:, 1::2]), atol=1e-6)
    x, _ = benv.sole_corners(benv.episode_start(0)[None])  # one robot, at its start
    assert x[0, 1] > x[0, 0] and x[0, 3] > x[0, 2]


def together(gaps, heights):
    """The share of the time with the feet together, for one episode: the gap between the feet at each action."""
    forward = torch.tensor([[gap, 0.0] for gap in gaps])[:, None]
    height = torch.tensor(heights).float()[:, None]
    return evaluate.together_of(forward, height, torch.ones(len(gaps), 1, dtype=torch.bool)).item()


def test_the_feet_together_on_the_ground():
    down, left_up = [[0.0, 0.0]] * 10, [[0.05, 0.0]] * 10
    # The foot behind passes the other in the air: never together on the ground.
    assert together([0.3, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.3, -0.3, -0.3], left_up[:7] + down[:3]) == 0
    # A stop feet side by side: 4 actions of 10 closer than 0.10 m, both feet down.
    assert together([0.3, 0.2, 0.05, 0.0, -0.05, 0.09, -0.1, -0.2, -0.3, -0.3], down) == pytest.approx(0.4)
    # Apart, both on the ground: not together.
    assert together([0.3] * 10, down) == 0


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
    assert result["feet_together"].item() == 1  # standing feet side by side
    assert math.isnan(result["left_length"].item())


def test_mean_of_leaves_out_what_is_not_a_number():
    assert evaluate.mean_of(torch.tensor([1.0, math.nan, 3.0])) == 2.0
    assert math.isnan(evaluate.mean_of(torch.tensor([math.nan])))


# --- The protocol, on fake robots --------------------------------------------


class FakeRobots:
    """Answers like BipedEnv, on the CPU: each robot goes forward at its own
    speed, and can fall or diverge at a chosen action (see plan)."""

    plan = staticmethod(lambda robot: (0.8, None, None))  # speed, action of the fall, action of the divergence

    def __init__(self, num_envs, seed=0, use_graph=True, reward=None, fall=None):
        self.num_envs = num_envs
        FakeRobots.created = self  # the last one, for the tests
        self.settings = reward, fall
        self.positions = torch.zeros(num_envs, 9)
        self.steps = torch.zeros(num_envs, dtype=torch.long)
        plans = [self.plan(robot) for robot in range(num_envs)]
        self.speed = torch.tensor([speed for speed, _, _ in plans])
        self.fall_at = torch.tensor([-1 if at is None else at for _, at, _ in plans])
        self.diverge_at = torch.tensor([-1 if at is None else at for _, _, at in plans])

    def observe(self):
        return torch.ones(self.num_envs, benv.OBS_DIM)

    def reset_to(self, starts):
        self.starts = starts.clone()
        self.positions.copy_(starts)
        return self.observe()

    def step(self, action):
        self.actions = action
        self.steps += 1
        self.positions[:, benv.X] += self.speed * DT
        diverged = self.steps == self.diverge_at
        failed = (self.steps == self.fall_at) | diverged
        timed_out = (self.steps >= benv.EPISODE_STEPS) & ~failed
        final_obs = torch.where(diverged[:, None], 0.0, self.observe())
        ended = failed | timed_out
        self.positions[ended] = 0.0  # a new episode begins, somewhere else
        self.steps[ended] = 0
        return self.observe(), torch.ones(self.num_envs), failed, timed_out, final_obs


@pytest.fixture
def robots(monkeypatch):
    """BipedEnv replaced by fake robots; set robots.plan to choose what they do."""
    monkeypatch.setattr(benv, "BipedEnv", FakeRobots)
    monkeypatch.setattr(FakeRobots, "plan", staticmethod(lambda robot: (0.8, None, None)))
    return FakeRobots


def still(obs):
    return torch.zeros(len(obs), benv.ACTION_DIM)


def test_only_the_first_episode_of_each_robot_counts(robots):
    robots.plan = staticmethod(lambda robot: (0.8, 50, None) if robot == 0 else (0.8, None, None))
    episodes = evaluate.play(still, range(3), benv.RewardSettings(), benv.FallSettings())
    assert episodes.valid.sum(dim=0).tolist() == [50, 800, 800]
    assert episodes.returns.tolist() == [50, 800, 800] and episodes.fell.tolist() == [True, False, False]
    # The new episode of robot 0, after its fall, is not measured: its speed stays 0.8 m/s.
    speeds = evaluate.measure(episodes.positions, episodes.valid)["speed"]
    assert speeds.tolist() == pytest.approx([0.8] * 3, rel=1e-4)  # float32 sums of 800 small steps


def test_each_robot_starts_as_the_episode_of_its_seed(robots):
    reward, fall = benv.RewardSettings(alive_points=1.0), benv.FallSettings(fall_steps=5)
    evaluate.play(still, range(100, 103), reward, fall)
    expected = torch.stack([benv.episode_start(seed) for seed in (100, 101, 102)])
    assert torch.equal(robots.created.starts, expected)
    assert robots.created.settings == (reward, fall)  # the rules of the training


def test_a_diverged_simulation_makes_the_evaluation_worthless(robots):
    robots.plan = staticmethod(lambda robot: (0.8, None, 30) if robot == 2 else (0.8, None, None))
    with pytest.raises(SystemExit, match="episode 102 diverged"):
        evaluate.play(still, range(100, 105), benv.RewardSettings(), benv.FallSettings())


# The measures of a good walk; each case below changes one of them.
WALK = {"speed": 0.8, "tilt": 2.0, "largest_tilt": 8.0, "height": 0.94, "left_steps_per_second": 0.9,
        "right_steps_per_second": 1.0, "steps_per_second": 1.9, "left_length": 0.4, "right_length": 0.42,
        "left_duration": 0.5, "right_duration": 0.52, "sliding": 0.05, "both_feet_up": 0.0,
        "feet_together": 0.02}


@pytest.mark.parametrize("behaviour, fell, change, expected", [
    ("walk", False, {}, "success"),
    ("walk", False, {"speed": 0.5}, "success"),
    ("walk", False, {"speed": 1.0}, "success"),
    ("walk", True, {}, "failure (fell)"),
    ("walk", False, {"speed": 0.4}, "failure (slower than 0.5 m/s)"),
    ("walk", False, {"speed": 1.6}, "failure (faster than 1.0 m/s)"),
    ("walk", False, {"tilt": 12.0}, "failure (leans 12.0 deg on average, more than 10)"),
    ("walk", False, {"largest_tilt": 35.0}, "failure (leans up to 35.0 deg, more than 30)"),
    ("walk", False, {"height": 0.8}, "failure (crouched: height 0.80, lower than 0.85)"),
    ("walk", False, {"left_steps_per_second": 0.3}, "failure (a foot makes 0.30 steps/s, fewer than 0.5)"),
    ("walk", False, {"left_steps_per_second": 0.6}, "failure (the feet do not alternate: 0.60 and 1.00 steps/s)"),
    ("walk", False, {"sliding": 0.2}, "failure (slides 0.20 m/s, more than 0.1)"),
    ("walk", False, {"left_length": 0.2}, "failure (the steps of the left foot are 0.20 m, shorter than 0.25)"),
    ("walk", False, {"right_length": float("nan")}, "failure (the steps of the right foot are nan m, shorter than 0.25)"),
    ("walk", False, {"steps_per_second": 3.5}, "failure (3.5 steps/s, more than 3)"),
    ("walk", False, {"left_length": 0.36}, "failure (the steps of the two feet differ in length: 0.36 and 0.42 m, less than 90 %)"),
    ("walk", False, {"left_length": 0.38}, "success"),  # 90.5 %
    ("walk", False, {"left_duration": 0.29, "right_duration": 0.49},
     "failure (the steps of the two feet differ in duration: 0.29 and 0.49 s, less than 90 %)"),  # try 4
    ("walk", False, {"left_duration": 0.46, "right_duration": 0.5}, "success"),  # 92 %
    ("walk", False, {"left_duration": 0.43, "right_duration": 0.5},
     "failure (the steps of the two feet differ in duration: 0.43 and 0.50 s, less than 90 %)"),
    # The trot on the spot of try 3 (galerie-comportements.md): long enough for the old numbers, not now.
    ("walk", False, {"speed": 0.75, "height": 0.88, "left_steps_per_second": 3.07, "right_steps_per_second": 3.07,
                     "steps_per_second": 6.13, "left_length": 0.12, "right_length": 0.12, "sliding": 0.01},
     "failure (the steps of the left foot are 0.12 m, shorter than 0.25)"),
    ("walk", False, {"both_feet_up": 0.08}, "failure (both feet in the air 8 % of the time, more than 5 %)"),
    ("walk", False, {"feet_together": 0.10}, "success"),
    # The step, feet together, step of try 9 (galerie-comportements.md).
    ("walk", False, {"feet_together": 0.31}, "failure (stops with the feet together 31 % of the time, more than 10 %)"),
    ("fall", True, {}, "success"),
    ("fall", False, {}, "failure (did not fall)"),
    ("stand", False, {"speed": 0.05, "left_steps_per_second": 0.0, "right_steps_per_second": 0.0}, "success"),
    ("stand", False, {"speed": -0.3}, "failure (moves at -0.30 m/s, not slower than 0.1 both ways)"),
    ("stand", False, {"speed": 0.3}, "failure (moves at 0.30 m/s, not slower than 0.1 both ways)"),
    ("stand", False, {"speed": 0.0, "height": 0.88}, "failure (crouched: height 0.88, lower than 0.9)"),
    ("stand", False, {"speed": 0.0, "tilt": 15.0}, "failure (leans 15.0 deg on average, more than 10)"),
    ("stand", True, {"speed": 0.0}, "failure (fell)"),
    ("limp", False, {"left_steps_per_second": 0.0}, "success"),
    ("limp", False, {"left_steps_per_second": 0.4}, "success"),
    ("limp", False, {}, "failure (no limp: 0.90 and 1.00 steps/s, steps alike at 70 % at least)"),
    # Try 5 (galerie-comportements.md): as many steps of both feet, but half as long and half as slow.
    ("limp", False, {"left_length": 0.20, "right_length": 0.40, "left_duration": 0.27, "right_duration": 0.59},
     "success"),
    ("limp", False, {"left_duration": 0.29, "right_duration": 0.49}, "success"),  # try 4: 59 %
    ("limp", False, {"left_length": 0.28, "right_length": 0.42}, "success"),  # 67 %
    ("limp", False, {"left_length": 0.30, "right_length": 0.42},
     "failure (no limp: 0.90 and 1.00 steps/s, steps alike at 70 % at least)"),  # 71 %
    ("limp", False, {"left_length": float("nan"), "right_length": float("nan")},
     "failure (no limp: 0.90 and 1.00 steps/s, steps alike at 70 % at least)"),
    ("limp", False, {"left_steps_per_second": 0.0, "right_steps_per_second": 0.0},
     "failure (a foot makes 0.00 steps/s, fewer than 0.5)"),
    ("limp", False, {"left_steps_per_second": 0.0, "speed": 1.6}, "failure (faster than 1.0 m/s)"),
    ("limp", False, {"left_steps_per_second": 0.0, "tilt": 12.0}, "failure (leans 12.0 deg on average, more than 10)"),
    ("run", False, {"speed": 1.6, "both_feet_up": 0.2, "height": 0.82}, "success"),
    ("run", False, {"speed": 1.2, "both_feet_up": 0.2}, "failure (slower than 1.3 m/s)"),
    ("run", False, {"speed": 1.6, "both_feet_up": 0.05}, "failure (both feet in the air 5 % of the time, less than 10 %)"),
    ("run", False, {"speed": 1.6, "both_feet_up": 0.2, "height": 0.75},
     "failure (crouched: height 0.75, lower than 0.8)"),
    ("run", False, {"speed": 1.6, "both_feet_up": 0.2, "left_steps_per_second": 0.2},
     "failure (a foot makes 0.20 steps/s, fewer than 0.5)"),  # hopping on one foot, or feet together
    ("run", False, {"speed": 1.6, "both_feet_up": 0.2, "tilt": 20.0}, "failure (leans 20.0 deg on average, more than 10)"),
])
def test_the_verdict_of_each_behaviour(behaviour, fell, change, expected):
    assert evaluate.verdict(behaviour, fell, {**WALK, **change}) == expected


def test_the_robot_of_the_port_does_not_walk_it_limps_too_fast():
    # Its measures (galerie-comportements/baseline-portage-bipede-time-limit.txt): the left foot never steps.
    port = {**WALK, "speed": 1.61, "tilt": 0.6, "largest_tilt": 3.3, "height": 0.95,
            "left_steps_per_second": 0.0, "right_steps_per_second": 1.53, "sliding": 0.05}
    assert evaluate.verdict("walk", False, port) == "failure (faster than 1.0 m/s)"
    assert evaluate.verdict("walk", False, {**port, "speed": 0.8}).startswith("failure (a foot makes 0.00")
    assert evaluate.verdict("limp", False, {**port, "speed": 0.8}) == "success"


@pytest.fixture
def by_speed(monkeypatch):
    """A behaviour that only asks 0.5 to 1.0 m/s: the fake robots have no legs to judge."""
    monkeypatch.setitem(evaluate.BEHAVIOURS, "walk", evaluate.Behaviour("0.5 to 1.0 m/s", evaluate.walking_speed))


@pytest.mark.parametrize("plan, reached, counts", [
    (lambda robot: (0.8, None, None), "reached", ("10/10", "100/100")),
    # One fall in the first 10, and 10 in the 100 others: just enough.
    (lambda robot: (0.8, 100 if robot in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90) else None, None),
     "reached", ("9/10", "90/100")),
    # Two too fast among the first 10.
    (lambda robot: (1.6 if robot < 2 else 0.8, None, None), "not reached", ("8/10", "98/100")),
])
def test_the_goal_needs_9_of_10_and_90_of_100(robots, by_speed, plan, reached, counts):
    robots.plan = staticmethod(plan)
    lines = evaluate.evaluate(still, benv.RewardSettings(), benv.FallSettings())
    assert lines[-1].endswith(f": {reached}")
    assert f"Seeds 0 to 9: {counts[0]} successes" in "\n".join(lines)
    assert f"Seeds 100 to 199: {counts[1]} successes" in "\n".join(lines)
    assert sum(line.startswith("  seed ") for line in lines) == 10  # details for the first 10 only


@pytest.fixture
def command(monkeypatch, robots, by_speed):
    """Run evaluate.py with some arguments, on the CPU and the fake robots, the walk judged by its speed."""
    monkeypatch.setattr(benv, "start_gpu", lambda: "no GPU (test)")
    monkeypatch.setattr(evaluate, "DEVICE", "cpu")

    def run_command(*arguments):
        monkeypatch.setattr("sys.argv", ["evaluate.py", *arguments])
        evaluate.main()

    return run_command


@pytest.fixture
def weights(tmp_path):
    """Weights of an untrained policy, with the settings file of their training."""
    torch.manual_seed(0)
    path = tmp_path / "policy.npz"
    ppo.save_policy(ppo.Policy(benv.OBS_DIM, benv.ACTION_DIM), path)
    path.with_suffix(".json").write_text(json.dumps({"reward": {"alive_points": 1.0}, "fall": {"fall_steps": 5}}))
    return path


def test_the_command_measures_with_the_policy_without_noise(command, weights, capsys):
    command("--weights", str(weights))
    printed = capsys.readouterr().out
    written = (weights.parent / "policy.evaluation.txt").read_text()
    assert f"Weights: {weights}" in written and "Seeds 100 to 199: 100/100 successes" in written
    assert written.splitlines()[-1] in printed and f"Written: {weights.parent / 'policy.evaluation.txt'}" in printed
    assert FakeRobots.created.settings == (benv.RewardSettings(alive_points=1.0), benv.FallSettings(fall_steps=5))
    # The actions are those of the actor alone, without noise.
    policy = ppo.load_policy(weights, benv.OBS_DIM, benv.ACTION_DIM)
    with torch.no_grad():
        assert torch.equal(FakeRobots.created.actions, policy.best_action(torch.ones(100, benv.OBS_DIM)))


def test_the_results_can_go_elsewhere(command, weights, tmp_path):
    command("--weights", str(weights), "--out", str(tmp_path / "mine.txt"))
    assert "Goal of the behaviour walk" in (tmp_path / "mine.txt").read_text()


def test_the_command_judges_the_behaviour_asked(command, weights, capsys):
    command("--weights", str(weights))  # the walk by default
    assert capsys.readouterr().out.splitlines()[-2].startswith("Goal of the behaviour walk (0.5 to 1.0 m/s;")
    command("--weights", str(weights), "--behaviour", "fall")  # the fake robots never fall
    printed = capsys.readouterr().out
    assert "Seeds 0 to 9: 0/10 successes" in printed and "-> failure (did not fall)" in printed
    assert "Goal of the behaviour fall (falls before the end of the 16 s; 9/10 and at least 90/100): not reached" in printed


def test_an_unknown_behaviour_is_refused(command, weights):
    with pytest.raises(SystemExit, match="Unknown behaviour 'jump': choose among walk, fall, stand, limp, run"):
        command("--weights", str(weights), "--behaviour", "jump")


@pytest.mark.parametrize("arguments, message", [
    (["--weights", "missing.npz"], "Weights file not found"),
    (["--weights", "{bad}"], "Could not read the weights file"),
    (["--weights", "{weights}", "--out", "{folder}/no/such/folder/out.txt"], "Could not write the results"),
    (["--weights", "{weights}", "--out", "{weights}"], "must end with .txt"),  # would replace the weights
])
def test_wrong_inputs_give_a_clear_message(command, weights, tmp_path, arguments, message):
    bad = tmp_path / "bad.npz"
    bad.write_text("not weights")
    arguments = [a.format(bad=bad, weights=weights, folder=tmp_path) for a in arguments]
    with pytest.raises(SystemExit, match=message):
        command(*arguments)


def test_without_weights_the_command_says_to_train(command, monkeypatch, tmp_path):
    import biped

    monkeypatch.setattr(biped, "TRAINED", tmp_path / "policy.npz")
    monkeypatch.setattr(biped, "LESSON_WALK", tmp_path / "policies" / "walk.npz")  # the lesson's removed too
    with pytest.raises(SystemExit, match="Train the walk of the lesson first.*--preset walk"):
        command()


def test_the_evaluation_of_the_weights_of_the_lesson_is_written_in_checkpoints(command, weights, monkeypatch, tmp_path):
    import biped

    lesson = tmp_path / "policies"
    lesson.mkdir()
    for suffix in (".npz", ".json"):
        (lesson / f"walk{suffix}").write_bytes(weights.with_suffix(suffix).read_bytes())
    monkeypatch.setattr(biped, "TRAINED", tmp_path / "checkpoints" / "policy.npz")
    monkeypatch.setattr(biped, "LESSON", lesson)
    monkeypatch.setattr(biped, "LESSON_WALK", lesson / "walk.npz")
    command()
    assert (tmp_path / "checkpoints" / "walk.evaluation.txt").is_file()
    assert sorted(p.name for p in lesson.iterdir()) == ["walk.json", "walk.npz"]


def test_a_wrong_settings_file_stops_the_evaluation(command, weights):
    weights.with_suffix(".json").write_text('{"reward": {"speed": 1}, "fall": {}}')
    with pytest.raises(SystemExit, match="unknown settings of the reward: 'speed'"):
        command("--weights", str(weights))


# --- Native MuJoCo and the comparison -----------------------------------------


def native_robots(monkeypatch, speed=0.8, falls_after=None, diverges_at=None):
    """Replace biped_env.act_once: the robot goes forward at `speed`, leans
    too much from action `falls_after` on, and gives impossible numbers at
    action `diverges_at`, counted from the start of each episode (put_at)."""
    done = {"actions": 0}
    real_put_at = benv.put_at

    def put_at(model, data, positions):
        done["actions"] = 0
        real_put_at(model, data, positions)

    def act_once(model, data, act):
        positions, speeds = benv.state_of(data)
        act(benv.observe(positions, speeds))  # the action is chosen, as by the real one
        done["actions"] += 1
        positions[:, benv.X] += speed * DT
        if falls_after is not None and done["actions"] > falls_after:
            positions[:, benv.PITCH] = 1.0
        data.qpos[:] = positions[0].numpy()
        if done["actions"] == diverges_at:
            return torch.full_like(positions, torch.nan), torch.full_like(speeds, torch.nan)
        return positions, torch.zeros_like(speeds)

    monkeypatch.setattr(benv, "put_at", put_at)
    monkeypatch.setattr(benv, "act_once", act_once)


def test_native_mujoco_plays_the_same_episodes(robots, monkeypatch):
    # The same made-up movement in both: 0.8 m/s, a fall after 100 actions (3 actions leaning).
    native_robots(monkeypatch, falls_after=100)
    robots.plan = staticmethod(lambda robot: (0.8, 103, None))
    fall = benv.FallSettings()
    native = evaluate.play_native(still, range(2), benv.RewardSettings(), fall)
    warp = evaluate.play(still, range(2), benv.RewardSettings(), fall)
    assert native.valid.sum(dim=0).tolist() == warp.valid.sum(dim=0).tolist() == [103, 103]
    assert native.fell.tolist() == warp.fell.tolist() == [True, True]
    assert torch.equal(native.positions[0], torch.stack([benv.episode_start(0), benv.episode_start(1)]))
    # The measures before the fall: only the native robot leans as it falls, the fake ones of play stay upright.
    native.valid[101:], warp.valid[101:] = False, False
    for name, values in evaluate.measure(native.positions, native.valid).items():
        expected = evaluate.measure(warp.positions, warp.valid)[name]
        assert values.tolist() == pytest.approx(expected.tolist(), rel=1e-4, abs=1e-5, nan_ok=True), name


def test_native_mujoco_scores_with_the_rules_of_the_training(robots, monkeypatch):
    # A robot that does not move and leans at once: 3 actions, then the fall and its penalty.
    native_robots(monkeypatch, speed=0.0, falls_after=0)
    reward, fall = benv.RewardSettings(alive_points=2.0), benv.FallSettings(fall_penalty=7.0)
    native = evaluate.play_native(still, range(1), reward, fall)
    assert native.valid.sum().item() == 3 and native.fell.tolist() == [True]
    leaning = benv.episode_start(0)[None].clone()
    leaning[:, benv.PITCH] = 1.0
    orders = benv.orders_of(still(leaning))
    once = benv.reward(leaning, torch.zeros(1, 9), orders, reward).item()
    assert native.returns.item() == pytest.approx(3 * once - 7.0, rel=1e-5)


def test_a_diverged_native_simulation_makes_the_evaluation_worthless(monkeypatch):
    native_robots(monkeypatch, diverges_at=20)
    with pytest.raises(SystemExit, match="episode 5 diverged"):
        evaluate.play_native(still, range(5, 7), benv.RewardSettings(), benv.FallSettings())


def faster_native(robots, monkeypatch, played):
    """play_native replaced by the fake robots of play: what --native and --compare do with it is checked."""
    real_play = evaluate.play

    def play_native(act, seeds, reward, fall):
        played.append(("native", act, seeds))
        return real_play(act, seeds, reward, fall)

    monkeypatch.setattr(evaluate, "play_native", play_native)

    def play(act, seeds, reward, fall):
        played.append(("warp", act, seeds))
        return real_play(act, seeds, reward, fall)

    monkeypatch.setattr(evaluate, "play", play)


def test_native_needs_no_gpu(command, weights, monkeypatch, robots, capsys):
    played = []
    faster_native(robots, monkeypatch, played)
    monkeypatch.setattr(benv, "start_gpu", lambda: pytest.fail("the GPU was started"))
    command("--weights", str(weights), "--native")
    assert [engine for engine, _, _ in played] == ["native", "native"]
    written = (weights.parent / "policy.native-evaluation.txt").read_text()
    assert "Simulated with native MuJoCo (CPU)" in written and "Seeds 100 to 199: 100/100" in written


def test_compare_plays_episodes_0_to_9_in_both_engines(command, weights, monkeypatch, robots):
    played = []
    faster_native(robots, monkeypatch, played)
    command("--weights", str(weights), "--compare")
    assert [(engine, seeds) for engine, _, seeds in played] == [("warp", range(10)), ("native", range(10))]
    written = (weights.parent / "policy.comparison.txt").read_text()
    assert "Comparison of the engines, seeds 0 to 9:" in written
    speed = next(line for line in written.splitlines() if line.strip().startswith("speed "))
    assert speed.split()[1:] == ["0.800", "0.800", "0.000", "0.000"]
    assert not (weights.parent / "policy.evaluation.txt").exists()


def test_native_and_compare_cannot_go_together(command, weights):
    with pytest.raises(SystemExit) as stop:
        command("--weights", str(weights), "--native", "--compare")
    assert stop.value.code == 2  # the error of argparse, with its message


@pytest.mark.heavy
def test_both_engines_play_the_same_beginning():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    benv.start_gpu()
    torch.manual_seed(0)
    policy = ppo.Policy(benv.OBS_DIM, benv.ACTION_DIM)
    native = evaluate.play_native(policy.best_action, range(3), benv.RewardSettings(), benv.FallSettings())
    warp = evaluate.play(policy.cuda().best_action, range(3), benv.RewardSettings(), benv.FallSettings())
    # The first 0.4 s, within the gap between the engines (D-023); the angles and the height.
    angles = [benv.Z, benv.PITCH, 3, 4, 5, 6, 7, 8]
    assert torch.allclose(native.positions[:20, :, angles], warp.positions[:20, :, angles], atol=5e-3)
