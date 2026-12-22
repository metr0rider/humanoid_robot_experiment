"""Tests of biped_env.py: the rules of the exercise and the batch on the GPU.

Quick tests run in seconds. Tests marked "heavy" run MuJoCo Warp on the GPU;
run them with: python -m pytest -m heavy
"""

import math

import mujoco
import numpy as np
import pytest
import torch

import biped_env as benv

FALL = benv.FallSettings()  # the fall of the lesson

def standing(count=1):
    """Positions and speeds of robots that stand still, knees straight."""
    return torch.zeros(count, 9), torch.zeros(count, 9)


# --- The rules (quick) ---


def test_model_matches_the_constants():
    model = benv.load_model()
    names = [model.joint(i).name for i in range(model.njnt)]
    assert (names[benv.X], names[benv.Z], names[benv.PITCH]) == ("root_x", "root_z", "root_pitch")
    assert names[benv.JOINTS] == ["left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"]
    # Every joint moves in one direction: same column for its position and its speed.
    assert model.jnt_qposadr.tolist() == model.jnt_dofadr.tolist() == list(range(9))
    assert model.nu == benv.ACTION_DIM
    assert model.body("pelvis").pos[2] == benv.STANDING_HEIGHT
    assert model.opt.timestep * benv.PHYSICS_STEPS * benv.EPISODE_STEPS == pytest.approx(16)  # seconds
    assert model.opt.timestep * benv.PHYSICS_STEPS == pytest.approx(benv.ACTION_SECONDS)


def test_observation_has_each_number_at_its_place():
    positions = torch.arange(1, 10)[None] / 10  # 0.1 to 0.9
    speeds = torch.arange(1, 10)[None].float()  # 1 to 9
    expected = [0.745 + 0.2, 0.3, 1, 2, 3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 4, 5, 6, 7, 8, 9]
    obs = benv.observe(positions, speeds)
    assert obs.shape == (1, benv.OBS_DIM)
    assert torch.allclose(obs, torch.tensor([expected]))


def test_observation_is_limited():
    positions, speeds = standing()
    speeds[0, benv.X], speeds[0, 8] = 50, -50
    obs = benv.observe(positions, speeds)[0]
    assert (obs[2], obs[16]) == (10, -10)


def test_orders_stay_between_minus_1_and_1():
    orders = benv.orders_of(torch.tensor([[-100, 0, 0.5, 100]]))
    assert torch.allclose(orders, torch.tensor([[-1, 0, math.tanh(0.5), 1]]))


@pytest.mark.parametrize("change, expected", [
    ({}, 0.5),  # standing still
    ({"vx": 1.0}, 2.0),
    ({"vx": 1.5}, 2.75),
    ({"vx": 9.0}, 2.75),  # faster brings nothing more
    ({"vx": -9.0}, -0.25),  # backward: 0.5 - 1.5 x 0.5
    ({"vx": 1.0, "pitch": 0.5}, 2 * math.exp(-3 * 0.25)),
    ({"vx": 1.0, "pitch": -0.5}, 2 * math.exp(-3 * 0.25)),
    ({"vx": 1.0, "z": -0.2}, 2 * math.exp(-12 * 0.04)),
    ({"orders": 0.5}, 0.5 - 0.015 * 6 * 0.25),
    ({"pitch_rate": 2.0}, 0.5 - 0.05 * 4),
])
def test_reward_values(change, expected):
    positions, speeds = standing()
    positions[0, benv.PITCH], positions[0, benv.Z] = change.get("pitch", 0), change.get("z", 0)
    speeds[0, benv.X], speeds[0, benv.PITCH] = change.get("vx", 0), change.get("pitch_rate", 0)
    score = benv.reward(positions, speeds, torch.full((1, 6), change.get("orders", 0.0)))
    assert score.shape == (1,)
    assert score.item() == pytest.approx(expected, abs=1e-6)


def test_the_default_settings_change_nothing():
    # The values of the port of the biped (documentation/features/portage-bipede.md).
    assert benv.RewardSettings() == benv.RewardSettings(
        pitch_strictness=3.0, height_strictness=12.0, alive_points=0.5, speed_points=1.5,
        slowest=-0.5, fastest=1.5, order_cost=0.015, rocking_cost=0.05)
    assert FALL == benv.FallSettings(lowest_height=0.5, largest_pitch=0.7, fall_steps=3, fall_penalty=10.0)
    # The formula of the port, written out, on robots in all kinds of states.
    generator = torch.Generator().manual_seed(0)
    positions, speeds = torch.randn(500, 9, generator=generator), 2 * torch.randn(500, 9, generator=generator)
    orders = torch.rand(500, 6, generator=generator) * 2 - 1
    height = 0.745 + positions[:, benv.Z]
    expected = (torch.exp(-3 * positions[:, benv.PITCH] ** 2) * torch.exp(-12 * (height - 0.745) ** 2)
                * (0.5 + 1.5 * speeds[:, benv.X].clamp(-0.5, 1.5))
                - 0.015 * (orders**2).sum(dim=1) - 0.05 * speeds[:, benv.PITCH] ** 2)
    assert torch.allclose(benv.reward(positions, speeds, orders), expected, atol=1e-6)
    # The target speed is off: the reward is the same to the last digit, whatever its other numbers (EQ-05).
    other_target = benv.RewardSettings(target_speed=3.0, target_width=0.01)
    assert torch.equal(benv.reward(positions, speeds, orders, other_target), benv.reward(positions, speeds, orders))
    assert torch.equal(benv.is_falling(positions), (height < 0.5) | (positions[:, benv.PITCH].abs() > 0.7))
    # The terms of the walk are off: exactly 0, whatever the feet do.
    gait = benv.Gait.start(500)
    for _ in range(30):
        walk, gait = benv.gait_reward(gait, *benv.feet_of(positions), benv.RewardSettings())
        assert torch.equal(walk, torch.zeros(500))
        positions[:, benv.JOINTS] = torch.randn(500, 6, generator=generator)


@pytest.mark.parametrize("setting, change, expected", [
    ("alive_points", {}, 0.0),  # standing still brings nothing
    ("alive_points", {"vx": 1.0}, 1.5),
    ("speed_points", {"vx": 1.0}, 0.5),
    ("fastest", {"vx": 1.5}, 0.5 + 1.5 * 0.0),  # fastest 0: no speed is paid
    ("pitch_strictness", {"vx": 1.0, "pitch": 0.5}, 2.0),  # leaning costs nothing more
    ("height_strictness", {"vx": 1.0, "z": -0.2}, 2.0),
    ("order_cost", {"orders": 0.5}, 0.5),
    ("rocking_cost", {"pitch_rate": 2.0}, 0.5),
])
def test_each_reward_setting_set_to_0_switches_its_term_off(setting, change, expected):
    positions, speeds = standing()
    positions[0, benv.PITCH], positions[0, benv.Z] = change.get("pitch", 0), change.get("z", 0)
    speeds[0, benv.X], speeds[0, benv.PITCH] = change.get("vx", 0), change.get("pitch_rate", 0)
    orders = torch.full((1, 6), change.get("orders", 0.0))
    settings = benv.RewardSettings(**{setting: 0.0})
    assert benv.reward(positions, speeds, orders, settings).item() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("settings, vx, expected", [
    ({"speed_points": 3.0}, 1.0, 3.5),
    ({"alive_points": 2.0}, 0.0, 2.0),
    ({"fastest": 1.0}, 1.5, 2.0),  # 1 m/s at most is paid
    ({"slowest": -0.1}, -9.0, 0.5 - 1.5 * 0.1),
])
def test_each_reward_setting_changes_its_term(settings, vx, expected):
    positions, speeds = standing()
    speeds[0, benv.X] = vx
    score = benv.reward(positions, speeds, torch.zeros(1, 6), benv.RewardSettings(**settings))
    assert score.item() == pytest.approx(expected, abs=1e-6)
    # Stricter: going forward while leaning brings fewer points.
    positions[0, benv.PITCH], speeds[0, benv.X] = 0.3, 1.0
    soft, strict = (benv.reward(positions, speeds, torch.zeros(1, 6), benv.RewardSettings(pitch_strictness=k))
                    for k in (3.0, 6.0))
    assert strict.item() < soft.item()


def target(**settings):
    """The settings of a reward that only follows a speed: 2 points at 0.75 m/s, nothing for going faster."""
    return benv.RewardSettings(**{"alive_points": 0.0, "speed_points": 0.0, "target_points": 2.0, **settings})


@pytest.mark.parametrize("vx, expected", [
    (0.75, 2.0),  # at the target: all the points
    (1.0, 2 * math.exp(-1)),  # one width away: about a third
    (0.5, 2 * math.exp(-1)),  # as much slower as faster
    (2.0, 2 * math.exp(-25)),  # far away: almost nothing
])
def test_the_target_speed_pays_most_at_the_target(vx, expected):
    positions, speeds = standing()
    speeds[0, benv.X] = vx
    assert benv.reward(positions, speeds, torch.zeros(1, 6), target()).item() == pytest.approx(expected, abs=1e-6)


def test_the_target_speed_can_ask_to_stand_still():
    positions, speeds = standing(3)
    speeds[:, benv.X] = torch.tensor([0.0, 0.3, -0.3])
    scores = benv.reward(positions, speeds, torch.zeros(3, 6), target(target_speed=0.0, target_width=0.1))
    assert scores[0].item() == pytest.approx(2.0) and scores[1].item() == pytest.approx(scores[2].item())
    assert scores[1].item() < 0.2  # going back is not standing still either


def test_the_target_speed_pays_less_when_leaning_or_crouching():
    positions, speeds = standing(3)
    speeds[:, benv.X] = 0.75
    positions[1, benv.PITCH], positions[2, benv.Z] = 0.5, -0.2
    scores = benv.reward(positions, speeds, torch.zeros(3, 6), target())
    assert scores[0].item() == pytest.approx(2.0)
    assert scores[1].item() == pytest.approx(2 * math.exp(-3 * 0.25), abs=1e-6)
    assert scores[2].item() == pytest.approx(2 * math.exp(-12 * 0.04), abs=1e-6)


def test_the_target_speed_adds_to_the_other_points():
    positions, speeds = standing()
    speeds[0, benv.X] = 0.75
    settings = benv.RewardSettings(target_points=1.0)  # the reward of the lesson, plus 1 point at 0.75 m/s
    assert benv.reward(positions, speeds, torch.zeros(1, 6), settings).item() == pytest.approx(0.5 + 1.5 * 0.75 + 1)


def test_each_fall_setting_changes_the_fall():
    positions, _ = standing(3)
    positions[0, benv.Z] = -0.2  # pelvis at 0.545 m
    positions[1, benv.PITCH] = 0.5
    assert benv.is_falling(positions).tolist() == [False, False, False]
    assert benv.is_falling(positions, benv.FallSettings(lowest_height=0.6)).tolist() == [True, False, False]
    assert benv.is_falling(positions, benv.FallSettings(largest_pitch=0.4)).tolist() == [False, True, False]
    # fall_steps: how many actions in a row spent falling make a fall.
    longer = benv.FallSettings(fall_steps=5)
    for count, fallen in (4, False), (5, True):
        ended = benv.how_episodes_end(torch.tensor([count]), torch.tensor([10]), torch.tensor([False]), longer)
        assert ended[0].tolist() == [fallen]
    tilted, _ = standing(1)
    tilted[0, benv.PITCH] = 0.5
    strict = benv.FallSettings(largest_pitch=0.4)
    assert benv.count_falling_steps(torch.tensor([2]), tilted, strict).tolist() == [3]
    assert benv.count_falling_steps(torch.tensor([2]), tilted).tolist() == [0]


@pytest.mark.parametrize("settings, message", [
    (benv.RewardSettings(pitch_strictness=-1.0), "pitch_strictness cannot be negative"),
    (benv.RewardSettings(height_strictness=-1.0), "height_strictness cannot be negative"),
    (benv.RewardSettings(order_cost=-0.1), "order_cost cannot be negative"),
    (benv.RewardSettings(rocking_cost=-0.1), "rocking_cost cannot be negative"),
    (benv.RewardSettings(slowest=1.0, fastest=1.0), "slowest .* must be lower than fastest"),
    (benv.RewardSettings(symmetry_cost=-1.0), "symmetry_cost cannot be negative"),
    (benv.RewardSettings(step_gap=0.0), "step_gap must be above 0"),
    (benv.RewardSettings(lift_height=-0.01), "lift_height must be above 0"),
    (benv.RewardSettings(longest_lift=0.0), "longest_lift must be above 0"),
    (benv.RewardSettings(target_points=-1.0), "target_points cannot be negative"),
    (benv.RewardSettings(step_lift=-0.1), "step_lift cannot be negative"),
    (benv.RewardSettings(pause_gap=-0.1), "pause_gap cannot be negative"),
    (benv.RewardSettings(pause_cost=-1.0), "pause_cost cannot be negative"),
    (benv.RewardSettings(flight_points=-1.0), "flight_points cannot be negative"),
    (benv.RewardSettings(step_travel=-0.1), "step_travel cannot be negative"),
    (benv.RewardSettings(pause_width=0.0), "pause_width must be above 0"),
    (benv.RewardSettings(step_lift=math.inf), "step_lift must be a finite number"),
    (benv.RewardSettings(target_speed=-0.5), "target_speed cannot be negative"),
    (benv.RewardSettings(target_width=0.0), "target_width must be above 0"),
    (benv.RewardSettings(target_width=-0.1), "target_width must be above 0"),
    (benv.RewardSettings(target_width=math.nan), "target_width must be a finite number"),
    (benv.RewardSettings(speed_points=math.nan), "speed_points must be a finite number"),
    (benv.RewardSettings(alive_points=math.inf), "alive_points must be a finite number"),
    (benv.RewardSettings(alive_points="1"), "alive_points must be a number"),
    (benv.FallSettings(lowest_height=0.0), "lowest_height must be between 0 and the standing height"),
    (benv.FallSettings(lowest_height=0.8), "lowest_height must be between 0 and the standing height"),
    (benv.FallSettings(largest_pitch=0.0), "largest_pitch must be between 0 and pi"),
    (benv.FallSettings(largest_pitch=4.0), "largest_pitch must be between 0 and pi"),
    (benv.FallSettings(fall_steps=0), "fall_steps must be at least 1"),
    (benv.FallSettings(fall_steps=benv.EPISODE_STEPS + 1), "at most the 800 actions"),
    (benv.FallSettings(fall_steps=10**400), "fall_steps must be a finite number"),
    (benv.FallSettings(lowest_height=10**400), "lowest_height must be a finite number"),
    (benv.FallSettings(fall_steps=2.5), "fall_steps must be a whole number"),
    (benv.FallSettings(fall_steps=True), "fall_steps must be a number"),
    (benv.FallSettings(fall_penalty=-1.0), "fall_penalty cannot be negative"),
])
def test_impossible_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        settings.check()


def test_possible_settings_are_accepted():
    benv.RewardSettings().check()
    FALL.check()
    # 0 switches a term off; negative points are allowed: to explore, a robot can be paid to go back.
    benv.RewardSettings(alive_points=-1.0, speed_points=-1.5, pitch_strictness=0.0, order_cost=0.0).check()
    benv.FallSettings(fall_penalty=0.0, fall_steps=1, largest_pitch=math.pi).check()


def test_the_sizes_of_the_legs_are_those_of_the_model():
    model = benv.load_model()
    assert model.body("left_thigh").pos[2] == model.body("right_thigh").pos[2] == -benv.HIP_BELOW_PELVIS
    assert model.body("left_shin").pos[2] == -benv.THIGH and model.body("left_foot").pos[2] == -benv.SHIN
    sole = model.geom("left_foot")
    assert sole.pos[0] == pytest.approx(benv.SOLE_MIDDLE)
    assert sole.pos[2] - sole.size[2] == pytest.approx(-benv.SOLE_BELOW_ANKLE)
    assert sole.size[0] == benv.HALF_SOLE
    for part in "thigh", "shin", "foot":
        assert np.array_equal(model.body(f"left_{part}").pos[[0, 2]], model.body(f"right_{part}").pos[[0, 2]])
    assert np.array_equal(model.geom("left_foot").size, model.geom("right_foot").size)


def test_the_feet_are_where_mujoco_puts_them():
    model = benv.load_model()
    data = mujoco.MjData(model)
    generator = torch.Generator().manual_seed(0)
    positions = torch.rand(200, 9, generator=generator) * 2 - 1  # between -1 and 1
    positions[:, 4] = positions[:, 4].abs() * 2  # knees bent, as they can be
    positions[:, 7] = positions[:, 7].abs() * 2
    forward, height = benv.feet_of(positions)
    assert forward.shape == height.shape == (200, 2)
    for robot in range(200):
        data.qpos[:] = positions[robot].numpy()
        mujoco.mj_kinematics(model, data)  # places the bodies, nothing more
        for column, side in enumerate(("left", "right")):
            geom = data.geom(f"{side}_foot")
            turn = geom.xmat.reshape(3, 3)
            middle = geom.xpos + turn @ [0, 0, -model.geom(f"{side}_foot").size[2]]
            corners = [geom.xpos + turn @ [dx, 0, -model.geom(f"{side}_foot").size[2]] for dx in (-0.15, 0.15)]
            assert forward[robot, column].item() == pytest.approx(middle[0], abs=1e-5)
            assert height[robot, column].item() == pytest.approx(min(c[2] for c in corners), abs=1e-5)


def test_a_standing_robot_has_its_feet_on_the_ground():
    positions, _ = standing(1)
    forward, height = benv.feet_of(positions)
    # Straight legs: the soles 0.07 + 0.30 + 0.30 + 0.075 = 0.745 m below the pelvis, on the ground.
    assert torch.allclose(height, torch.zeros(1, 2), atol=1e-6)
    assert torch.allclose(forward, torch.full((1, 2), benv.SOLE_MIDDLE))
    # A hip turned forward (negative angle) puts that foot in front, and lifts it.
    positions[0, 3] = -0.5
    forward, height = benv.feet_of(positions)
    assert forward[0, 0] > forward[0, 1] and height[0, 0] > 0.03  # the heel goes down a little


def walk(gaps, heights=None, places=None, **settings):
    """Play a walk of one robot, action after action: the gap between the feet
    (left minus right), their heights and where their middle is (m forward,
    0 by default). Returns the points of each action."""
    settings = benv.RewardSettings(**settings)
    gait, points = benv.Gait.start(1), []
    for i, gap in enumerate(gaps):
        place = places[i] if places else 0.0
        forward = torch.tensor([[place + gap / 2, place - gap / 2]])
        height = torch.tensor([heights[i] if heights else (0.0, 0.0)])
        score, gait = benv.gait_reward(gait, forward, height, settings)
        points.append(round(score.item(), 6))
    return points, gait


def swing(amplitude, actions_per_step, steps):
    """The gap between the feet of a robot that walks: a sine, one foot then the other in front."""
    count = actions_per_step * steps
    return [amplitude * math.sin(math.pi * (i + 1) / actions_per_step) for i in range(count)]


def test_alternating_feet_earn_points():
    # 0.3 m, a step every 25 actions (0.5 s), 8 steps: 8 changes of the foot in front.
    points, _ = walk(swing(0.3, 25, 8), step_points=1.0)
    assert sum(points) == 8 and set(points) == {0, 1}
    assert walk([0.0] * 200, step_points=1.0)[0] == [0] * 200  # feet together: nothing
    assert sum(walk(swing(0.05, 25, 8), step_points=1.0)[0]) == 0  # shuffling: nothing
    assert sum(walk(swing(0.05, 25, 8), step_points=1.0, step_gap=0.04)[0]) == 8  # unless step_gap allows it
    # One foot that goes in front and stays there: one step, the first.
    assert sum(walk([0.3] * 200, step_points=1.0)[0]) == 1
    # A foot that goes back and forth on the same side makes no step.
    assert sum(walk([0.3, 0.0, 0.3, 0.0, 0.3], step_points=1.0)[0]) == 1


def test_lifting_one_foot_earns_points():
    dt = benv.ACTION_SECONDS
    one_up = [(0.05, 0.0)] * 40
    points, _ = walk([0.0] * 40, one_up, lift_points=1.0)
    assert points == [dt] * 25 + [0] * 15  # paid during 0.5 s, then nothing
    points, _ = walk([0.0] * 40, one_up, lift_points=1.0, longest_lift=0.2)
    assert points == [dt] * 10 + [0] * 30
    assert walk([0.0] * 5, [(0.05, 0.05)] * 5, lift_points=1.0)[0] == [0] * 5  # a jump: nothing
    assert walk([0.0] * 5, [(0.02, 0.0)] * 5, lift_points=1.0)[0] == [0] * 5  # under lift_height: on the ground
    # The other foot up: its own time in the air begins at 0.
    points, _ = walk([0.0] * 50, [(0.05, 0.0)] * 25 + [(0.0, 0.05)] * 25, lift_points=1.0)
    assert points == [dt] * 50


def steps(*steps):
    """The gap between the feet for steps given as (length in m, actions), the left foot in front first.

    The gap jumps from one side to the other: each step begins exactly at its first action.
    """
    gaps = []
    for number, (length, actions) in enumerate(steps):
        gaps += [length if number % 2 == 0 else -length] * actions
    return gaps


def test_unequal_steps_cost():
    # Alike steps cost nothing.
    points, gait = walk(steps(*[(0.3, 25)] * 8), symmetry_cost=1.0)
    assert points == [0] * 200
    assert gait.last_length.item() == pytest.approx(0.3)
    assert gait.last_duration.item() == pytest.approx(0.5)
    # A longer step, then a step as before: each one is compared with the previous one, when it ends.
    # The cost of a step is paid at the first action of the next one.
    points, _ = walk(steps((0.3, 25), (0.3, 25), (0.45, 25), (0.3, 25), (0.3, 1)), symmetry_cost=1.0)
    assert [i for i, x in enumerate(points) if x] == [75, 100]
    assert [-points[75], -points[100]] == pytest.approx([0.15 / 0.375] * 2, abs=1e-5)  # 0.4
    # The same length, but a slower step: the duration counts too.
    points, _ = walk(steps((0.3, 25), (0.3, 25), (0.3, 50), (0.3, 1)), symmetry_cost=2.0)
    assert -sum(points) == pytest.approx(2 * 0.5 / 0.75, abs=1e-5)  # 1 s against 0.5 s
    # The more they differ, the more it costs.
    small, large = (-sum(walk(steps((0.3, 25), (0.3, 25), (a, 25), (0.3, 1)), symmetry_cost=1.0)[0])
                    for a in (0.35, 0.5))
    assert 0 < small < large
    # The first complete step is compared with nothing.
    assert walk(steps((0.3, 25), (0.3, 1)), symmetry_cost=1.0)[0] == [0] * 26


def lifted(count, actions, feet=(0, 1)):
    """Heights for the walk of steps(): the foot of step n, left when n is even, in the air during the
    `actions` actions before its step, if it is among `feet`."""
    heights = [[0.0, 0.0] for _ in range(25 * count)]
    for n in range(1, count):
        foot = n % 2
        if foot in feet:
            for i in range(25 * n - actions, 25 * n):
                heights[i][foot] = 0.05
    return [tuple(h) for h in heights]


def step_together(count, pause):
    """The step, feet together, step of try 9: each step from 0.3 m on one side to 0.3 m on the other, with
    `pause` actions with the feet side by side between them; the foot that moves is in the air during the
    5 actions before and the 5 actions after the beginning of its step, on the ground the rest of the time."""
    gaps, starts = [], []
    for n in range(count):
        starts.append(len(gaps))
        gaps += [0.3 if n % 2 == 0 else -0.3] * 20 + [0.0] * pause
    heights = [(0.0, 0.0)] * len(gaps)
    for start in starts[1:]:
        for i in range(start - 5, start + 5):
            heights[i] = (0.05, 0.0)
    return gaps, heights


def test_a_step_after_a_stop_feet_together_can_pay_nothing():
    flowing, flowing_up = step_together(8, pause=0)
    stopping, stopping_up = step_together(8, pause=10)
    # Off by default: a stop changes nothing.
    assert sum(walk(stopping, stopping_up, step_points=1.0)[0]) == 8
    # On: a foot that passes the other in one move pays; a stop feet together on the ground cancels the step.
    assert sum(walk(flowing, flowing_up, step_points=1.0, pause_gap=0.1)[0]) == 8
    assert sum(walk(stopping, stopping_up, step_points=1.0, pause_gap=0.1)[0]) == 1  # the first one, before any stop
    # Feet side by side, but one of them in the air: not a stop.
    lifted_stop = [(0.05, 0.0) if gap == 0.0 else up for gap, up in zip(stopping, stopping_up, strict=True)]
    assert sum(walk(stopping, lifted_stop, step_points=1.0, pause_gap=0.1)[0]) == 8
    # Feet 15 cm apart are not side by side with pause_gap 0.1, but are with 0.2 (step_gap 0.25: not a step either).
    apart = [0.15 * (1 if g == 0.0 else 0) + g for g in stopping]
    assert sum(walk(apart, stopping_up, step_points=1.0, step_gap=0.25, pause_gap=0.1)[0]) == 8
    assert sum(walk(apart, stopping_up, step_points=1.0, step_gap=0.25, pause_gap=0.2)[0]) == 1
    # The stop is forgotten at each step: one stop cancels only the step that follows it.
    once = stopping[:30] + flowing[20:]
    once_up = stopping_up[:30] + flowing_up[20:]
    assert sum(walk(once, once_up, step_points=1.0, pause_gap=0.1)[0]) == 7


def test_a_stop_feet_together_can_cost():
    stopping, stopping_up = step_together(8, pause=10)
    flowing, flowing_up = step_together(8, pause=0)
    # Off by default.
    assert sum(walk(stopping, stopping_up)[0]) == 0
    # 45 actions feet together on the ground (7 stops of 5, the foot up the 5 others, then a last stop of 10),
    # at 5 points per second: 4.5 points; every step still pays.
    points, _ = walk(stopping, stopping_up, pause_cost=5.0)
    assert sum(points) == pytest.approx(-4.5)
    assert sum(walk(stopping, stopping_up, pause_cost=5.0, step_points=1.0)[0]) == pytest.approx(8 - 4.5)
    # A foot that passes the other in one move, or feet apart, or a foot in the air: nothing to pay.
    assert sum(walk(flowing, flowing_up, pause_cost=5.0)[0]) == 0
    assert sum(walk([0.15] * 50, None, pause_cost=5.0)[0]) == 0
    assert sum(walk([0.0] * 50, [(0.05, 0.0)] * 50, pause_cost=5.0)[0]) == 0
    # The width follows the setting: 15 cm apart are side by side with 0.2.
    assert sum(walk([0.15] * 50, None, pause_cost=5.0, pause_width=0.2)[0]) == pytest.approx(-5.0)


def test_a_step_can_ask_to_travel():
    # 8 steps of 0.3 m, one every 25 actions (0.5 s), the robot going forward at 0.5 m/s: 0.25 m per step.
    gaps = swing(0.3, 25, 8)
    going = [0.5 * 0.02 * i for i in range(len(gaps))]
    # Off by default: a step pays even in place.
    assert sum(walk(gaps, None, None, step_points=1.0)[0]) == 8
    # On: steps that travel 0.25 m pay with 0.2, not with 0.3 (but the first one, which has nothing before it).
    assert sum(walk(gaps, None, going, step_points=1.0, step_travel=0.2)[0]) == 8
    assert sum(walk(gaps, None, going, step_points=1.0, step_travel=0.3)[0]) == 1
    # Steps in place, the feet opening wide: only the first one.
    assert sum(walk(gaps, None, None, step_points=1.0, step_travel=0.2)[0]) == 1
    # The same distance in twice as many steps: half as far per step, nothing more than the first.
    quick = swing(0.3, 12, 16)
    assert sum(walk(quick, None, [0.5 * 0.02 * i for i in range(len(quick))], step_points=1.0,
                    step_travel=0.2)[0]) == 1


def test_both_feet_in_the_air_can_pay():
    # A run: 10 actions both feet up, then 10 with one foot down, five times.
    stride = [(0.05, 0.05)] * 10 + [(0.0, 0.05)] * 10
    # Off by default.
    assert sum(walk([0.0] * 100, stride * 5)[0]) == 0
    # On: 50 actions in flight, 0.02 s each, at 5 points per second: 5 points; one foot up pays nothing.
    assert sum(walk([0.0] * 100, stride * 5, flight_points=5.0)[0]) == pytest.approx(5.0)
    assert sum(walk([0.0] * 100, [(0.0, 0.05)] * 100, flight_points=5.0)[0]) == 0
    assert sum(walk([0.0] * 100, None, flight_points=5.0)[0]) == 0
    # The feet must come down: 1 s in the air pays only the first longest_lift seconds (0.5 s: 2.5 points).
    assert sum(walk([0.0] * 50, [(0.05, 0.05)] * 50, flight_points=5.0)[0]) == pytest.approx(2.5)
    # Higher than lift_height only: 2 cm is still on the ground.
    assert sum(walk([0.0] * 100, [(0.02, 0.02)] * 100, flight_points=5.0)[0]) == 0


def test_a_step_can_ask_for_a_lifted_foot():
    gaps = steps(*[(0.3, 25)] * 8)
    # Without step_lift, every step pays, lifted or not.
    assert sum(walk(gaps, lifted(8, 10), step_points=1.0)[0]) == 8
    assert sum(walk(gaps, None, step_points=1.0)[0]) == 8
    # Each foot lifted 0.2 s before its step: all pay, but the first one, begun from the feet on the ground.
    assert sum(walk(gaps, lifted(8, 10), step_points=1.0, step_lift=0.1)[0]) == 7
    # Exactly 0.1 s, 5 actions: enough.
    assert sum(walk(gaps, lifted(8, 5), step_points=1.0, step_lift=0.1)[0]) == 7
    # 0.08 s: not enough.
    assert sum(walk(gaps, lifted(8, 4), step_points=1.0, step_lift=0.1)[0]) == 0
    # Only the left foot lifts, the right one drags: only the steps of the left foot pay.
    assert sum(walk(gaps, lifted(8, 10, feet=(0,)), step_points=1.0, step_lift=0.1)[0]) == 3
    # Feet that never leave the ground: nothing.
    assert sum(walk(gaps, None, step_points=1.0, step_lift=0.1)[0]) == 0


def test_a_new_episode_forgets_the_steps():
    # Ends with a short stop feet together on the ground, then the left foot up again, the robot going
    # forward: every memory is used.
    _, gait = walk(swing(0.3, 25, 4) + [0.06] * 3, [(0.05, 0.0)] * 100 + [(0.0, 0.0)] * 2 + [(0.05, 0.0)],
                   [0.01 * i for i in range(103)], pause_gap=0.1)
    assert all(memory.abs().sum() > 0 for memory in vars(gait).values())
    gait.forget(torch.tensor([True]))
    assert all((memory == 0).all() for memory in vars(gait).values())
    # Two robots: only the one that ended forgets.
    two = benv.Gait.start(2)
    two.ahead[:] = 1
    two.air_time[:] = 0.1
    two.forget(torch.tensor([False, True]))
    assert two.ahead.tolist() == [1, 0] and two.air_time.flatten().tolist() == pytest.approx([0.1, 0.1, 0, 0])


def test_falling_is_too_low_or_too_tilted():
    positions, _ = standing(7)
    positions[:3, benv.Z] = torch.tensor([-0.24, -0.25, 0.5])  # height 0.505, 0.495, and a jump
    positions[3:, benv.PITCH] = torch.tensor([0.69, 0.71, -0.69, -0.71])
    assert benv.is_falling(positions).tolist() == [False, True, False, False, True, False, True]


def test_starts_are_close_to_the_standing_posture():
    starts = benv.draw_starts(20_000, torch.Generator().manual_seed(0))
    expected = torch.tensor([0, 0, 0, *benv.START_JOINTS])
    spread = torch.tensor([0, 0, 0.015] + [0.01] * 6)
    assert torch.allclose(starts.mean(0), expected, atol=5e-4)
    assert torch.allclose(starts.std(0), spread, atol=5e-4)
    again = benv.draw_starts(20_000, torch.Generator().manual_seed(0))
    assert torch.equal(starts, again)


def test_the_lesson_starts_with_the_right_leg_in_front():
    forward, _ = benv.feet_of(benv.draw_starts(1000, torch.Generator().manual_seed(0)))
    assert (forward[:, 1] > forward[:, 0]).all()  # right foot ahead of the left one, every time


def test_the_mirror_swaps_the_legs():
    positions = torch.arange(18.0).reshape(2, 9)
    mirror = benv.mirrored(positions)
    assert mirror[0].tolist() == [0, 1, 2, 6, 7, 8, 3, 4, 5]
    assert torch.equal(benv.mirrored(mirror), positions)  # twice: back to the start
    forward, height = benv.feet_of(positions)
    mirror_forward, mirror_height = benv.feet_of(mirror)
    assert torch.allclose(mirror_forward, forward.flip(1)) and torch.allclose(mirror_height, height.flip(1))


def test_without_mirror_the_starts_are_those_of_the_lesson():
    # The drawing of the lesson, written again: no number more is drawn at 0.
    random = torch.randn(500, 7, generator=torch.Generator().manual_seed(5))
    expected = torch.zeros(500, 9)
    expected[:, benv.PITCH] = benv.START_PITCH_SPREAD * random[:, 0]
    expected[:, benv.JOINTS] = torch.tensor(benv.START_JOINTS) + benv.START_JOINTS_SPREAD * random[:, 1:]
    for starts in (benv.draw_starts(500, torch.Generator().manual_seed(5)),
                   benv.draw_starts(500, torch.Generator().manual_seed(5), mirror_share=0.0)):
        assert torch.equal(starts, expected)


def test_a_share_of_the_starts_can_be_mirrored():
    plain = benv.draw_starts(20_000, torch.Generator().manual_seed(0))
    all_mirrored = benv.draw_starts(20_000, torch.Generator().manual_seed(0), mirror_share=1.0)
    assert torch.equal(all_mirrored, benv.mirrored(plain))  # the same numbers, legs swapped
    half = benv.draw_starts(20_000, torch.Generator().manual_seed(0), mirror_share=0.5)
    forward, _ = benv.feet_of(half)
    left_in_front = (forward[:, 0] > forward[:, 1]).float().mean().item()
    assert 0.48 < left_in_front < 0.52
    again = benv.draw_starts(20_000, torch.Generator().manual_seed(0), mirror_share=0.5)
    assert torch.equal(half, again)
    # Each start is either the plain one or its mirror.
    assert ((half == plain).all(1) | (half == benv.mirrored(plain)).all(1)).all()


@pytest.mark.parametrize("share, message", [
    (-0.1, "mirror_share must be between 0 and 1"),
    (1.5, "mirror_share must be between 0 and 1"),
    (math.nan, "mirror_share must be a finite number"),
    (True, "mirror_share must be a number"),
])
def test_impossible_start_settings_are_refused(share, message):
    with pytest.raises(ValueError, match=message):
        benv.StartSettings(mirror_share=share).check()
    benv.StartSettings(mirror_share=0.0).check()
    benv.StartSettings(mirror_share=1.0).check()


def test_the_mirror_of_an_observation_and_of_an_action():
    obs, action = torch.arange(34.0).reshape(2, 17), torch.arange(6.0)
    assert benv.mirror_obs(obs)[0].tolist() == [0, 1, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]
    assert benv.mirror_action(action).tolist() == [3, 4, 5, 0, 1, 2]
    assert torch.equal(benv.mirror_obs(benv.mirror_obs(obs)), obs)  # twice: back to the start
    assert torch.equal(benv.mirror_action(benv.mirror_action(action)), action)


def test_the_mirrored_robot_is_seen_as_the_mirror_of_its_observation():
    generator = torch.Generator().manual_seed(1)
    positions, speeds = torch.randn(50, 9, generator=generator), torch.randn(50, 9, generator=generator)
    assert torch.equal(benv.observe(benv.mirrored(positions), benv.mirrored(speeds)),
                       benv.mirror_obs(benv.observe(positions, speeds)))


def test_the_mirror_swaps_the_joints_and_motors_named_left_and_right():
    model = benv.load_model()
    name = lambda kind, i: mujoco.mj_id2name(model, kind, i)  # noqa: E731
    first_joint = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_hip")])
    for i in range(model.njnt):
        joint = name(mujoco.mjtObj.mjOBJ_JOINT, i)
        if joint.startswith("left_"):
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_" + joint[5:])
            left, right = int(model.jnt_qposadr[i]) - first_joint, int(model.jnt_qposadr[j]) - first_joint
            assert benv.MIRROR_ACTION[left] == right and benv.MIRROR_ACTION[right] == left, joint
            # Its angle and its speed in the observation.
            for column in benv.PELVIS_NUMBERS, benv.PELVIS_NUMBERS + benv.ACTION_DIM:
                assert benv.MIRROR_OBS[column + left] == column + right, joint
    for k in range(model.nu):
        motor = name(mujoco.mjtObj.mjOBJ_ACTUATOR, k)
        other = motor.replace("left_", "right_") if motor.startswith("left_") else motor.replace("right_", "left_")
        assert benv.MIRROR_ACTION[k] == mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, other), motor
        assert name(mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[k, 0]) == motor  # the motor of its joint


def test_the_physics_of_the_robot_is_symmetric():
    model = benv.load_model()
    plain, mirror = mujoco.MjData(model), mujoco.MjData(model)
    start = benv.episode_start(3)
    benv.put_at(model, plain, start)
    benv.put_at(model, mirror, benv.mirrored(start[None])[0])
    generator = torch.Generator().manual_seed(0)
    for _ in range(50):  # 1 s
        orders = torch.rand(6, generator=generator, dtype=torch.float64) * 2 - 1
        plain.ctrl[:] = orders.numpy()
        mirror.ctrl[:] = benv.mirror_action(orders).numpy()
        for _ in range(benv.PHYSICS_STEPS):
            mujoco.mj_step(model, plain)
            mujoco.mj_step(model, mirror)
    back = benv.mirrored(torch.tensor(mirror.qpos)[None])[0].numpy()
    assert np.abs(plain.qpos - back).max() < 1e-9  # measured: 2e-14


def test_missing_model_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="Model file not found"):
        benv.load_model(tmp_path / "nothing.xml")


def test_no_gpu_gives_a_clear_message(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="check_setup.py"):
        benv.start_gpu()


# --- The batch on the GPU (heavy) ---


@pytest.fixture(scope="module")
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    return benv.start_gpu()


def still(env):
    """The action that gives no order to the motors."""
    return torch.zeros(env.num_envs, benv.ACTION_DIM, device="cuda")


def tilt(env, robot, pitch, pitch_rate=0.0):
    """Put a robot in the air, leaning, so that the ground does not change its movement."""
    env.positions[robot, benv.Z] = 1.0
    env.positions[robot, benv.PITCH] = pitch
    env.speeds[robot, benv.PITCH] = pitch_rate


def is_a_start(env, robot):
    """Is this robot at a starting posture, with everything forgotten?"""
    expected = torch.tensor([0, 0, 0, *benv.START_JOINTS], device="cuda")
    return bool(torch.allclose(env.positions[robot], expected, atol=0.1)
                and (env.speeds[robot] == 0).all() and env.steps[robot] == 0 and env.falling_steps[robot] == 0
                and all((memory[robot] == 0).all() for memory in vars(env.gait).values()))


@pytest.mark.heavy
def test_at_least_one_biped_is_needed(gpu):
    with pytest.raises(ValueError, match="At least one biped"):
        benv.BipedEnv(0)


@pytest.mark.heavy
def test_impossible_settings_stop_the_environment(gpu):
    with pytest.raises(ValueError, match="fall_steps must be at least 1"):
        benv.BipedEnv(1, fall=benv.FallSettings(fall_steps=0))
    with pytest.raises(ValueError, match="order_cost cannot be negative"):
        benv.BipedEnv(1, reward=benv.RewardSettings(order_cost=-1.0))
    with pytest.raises(ValueError, match="mirror_share must be between 0 and 1"):
        benv.BipedEnv(1, start=benv.StartSettings(mirror_share=2.0))


@pytest.mark.heavy
def test_the_environment_can_start_mirrored(gpu):
    env = benv.BipedEnv(64, start=benv.StartSettings(mirror_share=1.0))
    forward, _ = benv.feet_of(env.positions)
    assert (forward[:, 0] > forward[:, 1]).all()  # every left foot in front
    env.reset()
    forward, _ = benv.feet_of(env.positions)
    assert (forward[:, 0] > forward[:, 1]).all()
    forward, _ = benv.feet_of(benv.BipedEnv(64).positions)
    assert (forward[:, 1] > forward[:, 0]).all()  # the lesson: right foot in front


@pytest.mark.heavy
def test_the_environment_follows_its_settings(gpu):
    reward = benv.RewardSettings(alive_points=2.0, order_cost=0.0)
    fall = benv.FallSettings(fall_steps=1, fall_penalty=3.0, largest_pitch=0.3)
    env = benv.BipedEnv(2, reward=reward, fall=fall)
    tilt(env, 0, pitch=0.5)  # falling by these settings, not by those of the lesson
    _, score, failed, _, _ = env.step(still(env) + 1)
    assert failed.tolist() == [True, False]  # at the first action spent falling
    expected = benv.reward(env.positions, env.speeds, still(env) + 1, reward)[1]  # robot 1 has not restarted
    assert score[1].item() == pytest.approx(expected.item(), abs=1e-5)
    # Robot 0 was 1 m too high: almost no points, a small cost for turning while
    # it falls, and the penalty of 3 points, not 10.
    assert -4.0 < score[0].item() < -3.0
    env.speeds[1, benv.X] = math.nan
    assert env.step(still(env))[1][1].item() == -3.0  # a diverged simulation costs the same


@pytest.mark.heavy
def test_the_environment_pays_the_walk(gpu):
    reward = benv.RewardSettings(step_points=1.0, lift_points=2.0, symmetry_cost=0.5)
    env = benv.BipedEnv(16, seed=3, reward=reward)
    generator = torch.Generator(device="cuda").manual_seed(0)
    differences = []
    for _ in range(60):
        action = torch.randn(16, 6, device="cuda", generator=generator)
        before = benv.Gait(**{name: memory.clone() for name, memory in vars(env.gait).items()})
        _, score, failed, timed_out, _ = env.step(action)
        # The robots that go on: their score is the reward of before, plus the points of the walk.
        # (The others have restarted: their positions are no longer those of the score.)
        kept = ~(failed | timed_out)
        expected_walk, _ = benv.gait_reward(before, *benv.feet_of(env.positions), reward)
        others = benv.reward(env.positions, env.speeds, benv.orders_of(action), reward)
        assert torch.allclose(score[kept], (others + expected_walk)[kept], atol=1e-5)
        differences.append(expected_walk[kept].abs().sum().item())
    assert sum(differences) > 0  # random actions move the feet: some points were given


@pytest.mark.heavy
def test_pytorch_shares_the_memory_of_the_simulation(gpu):
    env = benv.BipedEnv(4)
    for view, array in ((env.positions, env.data.qpos), (env.speeds, env.data.qvel),
                        (env.motors, env.data.ctrl), (env.to_reset_view, env.to_reset)):
        assert view.data_ptr() == array.ptr


@pytest.mark.heavy
def test_a_step_gives_five_tensors_of_the_right_shape(gpu):
    env = benv.BipedEnv(3)
    obs, score, failed, timed_out, final_obs = env.step(still(env))
    assert obs.shape == final_obs.shape == (3, 17)
    assert score.shape == failed.shape == timed_out.shape == (3,)
    assert obs.device.type == "cuda" and obs.dtype == score.dtype == torch.float32
    assert failed.dtype == timed_out.dtype == torch.bool
    assert torch.equal(obs, final_obs)  # no episode has ended
    assert not failed.any()


@pytest.mark.heavy
def test_the_score_counts_the_orders_really_given(gpu):
    # An action of 100 is an order of 1: it costs as much as an order of 1, not of 100.
    env = benv.BipedEnv(1)
    score = env.step(still(env) + 100)[1]
    assert torch.equal(env.motors, still(env) + 1)
    assert torch.allclose(score, benv.reward(env.positions, env.speeds, still(env) + 1))


@pytest.mark.heavy
def test_returned_tensors_do_not_change_at_the_next_step(gpu):
    env = benv.BipedEnv(2)
    results = env.step(still(env))
    copies = [x.clone() for x in results]
    env.step(still(env) + 1)
    assert all(torch.equal(x, copy) for x, copy in zip(results, copies))


@pytest.mark.heavy
def test_the_graphs_give_the_same_states_as_the_plain_calls(gpu):
    plain, graph = benv.BipedEnv(8, seed=1, use_graph=False), benv.BipedEnv(8, seed=1)
    assert torch.equal(plain.positions, graph.positions)
    generator = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(15):
        action = torch.randn(8, 6, device="cuda", generator=generator)
        plain.step(action)
        graph.step(action)
    assert torch.allclose(plain.positions, graph.positions, atol=1e-3)
    # The restart too, after a movement.
    ended = torch.arange(8, device="cuda") % 2 == 0
    plain._restart(ended)
    graph._restart(ended)
    assert torch.equal(plain.positions[ended], graph.positions[ended])
    assert all(is_a_start(env, robot) for env in (plain, graph) for robot in (0, 2, 4, 6))


def test_each_episode_of_the_window_has_its_own_start():
    first = benv.episode_start(3)
    assert torch.equal(first, benv.episode_start(3))  # the same every time
    assert not torch.equal(first, benv.episode_start(4))
    assert first.shape == (9,) and first[benv.X] == 0 and first[benv.Z] == 0
    assert torch.allclose(first[benv.JOINTS], torch.tensor(benv.START_JOINTS), atol=0.05)


def test_how_episodes_end():
    # Robots: fallen; fallen at the last action; time over; diverged while falling.
    falling_steps = torch.tensor([FALL.fall_steps, FALL.fall_steps, 0, FALL.fall_steps])
    steps = torch.tensor([5, benv.EPISODE_STEPS, benv.EPISODE_STEPS, 10])
    diverged = torch.tensor([False, False, False, True])
    fallen, time_over = benv.how_episodes_end(falling_steps, steps, diverged)
    assert fallen.tolist() == [True, True, False, False]
    assert time_over.tolist() == [False, False, True, False]
    # A fall is counted in actions in a row: back to 0 when the robot catches itself.
    positions, _ = standing(2)
    positions[1, benv.PITCH] = 1.2
    assert benv.count_falling_steps(torch.tensor([2, 2]), positions).tolist() == [0, 3]


def nothing(obs):
    return torch.zeros(1, benv.ACTION_DIM)


def test_the_robot_of_the_window_follows_the_rules_of_the_training():
    model = benv.load_model()
    data = mujoco.MjData(model)
    benv.put_at(model, data, benv.episode_start(0))
    assert (data.qvel == 0).all()
    positions, speeds = benv.act_once(model, data, nothing)
    assert positions.shape == speeds.shape == (1, 9)
    assert not benv.is_falling(positions).any() and not benv.has_diverged(positions, speeds).any()
    tilted = benv.episode_start(0)
    tilted[benv.PITCH] = 1.2
    benv.put_at(model, data, tilted)
    assert benv.is_falling(benv.act_once(model, data, nothing)[0]).all()


def test_a_diverged_simulation_of_the_window_is_seen():
    # Native MuJoCo restarts a diverged simulation by itself: only its warning tells.
    model = benv.load_model()
    data = mujoco.MjData(model)
    benv.put_at(model, data, benv.episode_start(0))
    data.qvel[benv.X] = math.nan
    assert benv.has_diverged(*benv.act_once(model, data, nothing)).all()
    benv.put_at(model, data, benv.episode_start(1))  # a new episode forgets it
    assert not benv.has_diverged(*benv.act_once(model, data, nothing)).any()


@pytest.mark.heavy
def test_the_beginning_of_an_episode_follows_native_mujoco(gpu):
    # Also checks put_at and act_once, used by the window of biped.py.
    env = benv.BipedEnv(1, seed=3)
    model = benv.load_model()
    data = mujoco.MjData(model)
    benv.put_at(model, data, env.positions[0].cpu())
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):  # 0.4 s, feet on the ground
        action = torch.randn(1, 6, generator=generator)
        assert not benv.has_diverged(*benv.act_once(model, data, lambda obs: action)).any()
        final_obs = env.step(action.cuda())[4][0].cpu()
    assert data.ncon > 0
    native = benv.observe(torch.tensor(data.qpos[None]), torch.tensor(data.qvel[None]))[0].float()
    angles = [0, 1, 5, 6, 7, 8, 9, 10]
    assert torch.allclose(final_obs[angles], native[angles], atol=5e-3)


@pytest.mark.heavy
def test_each_robot_can_start_as_the_episode_of_its_seed(gpu):
    seeds = [0, 3, 7]
    env = benv.BipedEnv(3, seed=11)
    for _ in range(30):  # the robots move, and remember their steps
        env.step(torch.randn(3, 6, device="cuda"))
    starts = torch.stack([benv.episode_start(seed) for seed in seeds])
    obs = env.reset_to(starts)
    assert torch.equal(env.positions.cpu(), starts)
    assert torch.equal(obs, benv.observe(env.positions, env.speeds))
    assert all(is_a_start(env, robot) for robot in range(3))
    # Robot 1 moves as episode 3 moves in the window (put_at), within the gap between engines.
    model = benv.load_model()
    data = mujoco.MjData(model)
    benv.put_at(model, data, benv.episode_start(3))
    for _ in range(20):
        action = torch.randn(1, 6)
        benv.act_once(model, data, lambda obs: action)
        final_obs = env.step(action.repeat(3, 1).cuda())[4][1].cpu()
    native = benv.observe(torch.tensor(data.qpos[None]), torch.tensor(data.qvel[None]))[0].float()
    angles = [0, 1, 5, 6, 7, 8, 9, 10]
    assert torch.allclose(final_obs[angles], native[angles], atol=5e-3)


@pytest.mark.heavy
@pytest.mark.parametrize("shape", [(2, 9), (3, 8), (9,)])
def test_starts_of_the_wrong_shape_are_refused(gpu, shape):
    env = benv.BipedEnv(3)
    with pytest.raises(ValueError, match="One start of 9 positions per robot"):
        env.reset_to(torch.zeros(shape))


@pytest.mark.heavy
def test_a_fall_lasts_three_actions_and_ends_only_that_episode(gpu):
    env = benv.BipedEnv(3)
    tilt(env, 1, pitch=1.2)
    before = env.positions[1].clone()
    for number in (1, 2):
        obs, score, failed, *_ = env.step(still(env))
        assert not failed.any()
        assert env.falling_steps.tolist() == [0, number, 0]
        assert score[1] > -1  # no penalty yet
    obs, score, failed, timed_out, final_obs = env.step(still(env))
    assert failed.tolist() == [False, True, False]
    assert not timed_out.any()
    assert -11 < score[1] < -9
    assert score[0] > 0 and score[2] > 0
    # final_obs still shows the fallen robot; obs, the new start.
    assert final_obs[1, 1] > 1
    assert obs[1, 1].abs() < 0.1
    assert is_a_start(env, 1)
    assert not torch.equal(env.positions[1], before)
    assert env.steps.tolist() == [3, 0, 3]


@pytest.mark.heavy
def test_a_robot_that_catches_itself_goes_on(gpu):
    env = benv.BipedEnv(1)
    tilt(env, 0, pitch=0.85, pitch_rate=-5)
    counts = []
    for _ in range(4):
        assert not env.step(still(env))[2].any()
        counts.append(int(env.falling_steps[0]))
    assert counts[0] == 1 and counts[-1] == 0
    # A second fall starts counting from zero.
    tilt(env, 0, pitch=1.2)
    assert [bool(env.step(still(env))[2]) for _ in range(3)] == [False, False, True]


@pytest.mark.heavy
def test_the_time_limit_ends_the_episode_without_penalty(gpu):
    env = benv.BipedEnv(2)
    env.steps[0] = benv.EPISODE_STEPS - 2
    _, _, failed, timed_out, _ = env.step(still(env))
    assert not (failed | timed_out).any()
    obs, score, failed, timed_out, final_obs = env.step(still(env))
    # Not a failure: the learner will still count what robot 0 could have won next.
    assert timed_out.tolist() == [True, False]
    assert not failed.any()
    assert score[0] > 0
    assert not torch.equal(obs[0], final_obs[0]) and torch.equal(obs[1], final_obs[1])
    assert is_a_start(env, 0)


@pytest.mark.heavy
def test_a_fall_at_the_last_action_is_a_fall(gpu):
    env = benv.BipedEnv(2)  # robot 0 falls at its last action, robot 1 only reaches the limit
    env.steps[:] = benv.EPISODE_STEPS - 1
    tilt(env, 0, pitch=1.2)
    env.falling_steps[0] = FALL.fall_steps - 1
    _, score, failed, timed_out, _ = env.step(still(env))
    assert failed.tolist() == [True, False]
    assert timed_out.tolist() == [False, True]
    assert score[0] < -9 and score[1] > 0
    assert env.take_counts() == {"falls": 1, "time_limits": 1, "diverged": 0}


@pytest.mark.heavy
@pytest.mark.parametrize("broken", [math.nan, math.inf])
def test_a_broken_simulation_fails_alone_and_recovers(gpu, broken):
    env = benv.BipedEnv(3)
    env.speeds[1, benv.X] = broken
    obs, score, failed, _, final_obs = env.step(still(env))
    assert failed.tolist() == [False, True, False]
    assert score[1] == -FALL.fall_penalty
    assert (final_obs[1] == 0).all()
    assert is_a_start(env, 1)
    assert env.take_counts() == {"falls": 0, "time_limits": 0, "diverged": 1}
    for _ in range(20):
        obs, score, failed, _, final_obs = env.step(still(env))
        assert all(torch.isfinite(x).all() for x in (obs, score, final_obs))
        assert not failed.any()
    assert env.take_counts() == {"falls": 0, "time_limits": 0, "diverged": 0}


@pytest.mark.heavy
def test_a_restarted_biped_remembers_nothing(gpu):
    import warp as wp

    # 64 robots move at random for 2 seconds, then half of them start again.
    env, new = benv.BipedEnv(64), benv.BipedEnv(64)
    generator = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(100):
        env.step(torch.randn(64, 6, device="cuda", generator=generator))
    remembered = wp.to_torch(env.data.qacc_warmstart)
    old, positions = remembered.clone(), env.positions.clone()
    ended = torch.arange(64, device="cuda") < 32
    env._restart(ended)
    assert (remembered[ended] == 0).all() and (old[ended] != 0).any()
    assert torch.equal(remembered[~ended], old[~ended]) and torch.equal(env.positions[~ended], positions[~ended])
    # From the same posture, they move like robots simulated for the first time.
    new.positions.copy_(env.positions)
    for _ in range(10):
        action = torch.randn(64, 6, device="cuda", generator=generator)
        env.step(action)
        new.step(action)
    assert torch.allclose(env.positions[ended], new.positions[ended], atol=1e-3)


@pytest.mark.heavy
def test_the_seed_decides_the_starts(gpu):
    first, same, other = benv.BipedEnv(8, seed=1), benv.BipedEnv(8, seed=1), benv.BipedEnv(8, seed=2)
    assert torch.equal(first.positions, same.positions)
    assert not torch.equal(first.positions, other.positions)
    # A new start is never the previous one.
    before = first.positions.clone()
    first.reset()
    assert not torch.equal(first.positions, before)


@pytest.mark.heavy
def test_the_physics_of_the_gpu_is_symmetric(gpu):
    env = benv.BipedEnv(2)
    start = benv.episode_start(3)
    env.reset_to(torch.stack([start, benv.mirrored(start[None])[0]]).cuda())
    generator = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(25):  # 0.5 s, short enough that no robot falls and starts again
        action = 0.5 * torch.randn(1, 6, generator=generator, device="cuda")
        env.step(torch.cat([action, benv.mirror_action(action)]))
    assert (env.steps == 25).all()
    gap = (env.positions[0] - benv.mirrored(env.positions[1:])[0]).abs().max().item()
    assert gap < 1e-3
