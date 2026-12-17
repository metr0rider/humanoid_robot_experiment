"""Tests of evaluate.py: the measure of success, on movements made up for that."""

import math

import mujoco
import pytest
import torch

import evaluate
import pendulum_env as penv
import ppo
from pendulum import REFERENCE

LAST = penv.EPISODE_STEPS  # 500 actions, 10 s


def movement(*changes):
    """Angle from the vertical after each action: far at first, then new values at given actions."""
    distances = torch.full((LAST,), 3.0)
    for action, value in changes:  # actions are counted from 1, as in the episode
        distances[action - 1:] = value
    return distances


def since(*movements):
    return evaluate.upright_since(torch.stack(movements, dim=1))


def test_upright_since():
    found = since(
        movement((1, 0.0)),  # upright all along
        movement((200, 0.1)),  # from the 200th action: 4 s
        movement((200, -0.19)),  # leaning the other way
        movement((100, 0.0), (150, 0.5), (250, 0.0)),  # up, down, up again: only the last time counts
        movement((LAST, 0.0)),  # at the very last moment
    )
    assert torch.allclose(found, torch.tensor([0, 4.0, 4.0, 5.0, 10.0]))


def test_not_upright_at_the_end_is_never_a_success():
    found = since(
        movement(),  # never
        movement((1, 0.0), (LAST, 0.2)),  # falls at the last action (0.2 rad is already too far)
        movement((200, 0.21)),  # almost upright
        movement((1, math.pi)),  # hanging
        movement((1, 0.0), (300, math.nan)),  # a simulation that broke
        movement((1, -0.5)),  # leaning the other way, where the angle is negative
    )
    assert found.isinf().all()


def test_the_limit_is_6_seconds_for_the_swing_up_and_0_for_the_easy_case():
    limit = evaluate.TIME_TO_GET_UP["hanging"]
    just_in_time, too_late = since(movement((300, 0.0)), movement((301, 0.0)))  # 6.00 s, 6.02 s
    assert just_in_time <= limit < too_late
    all_along, one_slip = since(movement((1, 0.0)), movement((2, 0.0)))
    assert all_along <= evaluate.TIME_TO_GET_UP["upright"] < one_slip


@pytest.mark.parametrize("first, others, verdict", [
    (10, 95, "Goal (10/10 and at least 95/100): reached"),
    (9, 100, "not reached"),
    (10, 94, "not reached"),
])
def test_the_goal(monkeypatch, capsys, first, others, verdict):
    monkeypatch.setattr(penv, "start_gpu", lambda: "")
    monkeypatch.setattr(evaluate, "choose_policy", lambda args, device: None)

    def play(act, start, seeds):
        good = first if len(seeds) == 10 else others
        # The failures are upright at the end, but one action too late (6.02 s).
        columns = [movement((300, 0.0))] * good + [movement((301, 0.0))] * (len(seeds) - good)
        return torch.stack(columns, 1), torch.zeros(LAST, len(seeds))

    monkeypatch.setattr(evaluate, "play", play)
    monkeypatch.setattr("sys.argv", ["evaluate.py"])
    evaluate.main()
    assert verdict in capsys.readouterr().out


def test_native_mujoco_follows_the_episode_of_each_seed():
    torque = penv.torque_of(torch.tensor(0.2))
    distances, rewards = evaluate.play_native(lambda obs: torch.full((1, 1), 0.2), "upright", range(5, 7))
    assert distances.shape == rewards.shape == (penv.EPISODE_STEPS, 2)
    for i, seed in enumerate((5, 6)):
        model = penv.load_model()
        data = mujoco.MjData(model)
        data.qpos[0], data.qvel[0] = penv.episode_start("upright", seed)
        data.ctrl[0] = torque
        for step in range(50):
            mujoco.mj_step(model, data, penv.PHYSICS_STEPS)
            angle, speed = torch.tensor(data.qpos[0]), torch.tensor(data.qvel[0])
            assert distances[step, i].item() == pytest.approx(penv.distance_from_top(angle).item(), abs=1e-4)
            assert rewards[step, i].item() == pytest.approx(penv.reward(angle, speed, torque).item(), abs=1e-4)


def test_the_weights_of_the_lesson_succeed_in_native_mujoco():
    # What the window and the GIF show. The ten episodes of the protocol.
    policy = ppo.load_policy(REFERENCE, penv.OBS_DIM, penv.ACTION_DIM)
    assert evaluate.measure(policy.best_action, "hanging", evaluate.FIRST_SEEDS, details=False, native=True) == 10


# --- On the GPU (heavy) ---


@pytest.fixture(scope="module")
def gpu():
    penv.start_gpu()


@pytest.mark.heavy
def test_an_evaluation_follows_the_episode_of_each_seed(gpu):
    seen = []

    def act(obs):
        seen.append(obs.clone())
        return torch.full((len(obs), 1), 0.2, device="cuda")

    distances, rewards = evaluate.play(act, "hanging", range(5, 8))
    assert distances.shape == rewards.shape == (penv.EPISODE_STEPS, 3)
    starts = [penv.episode_start("hanging", seed) for seed in (5, 6, 7)]
    expected = penv.observe(*(torch.tensor(column) for column in zip(*starts)))
    assert torch.allclose(seen[0].cpu(), expected)
    # The distance after one action is the one the policy sees before the next.
    angle = torch.atan2(seen[1][:, 0], seen[1][:, 1])
    assert torch.allclose(distances[0], penv.distance_from_top(angle))
    # The last angle follows the one before: not the start of a new episode.
    assert ((distances[-1] - distances[-2] + math.pi) % (2 * math.pi) - math.pi).abs().max() < 0.2


@pytest.mark.heavy
@pytest.mark.parametrize("start", ["hanging", "upright"])
def test_no_success_without_learning(gpu, start):
    torch.manual_seed(0)
    untrained = ppo.Policy(penv.OBS_DIM, penv.ACTION_DIM).to("cuda").best_action
    for act in (untrained, lambda obs: torch.zeros(len(obs), 1, device="cuda")):
        assert evaluate.measure(act, start, range(10), details=False) == 0


@pytest.mark.heavy
def test_the_weights_of_the_lesson_reach_the_goal(gpu):
    policy = ppo.load_policy(REFERENCE, penv.OBS_DIM, penv.ACTION_DIM).to("cuda")
    first = evaluate.measure(policy.best_action, "hanging", evaluate.FIRST_SEEDS, details=False)
    others = evaluate.measure(policy.best_action, "hanging", evaluate.OTHER_SEEDS, details=False)
    assert first >= evaluate.NEEDED_FIRST and others >= evaluate.NEEDED_OTHERS


@pytest.mark.heavy
def test_a_short_training_makes_progress(gpu):
    # A quarter of the real training, about 30 s: the mean reward goes from 0.29
    # to more than 0.6 (measured with seeds 1 to 3). No "nan": it would stop.
    log = []
    env = penv.PendulumEnv(1024, start="anywhere", seed=1, spread_ends=True)
    ppo.train(env, ppo.Settings(), total_steps=5_000_000, seed=1, report=log.append)
    assert log[0]["mean_reward"] < 0.35
    assert log[-1]["mean_reward"] > 0.5
    assert not any(line["failed"] for line in log)
