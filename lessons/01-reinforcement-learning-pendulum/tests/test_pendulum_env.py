"""Tests of pendulum_env.py: the rules of the exercise and the batch on the GPU.

Quick tests run in seconds. Tests marked "heavy" run MuJoCo Warp on the GPU;
run them with: python -m pytest -m heavy
"""

import math

import mujoco
import numpy as np
import pytest
import torch

import pendulum_env as penv

PI = math.pi


def tensor(*values):
    return torch.tensor(values, dtype=torch.float32)


# --- The rules (quick) ---


def test_model_matches_the_constants():
    model = penv.load_model()
    assert (model.nq, model.nv, model.nu) == (1, 1, penv.ACTION_DIM)
    assert model.actuator("motor").ctrlrange.tolist() == [-penv.MAX_TORQUE, penv.MAX_TORQUE]
    assert model.opt.timestep * penv.PHYSICS_STEPS * penv.EPISODE_STEPS == pytest.approx(10)  # seconds


def test_distance_from_top_ignores_full_turns():
    angles = tensor(PI, -PI, 3 * PI, PI + 0.1, PI - 0.1, -PI + 0.1, 5 * PI - 0.1)
    expected = tensor(0, 0, 0, 0.1, -0.1, 0.1, -0.1)
    assert torch.allclose(penv.distance_from_top(angles), expected, atol=1e-5)
    assert penv.distance_from_top(tensor(0.0)).abs().item() == pytest.approx(PI)


def test_observation_values():
    # Hanging, horizontal, upright; the last one is the second, one full turn later.
    obs = penv.observe(tensor(0, PI / 2, PI, PI / 2 + 2 * PI), tensor(0, 8, -4, 8))
    expected = torch.tensor([[0, 1, 0], [1, 0, 1], [0, -1, -0.5], [1, 0, 1]])
    assert obs.shape == (4, penv.OBS_DIM)
    assert torch.allclose(obs, expected, atol=1e-5)


def test_torque_stays_within_the_motor():
    torque = penv.torque_of(tensor(-100, 0, 0.5, 100))
    assert torch.allclose(torque, tensor(-2, 0, 2 * math.tanh(0.5), 2))


def test_reward_values():
    # Hanging 0, horizontal 0.5, upright 1, upright one turn later 1.
    still = penv.reward(tensor(0, PI / 2, PI, 3 * PI), torch.zeros(4), torch.zeros(4))
    assert torch.allclose(still, tensor(0, 0.5, 1, 1), atol=1e-6)
    # Upright, the costs of a speed of 3 rad/s and of a torque of 2 N·m.
    moving = penv.reward(tensor(PI, PI), tensor(3, 0), tensor(0, -2))
    assert torch.allclose(moving, tensor(1 - penv.SPEED_COST * 9, 1 - penv.TORQUE_COST * 4))


@pytest.mark.parametrize("start, middle, angle_spread, speed_spread",
                         [("hanging", 0, 0.2, 0), ("upright", PI, 0.1, 0), ("anywhere", 0, PI, 1)])
def test_starts_fill_their_range(start, middle, angle_spread, speed_spread):
    angles, speeds = penv.draw_starts(start, 10_000, torch.Generator().manual_seed(0))
    for values, spread in ((angles - middle, angle_spread), (speeds, speed_spread)):
        assert values.abs().max() <= spread + 1e-6
        # On 10 000 draws, both sides of the range are reached.
        assert values.max() >= 0.99 * spread and values.min() <= -0.99 * spread


def test_an_episode_start_depends_only_on_its_seed():
    assert penv.episode_start("hanging", 3) == penv.episode_start("hanging", 3)
    assert len({penv.episode_start("hanging", seed) for seed in range(100)}) == 100


def test_unknown_start_gives_a_clear_message():
    with pytest.raises(ValueError, match="Unknown start 'sideways': choose one of hanging, upright, anywhere"):
        penv.episode_start("sideways", 0)


def test_missing_model_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="Model file not found"):
        penv.load_model(tmp_path / "missing.xml")


def test_no_gpu_gives_a_clear_message(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="does not see any CUDA GPU"):
        penv.start_gpu()


# --- The batch on the GPU (heavy) ---


@pytest.fixture(scope="module")
def gpu():
    penv.start_gpu()


def random_actions(steps, num_envs):
    generator = torch.Generator(device="cuda").manual_seed(1)
    return 2 * torch.randn(steps, num_envs, 1, device="cuda", generator=generator)


@pytest.mark.heavy
def test_at_least_one_pendulum_is_needed(gpu):
    with pytest.raises(ValueError, match="At least one pendulum"):
        penv.PendulumEnv(0)


@pytest.mark.heavy
def test_pytorch_shares_the_memory_of_the_simulation(gpu):
    env = penv.PendulumEnv(4)
    for view, array in ((env.angle, env.data.qpos), (env.speed, env.data.qvel), (env.motor, env.data.ctrl)):
        assert view.data_ptr() == array.ptr


@pytest.mark.heavy
def test_the_graph_gives_the_same_states_as_the_plain_steps(gpu):
    states = []
    for use_graph in (True, False):
        env = penv.PendulumEnv(64, seed=5, use_graph=use_graph)
        env.reset_to(torch.linspace(-3, 3, 64), torch.zeros(64))
        for action in random_actions(100, 64):
            env.step(action)
        states.append(torch.stack([env.angle, env.speed]).clone())
    assert torch.allclose(*states, atol=1e-5)


@pytest.mark.heavy
def test_a_step_follows_native_mujoco(gpu):
    # The same start and the same orders in native MuJoCo, for 2 s.
    env = penv.PendulumEnv(2)
    obs = env.reset_to([0.1, 2.0], [0.0, -1.0])
    actions = random_actions(100, 2)
    angles = []
    for action in actions:
        obs, score, *_ = env.step(action)
        angles.append(env.angle.clone())
    model = penv.load_model()
    for i, (angle, speed) in enumerate(((0.1, 0.0), (2.0, -1.0))):
        data = mujoco.MjData(model)
        data.qpos[0], data.qvel[0] = angle, speed
        native = []
        for action in actions[:, i].cpu():
            data.ctrl[0] = penv.torque_of(action).item()
            mujoco.mj_step(model, data, penv.PHYSICS_STEPS)
            native.append(data.qpos[0])
        assert torch.stack(angles)[:, i].cpu().numpy() == pytest.approx(np.array(native), abs=1e-3)
        # The observation and the reward of the last step describe the same state.
        state = tensor(data.qpos[0]), tensor(data.qvel[0])
        assert torch.allclose(obs[i].cpu(), penv.observe(*state)[0], atol=1e-2)
        assert score[i].item() == pytest.approx(penv.reward(*state, tensor(data.ctrl[0])).item(), abs=1e-2)


@pytest.mark.heavy
def test_an_episode_lasts_exactly_its_number_of_actions(gpu):
    env = penv.PendulumEnv(3, start="hanging")
    first = env.reset_to([0.1, 2.0, 3.0], [0, 0, 0])
    assert torch.allclose(first.cpu(), penv.observe(tensor(0.1, 2.0, 3.0), torch.zeros(3)))
    action = torch.full((3, 1), 0.3, device="cuda")
    for _ in range(penv.EPISODE_STEPS - 1):
        obs, _, failed, timed_out, final_obs = env.step(action)
        assert not failed.any() and not timed_out.any()
        assert torch.equal(obs, final_obs)
    obs, _, failed, timed_out, final_obs = env.step(action)
    assert timed_out.all() and not failed.any()
    assert env.steps.tolist() == [0, 0, 0]
    # The new episodes hang at rest; final_obs still shows the old ones, which
    # were moving: the 2nd and 3rd started high, almost without friction.
    assert (obs[:, 1] > math.cos(0.2) - 1e-6).all() and (obs[:, 2] == 0).all()
    assert (final_obs[1:, 2].abs() > 1e-3).all()


@pytest.mark.heavy
def test_only_the_finished_episodes_start_again(gpu):
    env, twin = (penv.PendulumEnv(4, start="hanging") for _ in range(2))
    for e in (env, twin):
        e.reset_to([1.0, 1.5, 2.0, 2.5], [0, 0, 0, 0])
    env.steps[1] = penv.EPISODE_STEPS - 1  # its episode ends at the next action
    action = torch.zeros(4, 1, device="cuda")
    obs, _, _, timed_out, final_obs = env.step(action)
    expected, *_ = twin.step(action)
    assert timed_out.tolist() == [False, True, False, False]
    assert torch.allclose(final_obs, expected)  # before the new start: same movement as its twin
    others = [0, 2, 3]
    assert torch.allclose(obs[others], expected[others])
    assert obs[1, 1] > math.cos(0.2) - 1e-6  # hanging again
    assert env.steps.tolist() == [1, 0, 1, 1]
    # And the others keep moving as if nothing had happened.
    assert torch.allclose(env.step(action)[0][others], twin.step(action)[0][others], atol=1e-6)


@pytest.mark.heavy
def test_returned_tensors_do_not_change_at_the_next_step(gpu):
    env = penv.PendulumEnv(8)
    results = env.step(torch.ones(8, 1, device="cuda"))
    copies = [r.clone() for r in results]
    env.step(-torch.ones(8, 1, device="cuda"))
    assert all(torch.equal(r, c) for r, c in zip(results, copies))


@pytest.mark.heavy
def test_a_broken_simulation_fails_alone_and_recovers(gpu):
    env = penv.PendulumEnv(4, start="hanging")
    env.speed[2] = math.nan
    action = torch.zeros(4, 1, device="cuda")
    obs, score, failed, timed_out, final_obs = env.step(action)
    assert failed.tolist() == [False, False, True, False]
    assert not timed_out.any()
    for result in (obs, score, final_obs):
        assert torch.isfinite(result).all()
    # Even on the last action of the episode, a failure is not a time limit.
    env.speed[1] = math.nan
    env.steps[1] = penv.EPISODE_STEPS - 1
    _, _, failed, timed_out, _ = env.step(action)
    assert failed.tolist() == [False, True, False, False]
    assert not timed_out.any()
    for _ in range(50):
        obs, score, failed, *_ = env.step(action)
        assert not failed.any() and torch.isfinite(obs).all()


@pytest.mark.heavy
def test_first_ends_are_spread_only_when_asked(gpu):
    assert penv.PendulumEnv(1000).steps.eq(0).all()
    steps = penv.PendulumEnv(1000, spread_ends=True).steps
    assert 0 <= steps.min() < 50 and 450 < steps.max() < penv.EPISODE_STEPS


@pytest.mark.heavy
def test_the_seed_decides_the_starts(gpu):
    first, same, other = (penv.PendulumEnv(16, seed=s).angle.clone() for s in (1, 1, 2))
    assert torch.equal(first, same)
    assert not torch.equal(first, other)
