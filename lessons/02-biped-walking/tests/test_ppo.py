"""Tests of ppo.py, against values computed by hand. They need no GPU."""

import math
import zipfile

import numpy as np
import pytest
import torch

import ppo


def tensor(*values):
    return torch.tensor(values, dtype=torch.float32)


def no(*shape):
    return torch.zeros(*shape, dtype=torch.bool)


# --- Networks ---


def test_log_probability_is_the_one_of_the_bell_curve():
    # At the mean of a curve of spread 1: 1 / sqrt(2 pi). One spread away: times exp(-1/2).
    mean, log_std = torch.zeros(2, 1), torch.zeros(1)
    found = ppo.log_probability(torch.tensor([[0.0], [1.0]]), mean, log_std)
    assert torch.allclose(found, tensor(-0.5 * math.log(2 * math.pi), -0.5 * math.log(2 * math.pi) - 0.5))
    # Two motors, other means and spreads: the same as the function of PyTorch.
    action, mean, log_std = torch.randn(5, 2), torch.randn(5, 2), tensor(-0.5, 0.3)
    expected = torch.distributions.Normal(mean, log_std.exp()).log_prob(action).sum(-1)
    assert torch.allclose(ppo.log_probability(action, mean, log_std), expected, atol=1e-5)


def test_noisy_actions_spread_around_the_best_one():
    torch.manual_seed(0)
    policy = ppo.Policy(3, 2)
    obs = torch.randn(1, 3).expand(20_000, 3)
    actions, log_probs = policy.noisy_action(obs)
    best = policy.best_action(obs)
    assert torch.allclose(actions.mean(0), best[0], atol=0.03)
    assert torch.allclose(actions.std(0), torch.full((2,), math.exp(-0.5)), atol=0.03)
    assert torch.allclose(log_probs, ppo.log_probability(actions, best, policy.log_std))


# --- Advantages, computed by hand with gamma = 0.5 and lambda = 0.5 ---
#
# Rewards 1, 2, 3. The critic expects 4, 6, 8 before the actions, and 6, 8, 10
# after them. Surprises without any end:
#   1 + 0.5 x 6 - 4 = 0      2 + 0.5 x 8 - 6 = 0      3 + 0.5 x 10 - 8 = 0
# Zero everywhere would hide mistakes, so the rewards below are 1, 3, 5:
#   1 + 3 - 4 = 0            3 + 4 - 6 = 1            5 + 5 - 8 = 2
# Each following surprise counts gamma x lambda = 0.25.

REWARDS, VALUES, NEXT_VALUES = tensor(1, 3, 5), tensor(4, 6, 8), tensor(6, 8, 10)


def advantages(failed=(0, 0, 0), timed_out=(0, 0, 0), next_values=NEXT_VALUES):
    columns = [x[:, None] for x in (REWARDS, VALUES, next_values, tensor(*failed).bool(), tensor(*timed_out).bool())]
    return ppo.compute_advantages(*columns, gamma=0.5, gae_lambda=0.5)[:, 0]


def test_advantages_without_any_end():
    # 2;  1 + 0.25 x 2 = 1.5;  0 + 0.25 x 1.5 = 0.375
    assert torch.allclose(advantages(), tensor(0.375, 1.5, 2))


def test_advantages_with_a_failure():
    # Failure at the 2nd step: nothing comes next, 3 + 0 - 6 = -3, and the 3rd
    # step is another episode.  0 + 0.25 x (-3) = -0.75
    assert torch.allclose(advantages(failed=(0, 1, 0)), tensor(-0.75, -3, 2))


def test_advantages_at_the_time_limit():
    # The time is over at the 2nd step: the value of what comes next is kept,
    # 3 + 4 - 6 = 1, but not the surprise of the 3rd step.  0 + 0.25 x 1 = 0.25
    assert torch.allclose(advantages(timed_out=(0, 1, 0)), tensor(0.25, 1, 2))


def test_advantages_after_a_failure_ignore_a_broken_value():
    broken = tensor(6, math.nan, 10)
    assert torch.allclose(advantages(failed=(0, 1, 0), next_values=broken), tensor(-0.75, -3, 2))


def test_advantages_of_each_simulation_are_separate():
    # The four cases above side by side, in one batch.
    many = [x[:, None].expand(3, 3) for x in (REWARDS, VALUES, NEXT_VALUES)]
    failed, timed_out = no(3, 3), no(3, 3)
    failed[1, 1] = True
    timed_out[1, 2] = True
    found = ppo.compute_advantages(*many, failed, timed_out, gamma=0.5, gae_lambda=0.5)
    assert torch.allclose(found, torch.tensor([[0.375, -0.75, 0.25], [1.5, -3, 1], [2, 2, 2]]))


# --- Losses ---


def test_actor_loss_values():
    old = tensor(0, 0, 0, 0)
    new = tensor(1.5, 1.5, 0.5, 0.5).log()
    good_or_bad = tensor(1, -1, 1, -1)
    # 1. good, 1.5 times more likely: stopped at 1.2          ->  1.2
    # 2. bad, 1.5 times more likely: counts fully             -> -1.5
    # 3. good, half as likely: counts fully                   ->  0.5
    # 4. bad, half as likely: stopped at 0.8                  -> -0.8
    # Mean: -0.6 / 4 = -0.15, and the loss is its opposite.
    assert ppo.actor_loss(new, old, good_or_bad, clip=0.2).item() == pytest.approx(0.15)
    # Within 20 %, nothing is stopped: (1.1 - 0.9) / 2 = 0.1.
    assert ppo.actor_loss(tensor(1.1, 0.9).log(), tensor(0, 0), tensor(1, -1), clip=0.2).item() == pytest.approx(-0.1)


def test_a_stopped_action_no_longer_changes_the_policy():
    new = tensor(1.5, 1.1).log().requires_grad_()
    ppo.actor_loss(new, tensor(0, 0), tensor(1, 1), clip=0.2).backward()
    assert new.grad[0] == 0 and new.grad[1] < 0


def test_policy_change_values():
    same = tensor(-1, -2)
    assert ppo.policy_change(same, same).item() == 0
    # Twice as likely, then half as likely: 2 - 1 - ln 2 and 0.5 - 1 + ln 2. Mean: 0.25.
    assert ppo.policy_change(tensor(2, 0.5).log(), tensor(0, 0)).item() == pytest.approx(0.25)


def test_a_policy_that_moved_too_far_stops_changing():
    torch.manual_seed(0)
    used = []
    for learning_rate in (1e-6, 0.1):  # almost no change, then large jumps
        policy = ppo.Policy(1, 1)
        data, _ = ppo.collect(CountingEnv(), policy, torch.zeros(2, 1), steps=8)
        optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
        used.append(ppo.update(policy, optimizer, data, ppo.Settings(batches=2))["batches_used"])
    assert used[0] == 1
    assert 0 < used[1] < 0.5


@pytest.mark.parametrize("advantage, more_likely", [(1.0, True), (-1.0, False)])
def test_learning_makes_good_actions_more_likely(advantage, more_likely):
    torch.manual_seed(0)
    policy = ppo.Policy(3, 1)
    obs, action = torch.randn(1, 3), torch.tensor([[0.8]])
    before = ppo.log_probability(action, policy.actor(obs), policy.log_std)
    ppo.actor_loss(before, before.detach(), tensor(advantage), clip=0.2).backward()
    with torch.no_grad():
        for weights in policy.parameters():
            if weights.grad is not None:  # the critic plays no part here
                weights -= 0.01 * weights.grad
    after = ppo.log_probability(action, policy.actor(obs), policy.log_std)
    assert (after > before).item() == more_likely


def test_critic_loss_value():
    assert ppo.critic_loss(tensor(1, 2), tensor(3, 2)).item() == 2  # (2² + 0²) / 2


# --- Collection and update ---


class CountingEnv:
    """A fake environment whose observations are easy to recognise.

    The observation is the number of actions since the beginning. An episode
    lasts 3 actions; final_obs is 100 more, to tell it from the next observation.
    """

    num_envs, obs_dim, action_dim = 2, 1, 1

    def __init__(self):
        self.count = 0

    def reset(self):
        return torch.zeros(2, 1)

    def step(self, action):
        self.count += 1
        over = torch.full((2,), self.count % 3 == 0)
        obs = torch.full((2, 1), float(self.count))
        return obs, tensor(self.count, -self.count), no(2), over, torch.where(over[:, None], obs + 100, obs)


def test_collection_keeps_each_step_in_order():
    torch.manual_seed(0)
    policy = ppo.Policy(1, 1)
    data, obs = ppo.collect(CountingEnv(), policy, torch.zeros(2, 1), steps=4)
    assert data.obs[:, 0, 0].tolist() == [0, 1, 2, 3]  # seen before each action
    assert data.rewards.tolist() == [[1, -1], [2, -2], [3, -3], [4, -4]]
    assert data.timed_out[:, 0].tolist() == [False, False, True, False]
    assert data.final_obs[:, 0, 0].tolist() == [1, 2, 103, 4]  # before the new start
    assert obs.tolist() == [[4], [4]]  # the next collection goes on from here
    assert torch.allclose(data.log_probs, ppo.log_probability(data.actions, policy.actor(data.obs), policy.log_std))


def test_update_values_the_end_of_the_episode_not_the_next_one(monkeypatch):
    # compute_advantages must receive the value of final_obs (103), not of the
    # observation of the new episode (3).
    torch.manual_seed(0)
    policy = ppo.Policy(1, 1)
    data, _ = ppo.collect(CountingEnv(), policy, torch.zeros(2, 1), steps=4)
    expected = policy.value(tensor(1, 2, 103, 4)[:, None]).detach()
    received, compute = [], ppo.compute_advantages

    def spy(rewards, values, next_values, *others):
        received.append(next_values)
        return compute(rewards, values, next_values, *others)

    monkeypatch.setattr(ppo, "compute_advantages", spy)
    ppo.update(policy, torch.optim.Adam(policy.parameters()), data, ppo.Settings(batches=2))
    assert torch.allclose(received[0][:, 0], expected)


class TargetEnv:
    """The simplest exercise: the action must be equal to the observation, 1 or -1."""

    num_envs, obs_dim, action_dim = 64, 1, 1

    def reset(self):
        self.obs = torch.randint(0, 2, (64, 1)) * 2.0 - 1
        return self.obs

    def step(self, action):
        reward = -((action - self.obs)[:, 0] ** 2)
        old = self.obs
        return self.reset(), reward, torch.ones(64, dtype=torch.bool), no(64), old


@pytest.fixture
def one_thread():
    """These networks are so small that sharing the work between processor cores slows it down."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.heavy
def test_training_solves_a_simple_exercise_and_does_not_collapse(one_thread):
    # Without the limit max_change, this very training solves the exercise,
    # then loses it again and again once the noise is small.
    log, updates = [], 80
    settings = ppo.Settings(steps_per_collection=16, learning_rate=1e-3)
    policy = ppo.train(TargetEnv(), settings, total_steps=updates * 64 * 16, seed=0, report=log.append)
    answers = policy.best_action(torch.tensor([[1.0], [-1.0]]))[:, 0]
    assert torch.allclose(answers, tensor(1, -1), atol=0.05)
    assert log[0]["mean_reward"] < -0.8
    assert min(line["mean_reward"] for line in log[50:]) > -0.1
    assert [line["update"] for line in log] == list(range(1, updates + 1))
    assert log[-1]["steps"] == updates * 64 * 16


class SteadyEnv:
    """Every action is worth 1 point, and the time is over at each step."""

    num_envs, obs_dim, action_dim = 8, 1, 1

    def reset(self):
        return torch.ones(8, 1)

    def step(self, action):
        return self.reset(), torch.ones(8), no(8), torch.ones(8, dtype=torch.bool), self.reset()


@pytest.mark.heavy
def test_the_critic_learns_the_score_still_to_come(one_thread):
    # 1 point per step for ever, each step counting half of the one before:
    # 1 + 0.5 + 0.25 + ... = 2. It would be 1 if the end of the time was a failure.
    # With rewards 4 times smaller, the critic learns 0.5.
    settings = ppo.Settings(gamma=0.5, reward_scale=0.25, learning_rate=3e-3)
    policy = ppo.train(SteadyEnv(), settings, total_steps=30 * 8 * 64, seed=0, report=lambda line: None)
    assert policy.value(torch.ones(1, 1)).item() == pytest.approx(0.5, abs=0.02)


def test_a_function_can_see_the_policy_after_each_update(one_thread):
    seen = []
    policy = ppo.train(CountingEnv(), ppo.Settings(steps_per_collection=8, batches=2), total_steps=3 * 2 * 8, seed=0,
                       report=lambda line: None,
                       after_update=lambda number, now: seen.append((number, now.log_std.detach().clone())))
    assert [number for number, _ in seen] == [1, 2, 3]
    assert torch.equal(seen[-1][1], policy.log_std) and not torch.equal(seen[0][1], policy.log_std)


def test_an_extra_loss_worth_nothing_changes_nothing(one_thread):
    settings = ppo.Settings(steps_per_collection=8, batches=2)
    plain = ppo.train(CountingEnv(), settings, total_steps=3 * 2 * 8, seed=0, report=lambda line: None)
    zero = ppo.train(CountingEnv(), settings, total_steps=3 * 2 * 8, seed=0, report=lambda line: None,
                     extra_loss=lambda policy, obs: 0.0 * policy.actor(obs).sum())
    for name, array in ppo.to_arrays(plain).items():
        assert np.array_equal(array, ppo.to_arrays(zero)[name]), name


def test_the_extra_loss_is_added_once_per_batch_used(one_thread):
    sizes = []

    def spy(policy, obs):
        sizes.append(len(obs))
        return 0.0 * policy.actor(obs).sum()

    settings = ppo.Settings(steps_per_collection=8, epochs=3, batches=2, max_change=math.inf)
    ppo.train(CountingEnv(), settings, total_steps=4 * 2 * 8, seed=0, report=lambda line: None, extra_loss=spy)
    assert sizes == [8] * (4 * 3 * 2)  # 4 updates, 3 epochs, 2 batches of the 16 actions of a collection

    sizes.clear()
    settings = ppo.Settings(steps_per_collection=8, epochs=3, batches=2, max_change=1e-12)  # every batch but the first skipped
    ppo.train(CountingEnv(), settings, total_steps=4 * 2 * 8, seed=0, report=lambda line: None, extra_loss=spy)
    assert len(sizes) == 4


def test_an_extra_loss_changes_what_the_policy_learns(one_thread):
    settings = ppo.Settings(steps_per_collection=8, batches=2, learning_rate=1e-2)
    obs = torch.tensor([[1.0], [2.0]])
    plain = ppo.train(CountingEnv(), settings, total_steps=10 * 2 * 8, seed=0, report=lambda line: None)
    pulled = ppo.train(CountingEnv(), settings, total_steps=10 * 2 * 8, seed=0, report=lambda line: None,
                       extra_loss=lambda policy, batch: 10 * ((policy.actor(batch) - 3) ** 2).mean())
    gap_plain = (plain.best_action(obs) - 3).abs().mean()
    gap_pulled = (pulled.best_action(obs) - 3).abs().mean()
    assert gap_pulled < gap_plain / 2  # the actions went toward the 3 the extra loss asks for


def test_the_actor_receives_advantages_of_mean_0_and_spread_1(monkeypatch):
    torch.manual_seed(0)
    policy = ppo.Policy(1, 1)
    data, _ = ppo.collect(CountingEnv(), policy, torch.zeros(2, 1), steps=32)
    received, compute = [], ppo.actor_loss

    def spy(new, old, advantages, clip):
        received.append(advantages)
        return compute(new, old, advantages, clip)

    monkeypatch.setattr(ppo, "actor_loss", spy)
    ppo.update(policy, torch.optim.Adam(policy.parameters()), data, ppo.Settings(epochs=1, batches=1))
    assert received[0].mean().item() == pytest.approx(0, abs=1e-5)
    assert received[0].std().item() == pytest.approx(1, abs=1e-3)


def test_the_update_uses_gamma_and_lambda(monkeypatch):
    torch.manual_seed(0)
    policy = ppo.Policy(1, 1)
    data, _ = ppo.collect(CountingEnv(), policy, torch.zeros(2, 1), steps=8)
    received, compute = [], ppo.compute_advantages

    def spy(*arguments):
        received.append(arguments[-2:])
        return compute(*arguments)

    monkeypatch.setattr(ppo, "compute_advantages", spy)
    ppo.update(policy, torch.optim.Adam(policy.parameters()), data, ppo.Settings(gamma=0.7, gae_lambda=0.3))
    assert received == [(0.7, 0.3)]


def test_the_weights_of_the_critic_and_of_the_entropy_in_the_loss():
    # The gradients of a single batch, with different weights in the loss.
    torch.manual_seed(0)
    start = ppo.Policy(1, 1)
    data, _ = ppo.collect(CountingEnv(), start, torch.zeros(2, 1), steps=8)

    def gradients(**weights):
        policy = ppo.Policy(1, 1)
        policy.load_state_dict(start.state_dict())
        ppo.update(policy, torch.optim.SGD(policy.parameters(), lr=1e-6), data,
                   ppo.Settings(epochs=1, batches=1, **weights))
        return policy.critic[0].weight.grad, policy.log_std.grad

    critic, noise = gradients(value_weight=0.5, entropy_weight=0)
    critic_twice, noise_same = gradients(value_weight=1.0, entropy_weight=0)
    assert critic.abs().max() > 0
    assert torch.allclose(critic_twice, 2 * critic)
    assert torch.allclose(noise_same, noise)
    # The bonus pushes the noise up: the loss goes down when log_std grows.
    _, noise_bonus = gradients(value_weight=0.5, entropy_weight=0.1)
    assert torch.allclose(noise_bonus, noise - 0.1)


def test_the_seed_decides_the_training():
    def weights(seed):
        policy = ppo.train(TargetEnv(), ppo.Settings(), total_steps=1, seed=seed, report=lambda line: None)
        return policy.actor[0].weight

    assert torch.equal(weights(1), weights(1))
    assert not torch.equal(weights(1), weights(2))


def test_a_nan_stops_the_training():
    class BrokenEnv(TargetEnv):
        def step(self, action):
            obs, reward, *others = super().step(action)
            return obs, reward * math.nan, *others

    lines = []
    with pytest.raises(ppo.TrainingDiverged, match="no longer numbers"):
        ppo.train(BrokenEnv(), ppo.Settings(), total_steps=1, seed=0, report=lines.append)
    assert lines == []


# --- Settings ---


@pytest.mark.parametrize("wrong, message", [
    ({"epochs": 0}, "epochs must be above 0"),
    ({"batches": -1}, "batches must be above 0"),
    ({"learning_rate": math.nan}, "learning_rate must be above 0"),
    ({"gamma": 1.5}, "gamma must be between 0 and 1"),
    ({"entropy_weight": -1}, "entropy_weight cannot be negative"),
    ({"steps_per_collection": 1, "batches": 3}, "2 actions per collection cannot be cut into 3 batches"),
])
def test_impossible_settings_are_refused(wrong, message):
    with pytest.raises(ValueError, match=message):
        ppo.train(CountingEnv(), ppo.Settings(**wrong), total_steps=100, seed=0, report=print)


def test_a_single_action_per_collection_is_refused():
    with pytest.raises(ValueError, match="At least 2 actions per collection"):
        ppo.Settings(steps_per_collection=1, batches=1).check(num_envs=1)
    ppo.Settings(steps_per_collection=2, batches=1).check(num_envs=1)


def test_total_steps_must_be_positive():
    with pytest.raises(ValueError, match="total_steps must be at least 1"):
        ppo.train(CountingEnv(), ppo.Settings(), total_steps=0, seed=0, report=print)


# --- Saving and loading ---


def test_saved_weights_give_the_same_actions(tmp_path):
    policy = ppo.Policy(3, 1)
    path = tmp_path / "new folder" / "policy.npz"
    ppo.save_policy(policy, path)
    loaded = ppo.load_policy(path, 3, 1)
    obs = torch.randn(10, 3)
    assert torch.equal(loaded.best_action(obs), policy.best_action(obs))
    assert torch.equal(loaded.value(obs), policy.value(obs))
    assert torch.equal(loaded.log_std, policy.log_std)


def test_the_file_can_be_read_without_pytorch(tmp_path):
    # x @ w + b in NumPy: would fail if the matrices were stored the other way
    # round, which their size (128 x 128) does not show.
    policy = ppo.Policy(3, 2)
    ppo.save_policy(policy, tmp_path / "policy.npz")
    file = np.load(tmp_path / "policy.npz")
    obs = np.random.default_rng(0).normal(size=(10, 3)).astype(np.float32)
    for net, expected in (("actor", policy.actor), ("critic", policy.critic)):
        x = obs
        for i in range(3):
            x = x @ file[f"{net}_w_{i}"] + file[f"{net}_b_{i}"]
            x = np.tanh(x) if i < 2 else x
        assert x == pytest.approx(expected(torch.tensor(obs)).detach().numpy(), abs=1e-5)


def test_missing_weights_give_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="Weights file not found"):
        ppo.load_policy(tmp_path / "none.npz", 3, 1)


def test_weights_of_another_robot_give_a_clear_message(tmp_path):
    ppo.save_policy(ppo.Policy(17, 6), tmp_path / "biped.npz")
    with pytest.raises(SystemExit, match="made for another robot or another network: 3 observations and 1 action"):
        ppo.load_policy(tmp_path / "biped.npz", 3, 1)


def test_unreadable_weights_give_a_clear_message(tmp_path):
    path = tmp_path / "policy.npz"
    for content in (b"", b"not an archive", b"PK\x03\x04 broken archive"):
        path.write_bytes(content)
        with pytest.raises(SystemExit, match="Could not read the weights file"):
            ppo.load_policy(path, 3, 1)
    with open(path, "wb") as file:  # a single array instead of an archive
        np.save(file, np.zeros(3))
    with pytest.raises(SystemExit, match="Could not read the weights file"):
        ppo.load_policy(path, 3, 1)


def test_a_file_made_to_fill_the_memory_is_not_read(tmp_path):
    # The header of log_std announces 10^12 numbers (8 TB), with no data behind:
    # reading the array would ask for all that memory. Only the header is read.
    arrays = ppo.to_arrays(ppo.Policy(3, 1))
    del arrays["log_std"]
    path = tmp_path / "policy.npz"
    np.savez(path, **arrays)
    with zipfile.ZipFile(path, "a") as archive, archive.open("log_std.npy", "w") as array_file:
        np.lib.format.write_array_header_1_0(
            array_file, {"descr": "<f8", "fortran_order": False, "shape": (10**12,)})
    with pytest.raises(SystemExit, match="made for another robot or another network"):
        ppo.load_policy(path, 3, 1)


def test_a_file_that_hides_code_is_refused(tmp_path):
    # An array of Python objects can run code when it is loaded (pickle).
    arrays = ppo.to_arrays(ppo.Policy(3, 1))
    arrays["log_std"] = np.array([{"any": "object"}], dtype=object)
    np.savez(tmp_path / "policy.npz", **arrays, allow_pickle=True)
    with pytest.raises(SystemExit, match="Could not read the weights file"):
        ppo.load_policy(tmp_path / "policy.npz", 3, 1)


def test_weights_that_are_not_numbers_are_refused(tmp_path):
    policy = ppo.Policy(3, 1)
    with torch.no_grad():
        policy.log_std.fill_(math.nan)
    ppo.save_policy(policy, tmp_path / "policy.npz")
    with pytest.raises(SystemExit, match="values that are not numbers"):
        ppo.load_policy(tmp_path / "policy.npz", 3, 1)
