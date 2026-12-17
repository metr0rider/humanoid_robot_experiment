"""Tests of pendulum.py: the command line, the files it writes, its messages.

The training runs on a small fake environment, on the CPU: no GPU is needed.
"""

import csv
import math

import pytest
import torch

import pendulum
import pendulum_env
import ppo


class FakeEnv:
    """Answers like PendulumEnv, with observations at random and 1 point per step."""

    obs_dim, action_dim = pendulum_env.OBS_DIM, pendulum_env.ACTION_DIM
    reward, failure = 1.0, False

    def __init__(self, num_envs, start, seed, spread_ends):
        assert spread_ends, "the first episodes of a training must end at different moments"
        self.num_envs = num_envs

    def reset(self):
        return torch.randn(self.num_envs, self.obs_dim)

    def step(self, action):
        n = self.num_envs
        obs = self.reset()
        return (obs, torch.full((n,), self.reward), torch.full((n,), self.failure),
                torch.zeros(n, dtype=torch.bool), obs)


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run pendulum.py with some arguments, its files in a temporary folder."""
    monkeypatch.setattr(pendulum_env, "start_gpu", lambda: "no GPU (test)")
    monkeypatch.setattr(pendulum_env, "PendulumEnv", FakeEnv)
    monkeypatch.setattr(FakeEnv, "reward", 1.0)
    monkeypatch.setattr(FakeEnv, "failure", False)

    def run_command(*arguments):
        monkeypatch.setattr("sys.argv", ["pendulum.py", *arguments])
        pendulum.main()

    return run_command


def train_options(folder, *others):
    return ["train", "--num-envs", "8", "--steps", "1536", "--out", str(folder / "policy.npz"), *others]


def rows_of(path):
    lines = path.read_text().splitlines()
    assert lines[0].startswith("# ")
    return lines[0], list(csv.DictReader(lines[1:]))


def test_without_a_command_the_help_is_shown(run, capsys, tmp_path):
    run()
    shown = capsys.readouterr().out
    assert "usage: pendulum.py" in shown and "train" in shown
    assert "Training" not in shown


def test_training_saves_weights_that_can_be_loaded_and_a_log(run, tmp_path, capsys):
    run(*train_options(tmp_path, "--seed", "7", "--epochs", "2"))
    ppo.load_policy(tmp_path / "policy.npz", pendulum_env.OBS_DIM, pendulum_env.ACTION_DIM)
    settings, rows = rows_of(tmp_path / "policy.csv")
    # The log says how to do the same training again (EQ-09)...
    for setting in ("start=anywhere", "seed=7", "steps=1536", "num_envs=8", "epochs=2", "gamma=0.995", "PyTorch"):
        assert setting in settings
    # ... and has one row per update: 1536 actions / (8 pendulums x 64) = 3.
    assert [row["update"] for row in rows] == ["1", "2", "3"]
    assert rows[-1]["steps"] == "1536"
    assert set(rows[0]) == {"update", "updates", "steps", "mean_reward", "failed", "noise", "saturated",
                            "batches_used", "actor_loss", "critic_loss", "seconds"}
    assert b"\r" not in (tmp_path / "policy.csv").read_bytes()  # no Windows line ends
    assert not list(tmp_path.glob("*.running.csv"))
    assert "Update 3/3" in capsys.readouterr().out


def test_a_second_training_keeps_the_first_one(run, tmp_path, capsys):
    run(*train_options(tmp_path, "--seed", "1"))
    first = {name: (tmp_path / name).read_bytes() for name in ("policy.npz", "policy.csv")}
    run(*train_options(tmp_path, "--seed", "2"))
    assert (tmp_path / "policy.previous.npz").read_bytes() == first["policy.npz"]
    assert (tmp_path / "policy.previous.csv").read_bytes() == first["policy.csv"]
    assert (tmp_path / "policy.npz").read_bytes() != first["policy.npz"]
    assert "seed=2" in rows_of(tmp_path / "policy.csv")[0]
    assert "is kept as" in capsys.readouterr().out


@pytest.mark.parametrize("fault, message", [
    ({"reward": math.nan}, "no longer numbers"),
    ({"failure": True}, "gave impossible numbers"),
])
def test_a_broken_training_saves_nothing(run, tmp_path, monkeypatch, fault, message):
    run(*train_options(tmp_path))
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    for name, value in fault.items():
        monkeypatch.setattr(FakeEnv, name, value)
    with pytest.raises(SystemExit, match=f"{message}.*Nothing was saved"):
        run(*train_options(tmp_path))
    after = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert after.pop("policy.running.csv")  # the log of the broken training can be read
    assert after == before


def test_an_interrupted_training_saves_nothing(run, tmp_path, monkeypatch):
    def interrupt(self, action):
        raise KeyboardInterrupt

    monkeypatch.setattr(FakeEnv, "step", interrupt)
    with pytest.raises(SystemExit, match="interrupted. Nothing was saved"):
        run(*train_options(tmp_path))
    assert not (tmp_path / "policy.npz").exists() and not (tmp_path / "policy.csv").exists()


@pytest.mark.parametrize("options, message", [
    (["--steps", "0"], "must be at least 1"),
    (["--num-envs", "-3"], "must be at least 1"),
    (["--num-envs", "many"], "invalid"),
    (["--start", "sideways"], "invalid choice"),
    (["--seed", "x"], "invalid int"),
])
def test_invalid_options_are_refused(run, tmp_path, capsys, options, message):
    with pytest.raises(SystemExit):
        run(*train_options(tmp_path, *options))
    assert message in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("options, message", [
    (["--gamma", "2"], "gamma must be between 0 and 1"),
    (["--batches", "1000"], "cannot be cut into 1000 batches"),
    (["--out", "policy.txt"], "must end with .npz"),
])
def test_impossible_settings_are_refused(run, tmp_path, options, message):
    with pytest.raises(SystemExit, match=message):
        run(*train_options(tmp_path, *options))
    assert not list(tmp_path.iterdir())


def test_which_weights_are_used(tmp_path, monkeypatch):
    yours, reference, other = (tmp_path / name for name in ("yours.npz", "reference.npz", "other.npz"))
    monkeypatch.setattr(pendulum, "TRAINED", yours)
    monkeypatch.setattr(pendulum, "REFERENCE", reference)
    with pytest.raises(SystemExit, match="Train the pendulum first: python pendulum.py train"):
        pendulum.find_weights()
    reference.touch()
    assert pendulum.find_weights() == reference
    yours.touch()
    assert pendulum.find_weights() == yours
    assert pendulum.find_weights(other) == other
