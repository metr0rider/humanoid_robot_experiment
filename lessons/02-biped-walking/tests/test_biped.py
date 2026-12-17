"""Tests of biped.py: the command line, the files it writes, its messages.

The training runs on a small fake environment, on the CPU: no GPU is needed.
"""

import csv
import math

import pytest
import torch

import biped
import biped_env
import ppo


class FakeEnv:
    """Answers like BipedEnv, with observations at random and 1 point per step."""

    obs_dim, action_dim = biped_env.OBS_DIM, biped_env.ACTION_DIM
    reward, counts = 1.0, {"falls": 3, "time_limits": 1, "diverged": 0}

    def __init__(self, num_envs, seed):
        self.num_envs = num_envs

    def reset(self):
        return torch.randn(self.num_envs, self.obs_dim)

    def step(self, action):
        n = self.num_envs
        obs = self.reset()
        no = torch.zeros(n, dtype=torch.bool)
        return obs, torch.full((n,), self.reward), no, no, obs

    def take_counts(self):
        return self.counts


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run biped.py with some arguments, its files in a temporary folder."""
    monkeypatch.setattr(biped_env, "start_gpu", lambda: "no GPU (test)")
    monkeypatch.setattr(biped_env, "BipedEnv", FakeEnv)

    def run_command(*arguments):
        monkeypatch.setattr("sys.argv", ["biped.py", *arguments])
        biped.main()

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
    assert "usage: python biped.py" in shown and "train" in shown
    assert "Training" not in shown


def test_the_help_explains_every_option(run, capsys):
    with pytest.raises(SystemExit) as stop:
        run("-h")
    assert stop.value.code == 0
    shown = capsys.readouterr().out
    options = ["--seed", "--steps", "--num-envs", "--out"]
    options += ["--" + name.replace("_", "-") for name in vars(ppo.Settings())]
    for option in options:
        assert f"  {option} " in shown, option
    assert biped.SETTINGS_HELP.keys() == vars(ppo.Settings()).keys()
    assert str(biped.HERE) not in shown  # no path of this computer


def test_training_saves_weights_that_can_be_loaded_and_a_log(run, tmp_path, capsys):
    run(*train_options(tmp_path, "--seed", "7", "--epochs", "2"))
    ppo.load_policy(tmp_path / "policy.npz", biped_env.OBS_DIM, biped_env.ACTION_DIM)
    settings, rows = rows_of(tmp_path / "policy.csv")
    # The log says how to do the same training again (EQ-09)...
    for setting in ("seed=7", "steps=1536", "num_envs=8", "epochs=2", "gamma=0.99 ", "PyTorch"):
        assert setting in settings
    # ... and has one row per update: 1536 actions / (8 robots x 64) = 3.
    assert [row["update"] for row in rows] == ["1", "2", "3"]
    assert rows[-1]["steps"] == "1536"
    assert set(rows[0]) == {"update", "updates", "steps", "mean_reward", "failed", "noise", "saturated",
                            "batches_used", "actor_loss", "critic_loss", "falls", "time_limits", "diverged",
                            "actions", "episode_length", "seconds"}
    assert rows[0]["episode_length"] == "128"  # 8 robots x 64 actions, shared between 4 episodes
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


def test_the_log_accepts_a_collection_without_any_end(run, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(FakeEnv, "counts", {"falls": 0, "time_limits": 0, "diverged": 0})
    run(*train_options(tmp_path))
    assert rows_of(tmp_path / "policy.csv")[1][0]["episode_length"] == ""
    assert "episodes of ? actions" in capsys.readouterr().out


def test_a_broken_training_saves_nothing(run, tmp_path, monkeypatch):
    run(*train_options(tmp_path))
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    monkeypatch.setattr(FakeEnv, "reward", math.nan)
    with pytest.raises(SystemExit, match="no longer numbers.*Nothing was saved"):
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
    (["--seed", "x"], "invalid seed_number"),
    (["--seed", "-1"], "must be between 0 and 4294967295"),
    (["--seed", str(10**30)], "must be between 0 and 4294967295"),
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


def test_an_output_file_that_is_a_folder_is_refused_before_the_training(run, tmp_path):
    (tmp_path / "policy.npz").mkdir()
    with pytest.raises(SystemExit, match="is an existing folder"):
        run(*train_options(tmp_path))
    assert [path.name for path in tmp_path.iterdir()] == ["policy.npz"]  # not even a log


@pytest.mark.heavy
def test_a_short_training_on_the_gpu(tmp_path, monkeypatch, capsys):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    monkeypatch.setattr("sys.argv", ["biped.py", "train", "--steps", "1300000", "--num-envs", "256",
                                     "--out", str(tmp_path / "policy.npz")])
    biped.main()
    _, rows = rows_of(tmp_path / "policy.csv")
    assert float(rows[-1]["mean_reward"]) > float(rows[0]["mean_reward"]) + 0.2  # it begins to learn
    assert all(int(row["diverged"]) == 0 for row in rows)
    assert sum(int(row["falls"]) for row in rows) > 0
    ppo.load_policy(tmp_path / "policy.npz", biped_env.OBS_DIM, biped_env.ACTION_DIM)
