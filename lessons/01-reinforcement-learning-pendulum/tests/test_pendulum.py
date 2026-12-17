"""Tests of pendulum.py: the command line, the files it writes, its messages.

The training runs on a small fake environment, on the CPU: no GPU is needed.
"""

import csv
import math
import subprocess
import sys
import threading
from types import SimpleNamespace

import mujoco.viewer
import numpy as np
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
    assert "usage: python pendulum.py" in shown and "train" in shown and "render" in shown
    assert "Training" not in shown


def test_the_help_explains_every_option_of_both_commands(run, capsys):
    with pytest.raises(SystemExit) as stop:
        run("-h")
    assert stop.value.code == 0
    shown = capsys.readouterr().out
    options = ["--start", "--seed", "--steps", "--num-envs", "--out", "--weights", "--angle"]
    options += ["--" + name.replace("_", "-") for name in vars(ppo.Settings())]
    for option in options:
        assert f"  {option} " in shown, option
    assert pendulum.SETTINGS_HELP.keys() == vars(ppo.Settings()).keys()
    assert str(pendulum.HERE) not in shown  # no path of this computer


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


# --- render ---


class FakeWindow:
    """Stands for the window of MuJoCo; closed by its user after some pictures."""

    def __init__(self, data, pictures):
        self.data, self.pictures = data, pictures
        self.angles = []
        self.cam = SimpleNamespace(lookat=np.zeros(3), distance=0, azimuth=0, elevation=0)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def is_running(self):
        return len(self.angles) < self.pictures

    def sync(self):
        self.angles.append(self.data.qpos[0])


def test_render_shows_the_episodes_at_real_speed(run, monkeypatch, capsys):
    windows, waits = [], []

    def launch_passive(model, data):
        windows.append(FakeWindow(data, pictures=pendulum_env.EPISODE_STEPS + 3))
        return windows[0]

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(mujoco.viewer, "launch_passive", launch_passive)
    monkeypatch.setattr(pendulum.time, "perf_counter", lambda: 0.0)  # the clock is stopped...
    monkeypatch.setattr(pendulum.time, "sleep", waits.append)  # ...so the waits add up
    run("render", "--weights", str(pendulum.REFERENCE), "--seed", "4")
    angles = windows[0].angles
    # The first episode ends upright; the second one hangs again.
    top = pendulum_env.distance_from_top(torch.tensor(angles[pendulum_env.EPISODE_STEPS - 1]))
    assert abs(top) < 0.2
    assert len(angles) == pendulum_env.EPISODE_STEPS + 3
    assert abs(angles[-1]) < 0.3
    assert waits[:3] == pytest.approx([0.02, 0.04, 0.06])  # one action every 20 ms
    shown = capsys.readouterr().out
    assert f"Weights: {pendulum.REFERENCE}" in shown and "Episode 4\nEpisode 5" in shown
    assert "Training" not in shown


@pytest.mark.parametrize("angle", [90, -45, 180])
def test_render_begins_at_the_chosen_angle(run, monkeypatch, capsys, angle):
    starts, put_at = [], pendulum_env.put_at

    def spy(model, data, *state):
        starts.append(state)
        put_at(model, data, *state)

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda model, data: FakeWindow(data, pictures=501))
    monkeypatch.setattr(pendulum_env, "put_at", spy)
    monkeypatch.setattr(pendulum.time, "sleep", lambda seconds: None)
    run("render", "--weights", str(pendulum.REFERENCE), "--angle", str(angle))
    assert starts == [(pytest.approx(math.radians(angle)), 0)] * 2  # each episode, at rest
    assert f"Start at {angle} degrees" in capsys.readouterr().out


@pytest.mark.parametrize("options, message", [
    (["--angle", "nan"], "must be a number"),
    (["--angle", "up"], "invalid degrees value"),
    (["--angle", "90", "--start", "upright"], "not allowed with"),
])
def test_wrong_angles_are_refused(run, capsys, options, message):
    with pytest.raises(SystemExit):
        run("render", *options)
    assert message in capsys.readouterr().err


def test_ctrl_c_closes_the_window_quietly(run, monkeypatch):
    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda model, data: FakeWindow(data, pictures=10))
    monkeypatch.setattr(pendulum.time, "sleep", interrupt)
    run("render", "--weights", str(pendulum.REFERENCE))  # returns, instead of an error


def test_render_waits_for_the_window_to_finish(run, monkeypatch):
    # The window draws in a thread. If the program ended before it, it could
    # freeze: seen with Ctrl+C, on a real screen.
    finished = []

    class SlowWindow(FakeWindow):
        def __exit__(self, *error):
            threading.Thread(target=lambda: (pause.wait(0.3), finished.append(True)), daemon=True).start()

    pause = threading.Event()
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda model, data: SlowWindow(data, pictures=2))
    run("render", "--weights", str(pendulum.REFERENCE))
    assert finished


def test_render_without_a_screen_gives_a_clear_message(run, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(SystemExit, match="No screen was found.*python make_gif.py"):
        run("render")


def test_render_without_weights_gives_a_clear_message(run, monkeypatch, tmp_path):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(pendulum, "TRAINED", tmp_path / "none.npz")
    monkeypatch.setattr(pendulum, "REFERENCE", tmp_path / "none.npz")
    with pytest.raises(SystemExit, match="There are no weights yet"):
        run("render")


def test_watching_does_not_load_warp():
    # render and make_gif.py must work on a computer without an NVIDIA GPU.
    code = "import pendulum, evaluate, sys; assert 'warp' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=pendulum.HERE, check=True)
