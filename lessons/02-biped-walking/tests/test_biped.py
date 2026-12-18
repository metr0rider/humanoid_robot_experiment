"""Tests of biped.py: the command line, the files it writes, its messages.

The training runs on a small fake environment, on the CPU: no GPU is needed.
"""

import csv
import functools
import math
import subprocess
import sys
import threading
from types import SimpleNamespace

import mujoco
import mujoco.viewer
import numpy as np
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
    assert "usage: python biped.py" in shown and "train" in shown and "render" in shown
    assert "Training" not in shown


def test_the_help_explains_every_option(run, capsys):
    with pytest.raises(SystemExit) as stop:
        run("-h")
    assert stop.value.code == 0
    shown = capsys.readouterr().out
    options = ["--seed", "--steps", "--num-envs", "--out", "--weights"]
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


def test_a_gpu_without_enough_memory_gives_a_clear_message(run, tmp_path, monkeypatch):
    def lacks_memory(num_envs, seed):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(biped_env, "BipedEnv", lacks_memory)
    with pytest.raises(SystemExit, match="The GPU lacks memory for 8 robots: lower --num-envs"):
        run(*train_options(tmp_path))
    assert not (tmp_path / "policy.npz").exists()


def test_an_output_folder_that_cannot_be_made_is_refused_before_the_training(run, tmp_path):
    (tmp_path / "a_file").write_text("")
    with pytest.raises(SystemExit, match="Cannot make the folder of the output file"):
        run(*train_options(tmp_path / "a_file"))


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


# --- render ---


class FakeWindow:
    """Stands for the window of MuJoCo; closed by its user after some pictures."""

    def __init__(self, data, pictures):
        self.data, self.pictures = data, pictures
        self.positions = []
        self.cam = SimpleNamespace(lookat=np.zeros(3), distance=0, azimuth=0, elevation=0, type=0, trackbodyid=-1)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        pass

    def is_running(self):
        return len(self.positions) < self.pictures

    def sync(self):
        self.positions.append(self.data.qpos.copy())


@pytest.fixture
def weights(tmp_path):
    """Weights of an untrained policy, saved as train would."""
    torch.manual_seed(0)
    path = tmp_path / "policy.npz"
    ppo.save_policy(ppo.Policy(biped_env.OBS_DIM, biped_env.ACTION_DIM), path)
    return path


@pytest.fixture
def window(monkeypatch):
    """Replace the window of MuJoCo; render(pictures) gives the fake window opened by biped.py."""
    windows = []

    def open_window(pictures):
        monkeypatch.setenv("DISPLAY", ":0")
        monkeypatch.setattr(mujoco.viewer, "launch_passive",
                            lambda model, data: windows.append(FakeWindow(data, pictures)) or windows[-1])
        return windows

    return open_window


def robot(pitch=0.0, number=0.0):
    """Stands for biped_env.act_once: the robot is always found with this pitch, or with this number everywhere."""
    positions = torch.full((1, 9), number)
    positions[:, biped_env.PITCH] = pitch
    return lambda model, data, act: (positions, torch.full((1, 9), number))


def test_render_shows_the_episodes_at_real_speed(run, window, weights, monkeypatch, capsys):
    windows, waits = window(biped_env.EPISODE_STEPS + 3), []
    monkeypatch.setattr(biped.time, "perf_counter", lambda: 0.0)  # the clock is stopped...
    monkeypatch.setattr(biped.time, "sleep", waits.append)  # ...so the waits add up
    monkeypatch.setattr(biped_env, "act_once", robot())  # never falls
    run("render", "--weights", str(weights), "--seed", "4")
    shown = windows[0].positions
    assert len(shown) == biped_env.EPISODE_STEPS + 3
    assert waits[:3] == pytest.approx([0.02, 0.04, 0.06])  # one action every 20 ms
    # The episode 4 lasts 16 s; the next one begins at its own start.
    assert np.allclose(shown[0], biped_env.episode_start(4).numpy())
    assert np.allclose(shown[-1], biped_env.episode_start(5).numpy())
    assert windows[0].cam.trackbodyid == 1  # follows the pelvis
    printed = capsys.readouterr().out
    assert f"Weights: {weights}" in printed
    assert "Episode 4: 0.0 m in 16.0 s, time over" in printed
    assert "Training" not in printed


@pytest.mark.parametrize("fall_steps", [3, 5])
def test_a_fall_ends_the_episode_by_the_rules_of_the_training(run, window, weights, monkeypatch, capsys, fall_steps):
    # The window has no rule of its own: change the settings of the fall, and the window follows.
    monkeypatch.setattr(biped_env, "FallSettings", functools.partial(biped_env.FallSettings, fall_steps=fall_steps))
    windows = window(2 * fall_steps + 1)
    monkeypatch.setattr(biped.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(biped_env, "act_once", robot(pitch=1.2))  # always falling
    run("render", "--weights", str(weights))
    seconds = fall_steps * 0.02
    printed = capsys.readouterr().out
    assert f"Episode 0: 0.0 m in {seconds:.1f} s, fell\nEpisode 1: 0.0 m in {seconds:.1f} s, fell\n" in printed
    assert np.allclose(windows[0].positions[-1], biped_env.episode_start(2).numpy())


def test_the_time_limit_of_the_window_is_the_one_of_the_training(run, window, weights, monkeypatch, capsys):
    monkeypatch.setattr(biped_env, "EPISODE_STEPS", 10)
    window(25)
    monkeypatch.setattr(biped.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(biped_env, "act_once", robot())
    run("render", "--weights", str(weights))
    assert "Episode 0: 0.0 m in 0.2 s, time over\nEpisode 1: 0.0 m in 0.2 s, time over\n" in capsys.readouterr().out


def test_a_diverged_simulation_is_said_in_the_window(run, window, weights, monkeypatch, capsys):
    window(3)
    monkeypatch.setattr(biped.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(biped_env, "act_once", robot(number=math.nan))
    run("render", "--weights", str(weights))
    assert "Episode 0: the simulation diverged after 0.0 s; the next episode begins\nEpisode 1:" in capsys.readouterr().out


def test_render_moves_the_robot_with_the_policy(run, window, weights, monkeypatch):
    windows = window(5)
    monkeypatch.setattr(biped.time, "sleep", lambda seconds: None)
    run("render", "--weights", str(weights))
    positions = windows[0].positions
    assert not np.allclose(positions[0], positions[-1])
    assert all(np.isfinite(p).all() for p in positions)


def test_ctrl_c_closes_the_window_quietly(run, window, weights, monkeypatch):
    def interrupt(seconds):
        raise KeyboardInterrupt

    window(10)
    monkeypatch.setattr(biped.time, "sleep", interrupt)
    run("render", "--weights", str(weights))  # returns, instead of an error


def test_render_waits_for_the_window_to_finish(run, weights, monkeypatch):
    # The window draws in a thread. If the program ended before it, it could
    # freeze: seen with Ctrl+C on the pendulum of lesson 01, on a real screen.
    finished = []

    class SlowWindow(FakeWindow):
        def __exit__(self, *error):
            threading.Thread(target=lambda: (pause.wait(0.3), finished.append(True)), daemon=True).start()

    pause = threading.Event()
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(mujoco.viewer, "launch_passive", lambda model, data: SlowWindow(data, pictures=2))
    run("render", "--weights", str(weights))
    assert finished


def test_render_without_a_screen_gives_a_clear_message(run, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(SystemExit, match="No screen was found"):
        run("render")


def test_render_without_weights_gives_a_clear_message(run, monkeypatch, tmp_path):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(biped, "TRAINED", tmp_path / "none.npz")
    with pytest.raises(SystemExit, match="There are no weights yet.*python biped.py train"):
        run("render")
    assert biped.find_weights(tmp_path / "other.npz") == tmp_path / "other.npz"


@pytest.mark.parametrize("content, message", [(None, "Weights file not found"),
                                              (b"not weights", "Could not read the weights file")])
def test_render_with_wrong_weights_gives_a_clear_message(run, monkeypatch, tmp_path, content, message):
    monkeypatch.setenv("DISPLAY", ":0")
    path = tmp_path / "policy.npz"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SystemExit, match=message):
        run("render", "--weights", str(path))


def test_render_uses_your_weights_by_default(run, window, weights, monkeypatch, capsys):
    window(1)
    monkeypatch.setattr(biped, "TRAINED", weights)
    run("render")
    assert f"Weights: {weights}" in capsys.readouterr().out


def test_watching_does_not_load_warp():
    # render must work on a computer without an NVIDIA GPU.
    code = "import biped, sys; assert 'warp' not in sys.modules and 'mujoco_warp' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=biped.HERE, check=True)
