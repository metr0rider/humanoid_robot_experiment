"""Tests of biped.py: the command line, the files it writes, its messages.

The training runs on a small fake environment, on the CPU: no GPU is needed.
"""

import csv
import dataclasses
import json
import math
import subprocess
import sys
import threading
from pathlib import Path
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

    def __init__(self, num_envs, seed, reward, fall, start):
        self.num_envs = num_envs
        FakeEnv.settings = reward, fall  # what train asked for
        FakeEnv.start = start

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


def test_the_help_gives_the_command_of_the_walk_of_the_lesson():
    # Without --preset, train pays the speed: a robot that hurries forward on one leg (the page, Training).
    lines = [line.split() for line in biped.EXAMPLES.splitlines() if "of the lesson" in line]
    assert lines and all(line[:5] == ["python", "biped.py", "train", "--preset", "walk"] for line in lines)


def test_the_help_explains_every_option(run, capsys):
    with pytest.raises(SystemExit) as stop:
        run("-h")
    assert stop.value.code == 0
    shown = capsys.readouterr().out
    options = ["--seed", "--steps", "--num-envs", "--out", "--weights"]
    for kind in (ppo.Settings, biped_env.RewardSettings, biped_env.FallSettings, biped_env.StartSettings,
                 biped.MirrorSettings):
        options += ["--" + name.replace("_", "-") for name in vars(kind())]
    for option in options:
        assert f"  {option} " in shown, option
    assert biped.SETTINGS_HELP.keys() == vars(ppo.Settings()).keys()
    assert biped.REWARD_HELP.keys() == vars(biped_env.RewardSettings()).keys()
    assert biped.FALL_HELP.keys() == vars(biped_env.FallSettings()).keys()
    assert biped.START_HELP.keys() == vars(biped_env.StartSettings()).keys()
    assert biped.MIRROR_HELP.keys() == vars(biped.MirrorSettings()).keys()
    for title in "settings of PPO", "settings of the reward", "settings of the fall", "settings of the starts":
        assert title in shown
    assert "(default: 0.015)" in shown and "(default: 3)" in shown  # order_cost, fall_steps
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
                            "actions", "episode_length", "seconds", "mirror_gap"}
    assert rows[0]["episode_length"] == "128"  # 8 robots x 64 actions, shared between 4 episodes
    assert b"\r" not in (tmp_path / "policy.csv").read_bytes()  # no Windows line ends
    assert not list(tmp_path.glob("*.running.csv"))
    assert "Update 3/3" in capsys.readouterr().out


def test_every_setting_is_an_option_given_to_the_environment(run, tmp_path):
    run(*train_options(tmp_path))
    assert FakeEnv.settings == (biped_env.RewardSettings(), biped_env.FallSettings())  # the lesson by default
    run(*train_options(tmp_path, "--speed-points", "2", "--order-cost", "0", "--fastest", "1.0",
                       "--lowest-height", "0.6", "--fall-steps", "5", "--fall-penalty", "4"))
    assert FakeEnv.settings == (biped_env.RewardSettings(speed_points=2.0, order_cost=0.0, fastest=1.0),
                                biped_env.FallSettings(lowest_height=0.6, fall_steps=5, fall_penalty=4.0))


def test_the_settings_are_kept_with_the_weights(run, tmp_path, capsys):
    run(*train_options(tmp_path, "--seed", "7", "--rocking-cost", "0", "--largest-pitch", "0.5"))
    # In the first line of the log (EQ-09)...
    settings = rows_of(tmp_path / "policy.csv")[0]
    assert "reward: pitch_strictness=3.0 " in settings and " rocking_cost=0.0 " in settings
    assert "fall: lowest_height=0.5 largest_pitch=0.5 fall_steps=3 fall_penalty=10.0 " in settings
    # ... and in a file next to the weights, that render reads.
    saved = json.loads((tmp_path / "policy.json").read_text())
    assert (saved["seed"], saved["steps"], saved["num_envs"]) == (7, 1536, 8)
    assert saved["ppo"] == vars(biped.SETTINGS) and saved["ppo"]["max_change"] == math.inf
    assert saved["reward"] == vars(biped_env.RewardSettings(rocking_cost=0.0))
    assert saved["fall"] == vars(biped_env.FallSettings(largest_pitch=0.5))
    assert set(saved["versions"]) == {"PyTorch", "MuJoCo"}
    assert biped.rules_of(tmp_path / "policy.npz") == (biped_env.RewardSettings(rocking_cost=0.0),
                                                        biped_env.FallSettings(largest_pitch=0.5))
    assert f"Settings saved: {tmp_path / 'policy.json'}" in capsys.readouterr().out


def test_a_second_training_keeps_the_first_one(run, tmp_path, capsys):
    run(*train_options(tmp_path, "--seed", "1"))
    first = {name: (tmp_path / name).read_bytes() for name in ("policy.npz", "policy.csv", "policy.json")}
    run(*train_options(tmp_path, "--seed", "2"))
    assert (tmp_path / "policy.previous.npz").read_bytes() == first["policy.npz"]
    assert (tmp_path / "policy.previous.csv").read_bytes() == first["policy.csv"]
    assert (tmp_path / "policy.previous.json").read_bytes() == first["policy.json"]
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


def test_the_weights_of_early_stages_are_saved(run, tmp_path, capsys):
    # 8 robots x 64 actions = 512 actions per update; 1536 actions: 3 updates.
    run(*train_options(tmp_path, "--save-at", "50,25"))
    printed = capsys.readouterr().out
    final = ppo.load_policy(tmp_path / "policy.npz", biped_env.OBS_DIM, biped_env.ACTION_DIM)
    for percent, steps in (25, 512), (50, 1024):  # 25 % of 3 updates: the first one; 50 %: the second
        weights = tmp_path / f"policy.at{percent}.npz"
        stage = ppo.load_policy(weights, biped_env.OBS_DIM, biped_env.ACTION_DIM)
        assert not torch.equal(stage.actor[0].weight, final.actor[0].weight)  # an earlier policy
        saved = json.loads(biped.settings_file(weights).read_text())
        assert saved["saved_at"] == {"percent": percent, "steps": steps} and saved["steps"] == 1536
        assert biped.rules_of(weights) == (biped_env.RewardSettings(), biped_env.FallSettings())
        assert f"Weights at {percent} % of the training ({steps:,} actions): {weights}" in printed
    assert biped.stage_file(Path("walk.npz"), 5) == Path("walk.at05.npz")
    assert biped.stage_file(Path("walk.npz"), 2.5) == Path("walk.at2.5.npz")


def test_a_broken_training_saves_no_early_stage(run, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEnv, "reward", math.nan)
    with pytest.raises(SystemExit, match="Nothing was saved"):
        run(*train_options(tmp_path, "--save-at", "1"))
    assert [path.name for path in tmp_path.iterdir()] == ["policy.running.csv"]


@pytest.mark.parametrize("value, message", [
    ("0", "above 0 and below 100, not 0"), ("100", "not 100"), ("-5", "not -5"), ("nan", "not nan"),
    ("five", "invalid percents value"), ("5,,10", "invalid percents value"),
])
def test_wrong_percents_are_refused(run, tmp_path, capsys, value, message):
    with pytest.raises(SystemExit):
        run(*train_options(tmp_path, "--save-at", value))
    assert message in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_an_interrupted_training_saves_nothing(run, tmp_path, monkeypatch):
    def interrupt(self, action):
        raise KeyboardInterrupt

    monkeypatch.setattr(FakeEnv, "step", interrupt)
    with pytest.raises(SystemExit, match="interrupted. Nothing was saved"):
        run(*train_options(tmp_path))
    assert not (tmp_path / "policy.npz").exists() and not (tmp_path / "policy.csv").exists()
    assert not (tmp_path / "policy.json").exists()


@pytest.mark.parametrize("options, message", [
    (["--steps", "0"], "must be at least 1"),
    (["--num-envs", "-3"], "must be at least 1"),
    (["--num-envs", "many"], "invalid"),
    (["--seed", "x"], "invalid seed_number"),
    (["--seed", "-1"], "must be between 0 and 4294967295"),
    (["--seed", str(10**30)], "must be between 0 and 4294967295"),
    (["--fall-steps", "2.5"], "invalid int value"),
    (["--alive-points", "a lot"], "invalid float value"),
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
    (["--order-cost", "-1"], "order_cost cannot be negative"),
    (["--slowest", "2"], "slowest .* must be lower than fastest"),
    (["--speed-points", "nan"], "speed_points must be a finite number"),
    (["--lowest-height", "0.9"], "lowest_height must be between 0 and the standing height"),
    (["--fall-steps", "0"], "fall_steps must be at least 1"),
    (["--fall-steps", "100000000000000000000"], "at most the 800 actions"),
])
def test_impossible_settings_are_refused(run, tmp_path, options, message):
    with pytest.raises(SystemExit, match=message):
        run(*train_options(tmp_path, *options))
    assert not list(tmp_path.iterdir())


# --- Presets: saved sets of settings ----------------------------------------


@pytest.fixture
def presets(monkeypatch, tmp_path):
    """A folder of presets and a folder of the lesson, both temporary; gives a function that writes a preset."""
    monkeypatch.setattr(biped, "PRESETS", tmp_path / "presets")
    monkeypatch.setattr(biped, "HERE", tmp_path)
    (tmp_path / "presets").mkdir()

    def write(name, settings):
        path = tmp_path / "presets" / f"{name}.json"
        path.write_text(settings if isinstance(settings, str) else json.dumps(settings))
        return path

    return write


SMALL = {"steps": 1536, "num_envs": 8, "seed": 4, "ppo": {"epochs": 2},
         "reward": {"speed_points": 2}, "fall": {"fall_steps": 5}}


def test_the_presets_of_the_lesson_can_be_read():
    # The presets given with the lesson: each one reads, with every setting known and possible.
    names = sorted(found.stem for found in biped.PRESETS.glob("*.json"))
    assert {"stand", "limp", "walk", "run"} <= set(names)
    for name in names:
        biped.read_settings(biped.PRESETS / f"{name}.json")


def test_a_preset_gives_the_settings_of_the_training(run, presets, tmp_path, capsys):
    presets("walk", SMALL)
    run("train", "--preset", "walk")
    # Without --out, the weights take the name of the preset: the tries do not replace each other.
    saved = json.loads((tmp_path / "checkpoints" / "walk.json").read_text())
    assert (tmp_path / "checkpoints" / "walk.npz").is_file()
    assert (saved["seed"], saved["steps"], saved["num_envs"], saved["preset"]) == (4, 1536, 8, "walk.json")
    assert saved["ppo"] == vars(dataclasses.replace(biped.SETTINGS, epochs=2))  # the others: the lesson
    assert FakeEnv.settings == (biped_env.RewardSettings(speed_points=2.0), biped_env.FallSettings(fall_steps=5))
    assert "Preset: walk.json" in capsys.readouterr().out


def test_the_starts_can_be_mirrored(run, presets, tmp_path):
    run(*train_options(tmp_path))
    assert FakeEnv.start == biped_env.StartSettings()  # the lesson by default: right leg in front
    assert json.loads((tmp_path / "policy.json").read_text())["start"] == {"mirror_share": 0.0}
    run(*train_options(tmp_path, "--mirror-share", "0.5"))
    assert FakeEnv.start == biped_env.StartSettings(mirror_share=0.5)
    assert json.loads((tmp_path / "policy.json").read_text())["start"] == {"mirror_share": 0.5}
    assert "start: mirror_share=0.5 " in rows_of(tmp_path / "policy.csv")[0]
    presets("both-sides", {**SMALL, "start": {"mirror_share": 0.5}})
    run("train", "--preset", "both-sides")
    assert FakeEnv.start == biped_env.StartSettings(mirror_share=0.5)


def test_settings_saved_before_the_start_part_still_read(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"seed": 1, "ppo": {}, "reward": {}, "fall": {}}))
    assert biped.read_settings(path)["start"] == biped_env.StartSettings()


def test_an_option_wins_over_the_preset(run, presets, tmp_path):
    presets("walk", SMALL)
    run("train", "--preset", "walk", "--speed-points", "3", "--seed", "9", "--out", str(tmp_path / "try.npz"))
    saved = json.loads((tmp_path / "try.json").read_text())
    assert saved["seed"] == 9 and saved["reward"]["speed_points"] == 3.0
    assert saved["fall"]["fall_steps"] == 5  # from the preset
    assert FakeEnv.settings[0] == biped_env.RewardSettings(speed_points=3.0)


def test_a_trained_policy_json_is_a_preset(run, presets, tmp_path):
    run(*train_options(tmp_path, "--seed", "3", "--order-cost", "0", "--fall-penalty", "4", "--epochs", "3"))
    first = json.loads((tmp_path / "policy.json").read_text())
    (tmp_path / "presets" / "again.json").write_text((tmp_path / "policy.json").read_text())
    run("train", "--preset", "again")
    second = json.loads((tmp_path / "checkpoints" / "again.json").read_text())
    for part in "seed", "steps", "num_envs", "ppo", "reward", "fall", "start", "mirror":
        assert second[part] == first[part]


def test_a_preset_given_as_a_path_keeps_only_its_name(run, presets, tmp_path):
    elsewhere = tmp_path / "mine" / "fast.json"
    elsewhere.parent.mkdir()
    elsewhere.write_text(json.dumps(SMALL))
    run("train", "--preset", str(elsewhere))
    assert json.loads((tmp_path / "checkpoints" / "fast.json").read_text())["preset"] == "fast.json"


def test_a_training_cannot_replace_its_own_preset(run, presets, tmp_path):
    trained = tmp_path / "checkpoints" / "walk.json"  # a policy.json used as a preset, where it is
    trained.parent.mkdir()
    trained.write_text(json.dumps(SMALL))
    with pytest.raises(SystemExit, match="would replace the preset"):
        run("train", "--preset", str(trained))
    assert json.loads(trained.read_text()) == SMALL


def test_the_presets_are_next_to_the_lesson_whatever_the_current_folder(run, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert biped.PRESETS == Path(biped.__file__).resolve().parent / "presets"
    assert biped.find_preset("walk") == biped.PRESETS / "walk.json"


@pytest.mark.parametrize("name, content, message", [
    ("missing", None, "No preset .*missing.json. The presets of the lesson: walk"),
    ("../walk", None, "A preset is a name of letters, digits and -"),
    ("a/b", None, "A preset is a name of letters, digits and -"),
    ("", None, "A preset is a name of letters, digits and -"),
    ("bad", "not json", "Could not read the preset .*Expecting value"),
    ("bad", "[1]", "does not hold names and values"),
    ("bad", "x" * 100_001, "far too large"),
    ("bad", '{"rewards": {}}', "unknown parts: 'rewards'"),
    ("bad", '{"seed": "1"}', "seed must be a whole number, not '1'"),
    ("bad", '{"seed": -1}', "seed must be between 0 and"),
    ("bad", '{"seed": true}', "seed must be a whole number, not True"),
    ("bad", '{"steps": 0}', "steps must be at least 1"),
    ("bad", '{"num_envs": 2.5}', "num_envs must be a whole number"),
    ("bad", '{"ppo": {"epochs": "5"}}', "epochs must be a number, not '5'"),
    ("bad", '{"ppo": {"epochs": 5.5}}', "epochs must be a whole number"),
    ("bad", '{"ppo": {"speed": 1}}', "unknown settings of the ppo: 'speed'"),
    ("bad", '{"ppo": {"gamma": 2}}', "gamma must be between 0 and 1"),
    ("bad", '{"ppo": {"learning_rate": 1e999}}', "learning_rate must be a finite number"),
    ("bad", '{"ppo": {"epochs": 1%s}}' % ("0" * 400), "epochs must be a finite number of a sensible size"),
    ("bad", '{"ppo": {"max_change": NaN}}', "max_change must be a finite number"),
    ("bad", '{"ppo": []}', 'part "ppo" is not a list'),
    ("bad", '{"reward": {"speed_points": "x"}}', "speed_points must be a number"),
    ("bad", '{"reward": {"order_cost": -1}}', "order_cost cannot be negative"),
    ("bad", '{"reward": {"speed": 1}}', "unknown settings of the reward: 'speed'"),
    ("bad", '{"fall": {"fall_steps": 2.5}}', "fall_steps must be a whole number"),
    ("bad", '{"fall": {"fall_steps": 0}}', "fall_steps must be at least 1"),
    ("bad", '{"fall": {"height": 1}}', "unknown settings of the fall: 'height'"),
    ("bad", '{"start": {"mirror_share": 2}}', "mirror_share must be between 0 and 1"),
    ("bad", '{"start": {"mirror_share": "half"}}', "mirror_share must be a number"),
    ("bad", '{"start": {"mirror": 1}}', "unknown settings of the start: 'mirror'"),
    ("bad", '{"mirror": {"mirror_weight": -1}}', "mirror_weight cannot be negative"),
    ("bad", '{"mirror": {"weight": 1}}', "unknown settings of the mirror: 'weight'"),
])
def test_a_wrong_preset_stops_before_the_training(run, presets, tmp_path, capsys, name, content, message):
    presets("walk", SMALL)
    if content is not None:
        presets(name, content)
    with pytest.raises(SystemExit, match=message):
        run("train", "--preset", name)
    assert not (tmp_path / "checkpoints").exists()


def test_a_gpu_without_enough_memory_gives_a_clear_message(run, tmp_path, monkeypatch):
    def lacks_memory(num_envs, seed, reward, fall, start):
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


def save_fall(weights, **fall):
    """Write the settings file train would have written, with these settings of the fall."""
    biped.settings_file(weights).write_text(json.dumps({"reward": {}, "fall": fall}))


@pytest.mark.parametrize("fall_steps", [3, 5])
def test_a_fall_ends_the_episode_by_the_rules_of_the_training(run, window, weights, monkeypatch, capsys, fall_steps):
    # The window has no rule of its own: it uses the settings of the fall the weights were trained with.
    save_fall(weights, fall_steps=fall_steps)
    windows = window(2 * fall_steps + 1)
    monkeypatch.setattr(biped.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(biped_env, "act_once", robot(pitch=1.2))  # always falling
    run("render", "--weights", str(weights))
    seconds = fall_steps * 0.02
    printed = capsys.readouterr().out
    assert f"Episode 0: 0.0 m in {seconds:.1f} s, fell\nEpisode 1: 0.0 m in {seconds:.1f} s, fell\n" in printed
    assert np.allclose(windows[0].positions[-1], biped_env.episode_start(2).numpy())


def test_watching_uses_the_rules_of_the_training(run, window, weights, monkeypatch, capsys):
    window(3)
    monkeypatch.setattr(biped.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(biped_env, "act_once", robot(pitch=0.5))  # leaning, but not falling for the lesson
    run("render", "--weights", str(weights))
    printed = capsys.readouterr().out
    assert "No settings file next to the weights (policy.json): the rules of the lesson are used." in printed
    assert "fell" not in printed
    save_fall(weights, largest_pitch=0.4, fall_steps=1)  # the other settings: those of the lesson
    window(3)
    run("render", "--weights", str(weights))
    printed = capsys.readouterr().out
    assert "Fall: lowest_height=0.5 largest_pitch=0.4 fall_steps=1 fall_penalty=10.0" in printed
    assert "Episode 0: 0.0 m in 0.0 s, fell" in printed


@pytest.mark.parametrize("content, message", [
    ("not json", "Expecting value"),
    ("[1, 2]", "does not hold names and values"),
    ('{"reward": {}}', "'fall'"),
    ('{"fall": {}}', "'reward'"),
    ('{"reward": [], "fall": {}}', 'part "reward" is not a list'),
    ('{"reward": {"speed": 1}, "fall": {}}', "unknown settings of the reward: 'speed'"),
    ('{"reward": {"slowest": 2.0}, "fall": {}}', "slowest .* must be lower than fastest"),
    ('{"reward": {}, "fall": 3}', 'part "fall" is not a list'),
    ('{"reward": {}, "fall": {"fall_steps": 2, "height": 1}}', "unknown settings of the fall: 'height'"),
    ('{"reward": {}, "fall": {"lowest_height": 1%s}}' % ("0" * 400), "lowest_height must be a finite number"),
    ("[" * 60_000, "recursion"),
    ('{"reward": {}, "fall": {"fall_steps": 0}}', "fall_steps must be at least 1"),
    ('{"reward": {}, "fall": {"largest_pitch": "high"}}', "largest_pitch must be a number"),
    ("x" * 100_001, "far too large"),
])
def test_a_wrong_settings_file_gives_a_clear_message(run, window, weights, content, message):
    biped.settings_file(weights).write_text(content)
    window(3)
    with pytest.raises(SystemExit, match=f"Could not read the settings file .*{message}"):
        run("render", "--weights", str(weights))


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


@pytest.fixture
def lesson(monkeypatch, tmp_path):
    """Your weights missing (checkpoints/ empty), the weights of the lesson in a temporary policies/."""
    monkeypatch.setattr(biped, "TRAINED", tmp_path / "checkpoints" / "policy.npz")
    folder = tmp_path / "policies"
    folder.mkdir()
    monkeypatch.setattr(biped, "LESSON", folder)
    monkeypatch.setattr(biped, "LESSON_WALK", folder / "walk.npz")
    return folder


def test_without_your_weights_the_walk_of_the_lesson_is_used(lesson, capsys):
    ppo.save_policy(ppo.Policy(biped_env.OBS_DIM, biped_env.ACTION_DIM), lesson / "walk.npz")
    assert biped.find_weights() == lesson / "walk.npz"
    out = capsys.readouterr().out
    assert "policies/walk.npz" in out and "--weights policies/run.npz" in out
    assert biped.find_weights(lesson / "run.npz") == lesson / "run.npz"  # a choice is kept


def test_your_weights_come_before_those_of_the_lesson(lesson, capsys):
    ppo.save_policy(ppo.Policy(biped_env.OBS_DIM, biped_env.ACTION_DIM), lesson / "walk.npz")
    biped.TRAINED.parent.mkdir()
    ppo.save_policy(ppo.Policy(biped_env.OBS_DIM, biped_env.ACTION_DIM), biped.TRAINED)
    assert biped.find_weights() == biped.TRAINED
    assert "policies" not in capsys.readouterr().out


def test_results_about_the_weights_of_the_lesson_go_to_checkpoints(lesson, tmp_path):
    # The folder policies/ of the lesson stays as it was given: no evaluation or GIF is written there.
    assert biped.output_file(lesson / "run.npz", ".gif") == tmp_path / "checkpoints" / "run.gif"
    assert biped.output_file(lesson / "walk.npz", ".evaluation.txt") == tmp_path / "checkpoints" / "walk.evaluation.txt"
    assert biped.output_file(tmp_path / "mine" / "walk.at02.npz", ".gif") == tmp_path / "mine" / "walk.at02.gif"


@pytest.mark.parametrize("name", ["stand", "limp", "walk", "run", "fall", "foot-behind"])
def test_the_policies_of_the_lesson_can_be_read(name):
    # The real files of the lesson, with the settings of their training.
    path = biped.LESSON / f"{name}.npz"
    ppo.load_policy(path, biped_env.OBS_DIM, biped_env.ACTION_DIM)
    biped.rules_of(path)
    settings = json.loads(biped.settings_file(path).read_text())
    assert settings.get("saved_at", {}).get("percent") == (2.0 if name == "fall" else None)


def test_render_without_weights_gives_a_clear_message(run, monkeypatch, tmp_path):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(biped, "TRAINED", tmp_path / "none.npz")
    monkeypatch.setattr(biped, "LESSON_WALK", tmp_path / "policies" / "walk.npz")  # the lesson's removed too
    with pytest.raises(SystemExit, match="There are no weights yet.*python biped.py train --preset walk"):
        run("render")
    assert biped.find_weights(tmp_path / "other.npz") == tmp_path / "other.npz"


def test_the_weights_of_a_preset_are_named_when_yours_are_missing(run, monkeypatch, tmp_path):
    # After train --preset walk, the weights are checkpoints/walk.npz, not policy.npz.
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(biped, "TRAINED", tmp_path / "policy.npz")
    (tmp_path / "walk.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match=r"holds walk.npz.*--weights checkpoints/walk.npz.*--weights policies/walk.npz"):
        run("render")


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


# --- The mirror loss ---------------------------------------------------------

LEFT_ANGLES, RIGHT_ANGLES = [5, 6, 7], [8, 9, 10]


def fake_policy(columns, log_std=None):
    """A policy whose actions are columns of the observation: symmetric or not, as chosen."""
    log_std = torch.zeros(6) if log_std is None else torch.tensor(log_std)
    return SimpleNamespace(actor=lambda obs: obs[..., columns], log_std=log_std.requires_grad_())


SYMMETRIC = LEFT_ANGLES + RIGHT_ANGLES  # each leg answers with its own angles: the mirror answers in mirror
LEFT_ONLY = LEFT_ANGLES + LEFT_ANGLES  # both legs follow the left one


def test_a_symmetric_policy_has_no_mirror_gap_nor_loss():
    obs = torch.randn(64, 17, generator=torch.Generator().manual_seed(0))
    policy = fake_policy(SYMMETRIC, [-1.0, -2.0, -0.5, -1.0, -2.0, -0.5])
    assert biped.mirror_gap(policy, obs) == 0
    assert biped.mirror_loss(policy, obs) == 0


def test_the_mirror_gap_is_in_noise_widths():
    obs = torch.zeros(2, 17)
    obs[:, RIGHT_ANGLES] = torch.tensor([0.1, 0.2, 0.3])
    # The gap of each motor: the angle of the right joint (the left ones are 0); a noise of 0.1.
    policy = fake_policy(LEFT_ONLY, [math.log(0.1)] * 6)
    assert torch.isclose(biped.mirror_gap(policy, obs), torch.tensor(2.0))  # (1 + 2 + 3) x 2 / 6
    assert torch.isclose(biped.mirror_loss(policy, obs), torch.tensor((0.01 + 0.04 + 0.09) * 2 / (2 * 0.01)))


def test_the_mirror_loss_asks_the_same_noise_for_both_legs():
    obs = torch.randn(8, 17, generator=torch.Generator().manual_seed(0))
    policy = fake_policy(SYMMETRIC, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert torch.isclose(biped.mirror_loss(policy, obs), torch.tensor(2.0))  # (0 - 1)^2 + (1 - 0)^2
    # The gap of the actions does not change the noise: only its own part does.
    policy = fake_policy(LEFT_ONLY)
    biped.mirror_loss(policy, obs).backward()
    assert (policy.log_std.grad == 0).all()


def test_the_mirror_loss_teaches_a_policy_to_act_alike_with_both_legs():
    torch.manual_seed(0)
    policy = ppo.Policy(biped_env.OBS_DIM, biped_env.ACTION_DIM)
    with torch.no_grad():
        policy.log_std.copy_(torch.tensor([-0.5, -1.0, -1.5, -1.5, -1.0, -0.5]))
    obs = torch.randn(256, 17)
    before = biped.mirror_gap(policy, obs)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for _ in range(600):
        optimizer.zero_grad()
        biped.mirror_loss(policy, obs).backward()
        optimizer.step()
    assert biped.mirror_gap(policy, obs) < before / 5
    noise = policy.log_std.detach()
    assert (noise - biped_env.mirror_action(noise)).abs().max() < 0.2  # 1.0 at the start


def test_the_mirror_term_at_weight_0_only_measures(tmp_path):
    torch.set_num_threads(1)
    settings = dataclasses.replace(biped.SETTINGS, steps_per_collection=8, batches=2)

    def trained(extra_loss=None):
        env = FakeEnv(8, 0, None, None, None)
        return ppo.to_arrays(ppo.train(env, settings, 3 * 8 * 8, seed=0, report=lambda line: None,
                                       extra_loss=extra_loss))

    gaps = []
    plain, measured = trained(), trained(biped.mirror_term(0.0, gaps))
    assert all(np.array_equal(plain[name], measured[name]) for name in plain)  # the same weights, to the last digit
    assert len(gaps) == 3 * settings.epochs * 2 and all(gap > 0 for gap in gaps)
    pulled = trained(biped.mirror_term(1.0, []))
    assert not np.array_equal(plain["actor_w_0"], pulled["actor_w_0"])


def test_the_mirror_weight_is_a_setting_of_the_training(run, presets, tmp_path):
    run(*train_options(tmp_path))
    saved = json.loads((tmp_path / "policy.json").read_text())
    assert saved["mirror"] == {"mirror_weight": 0.0}
    rows = rows_of(tmp_path / "policy.csv")[1]
    assert all(float(row["mirror_gap"]) > 0 for row in rows)  # measured, even without the loss
    run(*train_options(tmp_path, "--mirror-weight", "0.5"))
    assert json.loads((tmp_path / "policy.json").read_text())["mirror"] == {"mirror_weight": 0.5}
    assert "mirror: mirror_weight=0.5" in rows_of(tmp_path / "policy.csv")[0]
    presets("alike", {**SMALL, "mirror": {"mirror_weight": 2}})
    run("train", "--preset", "alike")
    assert json.loads((tmp_path / "checkpoints" / "alike.json").read_text())["mirror"] == {"mirror_weight": 2}


@pytest.mark.parametrize("option, message", [
    (["--mirror-weight", "-1"], "mirror_weight cannot be negative"),
    (["--mirror-weight", "inf"], "mirror_weight must be a finite number"),
    (["--mirror-weight", "nan"], "mirror_weight must be a finite number"),
])
def test_an_impossible_mirror_weight_is_refused(run, tmp_path, option, message):
    with pytest.raises(SystemExit, match=message):
        run(*train_options(tmp_path, *option))


def test_settings_saved_before_the_mirror_part_still_read(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"seed": 1, "ppo": {}, "reward": {}, "fall": {}, "start": {"mirror_share": 0.5}}))
    settings = biped.read_settings(path)
    assert settings["mirror"] == biped.MirrorSettings() and settings["start"].mirror_share == 0.5
