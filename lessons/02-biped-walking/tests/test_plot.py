"""Tests of plot.py: the curves of a training and of an episode, drawn into files."""

import math

import pytest
import torch

import biped
import biped_env as benv
import evaluate
import plot
import ppo

HEADER = ("update,updates,steps,mean_reward,failed,noise,saturated,batches_used,actor_loss,critic_loss,"
          "falls,time_limits,diverged,actions,episode_length,seconds")


def write_log(path, *rows, robots=1024):
    """A log as python biped.py train writes it: the settings, then the table.
    Each row: (steps, mean_reward, falls, time_limits); 64 actions of each robot per row."""
    lines = [f"# seed=0 steps=196608 num_envs={robots} | reward: alive_points=0.5", HEADER]
    for number, (steps, reward, falls, limits) in enumerate(rows, start=1):
        lines.append(f"{number},3,{steps},{reward},{falls},0.6,0.0,1.0,0.0,0.0,{falls},{limits},0,{64 * robots},1,1.0")
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def command(monkeypatch, tmp_path):
    """Run plot.py with some arguments; your files (checkpoints/) in a temporary folder."""
    monkeypatch.setattr(plot, "TRAINED", tmp_path / "policy.npz")
    monkeypatch.setattr(biped, "TRAINED", tmp_path / "policy.npz")
    monkeypatch.setattr(biped, "LESSON_WALK", tmp_path / "policies" / "walk.npz")  # no weights of the lesson either

    def run_command(*arguments):
        monkeypatch.setattr("sys.argv", ["plot.py", *arguments])
        plot.main()

    return run_command


def is_a_picture(path):
    return path.read_bytes().startswith(b"\x89PNG")  # the first bytes of every PNG file


def test_the_curves_of_a_training(tmp_path):
    log = write_log(tmp_path / "policy.csv", (64, 0.5, 30, 10), (128, 1.5, 0, 0), (192, 2.0, 0, 8), robots=1)
    curves = plot.training_curves(plot.read_log(log))
    assert curves["millions of actions"] == pytest.approx([0.000064, 0.000128, 0.000192])
    assert curves["mean reward per action"] == [0.5, 1.5, 2.0]
    falls = curves["episodes ended by a fall (%)"]
    assert falls[0] == 75 and math.isnan(falls[1]) and falls[2] == 0  # no episode ended: not defined
    # One robot: 64 actions per row, 13 rows make 16 s. All the actions so far, shared between the ends.
    assert curves["episode length (s)"] == pytest.approx([64 / 40 * 0.02, 128 / 40 * 0.02, 192 / 48 * 0.02])


def test_a_log_with_the_mirror_gap_is_drawn_the_same(tmp_path):
    rows = (64, 0.5, 30, 10), (128, 1.5, 0, 0)
    plain = write_log(tmp_path / "plain.csv", *rows)
    lines = write_log(tmp_path / "mirror.csv", *rows).read_text().splitlines()
    with_gap = [lines[0], lines[1] + ",mirror_gap"] + [line + ",8.5" for line in lines[2:]]
    (tmp_path / "mirror.csv").write_text("\n".join(with_gap) + "\n")
    # repr: nan is not equal to itself, its text is.
    assert repr(plot.training_curves(plot.read_log(tmp_path / "mirror.csv"))) == repr(
        plot.training_curves(plot.read_log(plain)))

def test_the_length_of_episodes_that_end_together(tmp_path):
    # 1024 robots fell together: they all end every 16.64 s (13 rows of 64 actions), at the same moment.
    rows = [(64 * 1024 * (i + 1), 2.0, 0, 1024 if i % 13 == 12 else 0) for i in range(39)]
    curves = plot.training_curves(plot.read_log(write_log(tmp_path / "policy.csv", *rows)))
    # Row by row, most rows see no end; over 13 rows, each of them sees one end per robot.
    assert curves["episode length (s)"][12:] == pytest.approx([13 * 64 * 0.02] * 27)
    assert all(math.isnan(length) for length in curves["episode length (s)"][:12])


def test_the_training_is_drawn_next_to_its_log(command, tmp_path, capsys):
    write_log(tmp_path / "policy.csv", (65536, 0.5, 30, 10), (131072, 1.5, 2, 8))
    command()
    assert is_a_picture(tmp_path / "policy.training.png")
    assert f"Written: {tmp_path / 'policy.training.png'}" in capsys.readouterr().out
    other = write_log(tmp_path / "other.csv", (65536, 0.5, 30, 10))
    command("--log", str(other), "--out", str(tmp_path / "mine.png"))
    assert is_a_picture(tmp_path / "mine.png")


def test_the_picture_goes_into_a_folder_that_does_not_exist_yet(command, tmp_path):
    # As the page gives it, from a copy of the lesson without checkpoints/: --out checkpoints/walk.training.png.
    log = write_log(tmp_path / "walk.csv", (65536, 0.5, 30, 10))
    command("--log", str(log), "--out", str(tmp_path / "checkpoints" / "walk.training.png"))
    assert is_a_picture(tmp_path / "checkpoints" / "walk.training.png")


@pytest.mark.parametrize("content, message", [
    ("", "is not a log of python biped.py train"),
    ("update,steps\n1,2\n", "is not a log of python biped.py train"),
    (f"# seed=0\n{HEADER}\n", "has no line of results yet"),
    ("# seed=0\nupdate,steps\n1,2\n", "lacks the columns mean_reward, falls, time_limits, diverged, actions"),
    (f"# seed=0\n{HEADER}\n1,3,65536,2.0,0,0.6,0,1,0,0,0,0,0,65536,50,1.0\n", "do not give num_envs"),
    (f"# num_envs=0\n{HEADER}\n1,3,65536,2.0,0,0.6,0,1,0,0,0,0,0,65536,50,1.0\n", "not a number: num_envs=0"),
    (f"# num_envs=8\n{HEADER}\n1,3,65536,high,0,0.6,0,1,0,0,0,0,0,65536,50,1.0\n", "not a number"),
    (f"# num_envs=8\n{HEADER}\n1,3,65536\n", "not a number"),
    (b"\xff\xfe", "Could not read the log"),
    (f"# num_envs=8\n{HEADER}\n1,3,65536,2.0,0,0.6,0,1,0,0,0,0,0,0,50,1.0\n", "not a number: actions=0"),
    (f"# num_envs=8\n{HEADER}\n1,3,65536,nan,0,0.6,0,1,0,0,0,0,0,512,50,1.0\n", "not a number: nan or infinity"),
])
def test_a_wrong_log_gives_a_clear_message(command, tmp_path, content, message):
    log = tmp_path / "policy.csv"
    log.write_bytes(content) if isinstance(content, bytes) else log.write_text(content)
    with pytest.raises(SystemExit, match=message):
        command()


def test_without_a_log_the_command_says_to_train(command):
    with pytest.raises(SystemExit, match="Log not found: .*Train the biped first.*--log results/walk.csv"):
        command()


def test_without_a_log_the_command_names_the_log_of_a_preset(command):
    # After train --preset walk, the log is checkpoints/walk.csv, not policy.csv.
    with pytest.raises(SystemExit, match=r"--preset walk.*--log checkpoints/walk\.csv"):
        command()


def made_up_episode(actions, fell=False):
    """One episode: the robot goes forward at 1 m/s, the pelvis 5 cm low, the left foot lifted 10 cm."""
    positions = benv.episode_start(0).repeat(benv.EPISODE_STEPS, 1, 1)
    positions[:, 0, benv.X] = torch.arange(benv.EPISODE_STEPS) * benv.ACTION_SECONDS
    positions[:, 0, benv.Z] = -0.05
    valid = torch.zeros(benv.EPISODE_STEPS, 1, dtype=torch.bool)
    valid[:actions] = True
    return evaluate.Episodes(positions, valid, torch.zeros(1), torch.tensor([fell]))


def test_the_curves_of_an_episode():
    curves = plot.episode_curves(made_up_episode(800), seconds=4.0)
    assert len(curves["time (s)"]) == 201  # 0 to 4 s, every 20 ms
    assert curves["time (s)"][-1].item() == pytest.approx(4.0)
    assert math.isnan(curves["forward speed (m/s)"][0]) and curves["forward speed (m/s)"][1:].tolist() == \
        pytest.approx([1.0] * 200, rel=1e-4)
    assert curves["height of the pelvis (m)"].tolist() == pytest.approx([benv.STANDING_HEIGHT - 0.05] * 201)
    _, feet = benv.feet_of(made_up_episode(800).positions[:201, 0])
    assert torch.equal(curves["left foot (m)"], feet[:, 0]) and torch.equal(curves["right foot (m)"], feet[:, 1])
    # An episode that ends sooner is drawn until its end only.
    assert len(plot.episode_curves(made_up_episode(60, fell=True), seconds=4.0)["time (s)"]) == 60


@pytest.fixture
def weights(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "policy.npz"
    ppo.save_policy(ppo.Policy(benv.OBS_DIM, benv.ACTION_DIM), path)
    return path


def test_an_episode_is_played_with_the_rules_of_the_training_and_drawn(command, weights, monkeypatch, tmp_path):
    asked = []

    def play_native(act, seeds, reward, fall):
        asked.append((seeds, reward, fall))
        return made_up_episode(800)

    monkeypatch.setattr(evaluate, "play_native", play_native)
    weights.with_suffix(".json").write_text('{"reward": {"alive_points": 1.0}, "fall": {"fall_steps": 5}}')
    command("--episode", "3")
    assert asked == [(range(3, 4), benv.RewardSettings(alive_points=1.0), benv.FallSettings(fall_steps=5))]
    assert is_a_picture(tmp_path / "policy.episode3.png")
    command("--episode", "0", "--seconds", "16", "--weights", str(weights), "--out", str(tmp_path / "all.png"))
    assert is_a_picture(tmp_path / "all.png")


@pytest.mark.parametrize("arguments, message", [
    (["--episode", "0"], "There are no weights yet"),
    (["--episode", "0", "--weights", "missing.npz"], "Weights file not found"),
])
def test_an_episode_needs_weights(command, arguments, message):
    with pytest.raises(SystemExit, match=message):
        command(*arguments)


@pytest.mark.parametrize("arguments", [
    ["--weights", "policy.npz"],  # weights, but no episode
    ["--episode", "0", "--log", "policy.csv"],
    ["--episode", "-1"],
    ["--episode", "0", "--seconds", "0"],
    ["--episode", "0", "--seconds", "17"],
    ["--episode", "0", "--seconds", "nan"],
    ["--episode", "0", "--seconds", "0.01"],  # less than one action
])
def test_options_that_do_not_go_together_or_impossible_values_are_refused(command, arguments, capsys):
    with pytest.raises(SystemExit) as stop:
        command(*arguments)
    assert stop.value.code == 2 and "error:" in capsys.readouterr().err


@pytest.mark.parametrize("arguments", [["--out", "policy.npz"], ["--episode", "0", "--out", "walk.gif"]])
def test_the_picture_must_be_a_png_file(command, tmp_path, arguments):
    write_log(tmp_path / "policy.csv", (65536, 0.5, 30, 10))
    arguments = [str(tmp_path / a) if a.endswith((".npz", ".gif")) else a for a in arguments]
    with pytest.raises(SystemExit, match="The picture must end with .png"):
        command(*arguments)
    assert not (tmp_path / "policy.npz").exists()
