"""Tests of plot.py: the learning curve of a training, drawn into a file."""

from pathlib import Path

import pytest

import plot

LESSON = Path(plot.__file__).parent

HEADER = "update,updates,steps,mean_reward,failed,noise,saturated,batches_used,actor_loss,critic_loss,seconds"


def write_log(path, *rows):
    """A log as python pendulum.py train writes it: the settings, then the table.
    Each row: (steps, mean_reward, noise)."""
    lines = ["# start=anywhere seed=1 steps=196608 num_envs=1024 | PyTorch 2.15.0, MuJoCo 3.17.0", HEADER]
    for number, (steps, reward, noise) in enumerate(rows, start=1):
        lines.append(f"{number},{len(rows)},{steps},{reward},0,{noise},0.0,1.0,0.0,0.0,1.0")
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def command(monkeypatch, tmp_path):
    """Run plot.py with some arguments; your files (checkpoints/) in a temporary folder."""
    monkeypatch.setattr(plot, "TRAINED", tmp_path / "policy.npz")

    def run_command(*arguments):
        monkeypatch.setattr("sys.argv", ["plot.py", *arguments])
        plot.main()

    return run_command


def is_a_picture(path):
    return path.read_bytes().startswith(b"\x89PNG")  # the first bytes of every PNG file


def test_the_curves_of_a_training(tmp_path):
    log = write_log(tmp_path / "policy.csv", (65536, 0.29, 0.61), (131072, 0.45, 0.55), (196608, 0.89, 0.16))
    curves = plot.training_curves(plot.read_log(log))
    assert curves == {
        "millions of actions": pytest.approx([0.065536, 0.131072, 0.196608]),
        "mean reward per action": [0.29, 0.45, 0.89],
        "noise of the actions": [0.61, 0.55, 0.16],
    }


def test_the_training_is_drawn_next_to_its_log(command, tmp_path, capsys):
    write_log(tmp_path / "policy.csv", (65536, 0.29, 0.61), (131072, 0.45, 0.55))
    command()
    assert is_a_picture(tmp_path / "policy.training.png")
    assert f"Written: {tmp_path / 'policy.training.png'}" in capsys.readouterr().out
    other = write_log(tmp_path / "other.csv", (65536, 0.29, 0.61))
    command("--log", str(other), "--out", str(tmp_path / "mine.png"))
    assert is_a_picture(tmp_path / "mine.png")


def test_the_log_of_the_lesson_is_drawn():
    curves = plot.training_curves(plot.read_log(LESSON / "results" / "training.csv"))
    assert len(curves["millions of actions"]) == 305  # the 305 updates of the reference training
    assert curves["millions of actions"][-1] == pytest.approx(19.98848)


@pytest.mark.parametrize("content, message", [
    ("", "is not a log of python pendulum.py train"),
    ("update,steps\n1,2\n", "is not a log of python pendulum.py train"),
    (f"# seed=0\n{HEADER}\n", "has no line of results yet"),
    ("# seed=0\nupdate,steps\n1,2\n", "lacks the columns mean_reward, noise"),
    (f"# seed=0\n{HEADER}\n1,3,65536,high,0,0.6,0,1,0,0,1.0\n", "not a number"),
    (f"# seed=0\n{HEADER}\n1,3,65536\n", "not a number"),
    (f"# seed=0\n{HEADER}\n1,3,65536,nan,0,0.6,0,1,0,0,1.0\n", "not a number: nan or infinity"),
    (b"\xff\xfe", "Could not read the log"),
])
def test_a_wrong_log_gives_a_clear_message(command, tmp_path, content, message):
    log = tmp_path / "policy.csv"
    log.write_bytes(content) if isinstance(content, bytes) else log.write_text(content)
    with pytest.raises(SystemExit, match=message):
        command()


def test_without_a_log_the_command_says_to_train(command):
    with pytest.raises(SystemExit, match="Log not found: .*Train the pendulum first.*--log results/training.csv"):
        command()


def test_the_picture_must_be_a_png_file(command, tmp_path):
    write_log(tmp_path / "policy.csv", (65536, 0.29, 0.61))
    with pytest.raises(SystemExit, match="The picture must end with .png"):
        command("--out", str(tmp_path / "policy.npz"))
    assert not (tmp_path / "policy.npz").exists()


def test_the_picture_goes_into_a_folder_that_does_not_exist_yet(command, tmp_path):
    # As the page gives it, from a fresh clone, without checkpoints/: --out checkpoints/training.png.
    log = write_log(tmp_path / "training.csv", (65536, 0.29, 0.61))
    command("--log", str(log), "--out", str(tmp_path / "checkpoints" / "training.png"))
    assert is_a_picture(tmp_path / "checkpoints" / "training.png")


def test_a_picture_that_cannot_be_written_gives_a_clear_message(command, tmp_path):
    write_log(tmp_path / "policy.csv", (65536, 0.29, 0.61))
    with pytest.raises(SystemExit, match="Could not write the picture"):
        command("--out", str(tmp_path / "policy.csv" / "curve.png"))  # a file where a folder should be
