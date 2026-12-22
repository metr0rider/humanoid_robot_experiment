"""Tests of make_gif.py. It runs in a process of its own, as on a computer without a
screen: MUJOCO_GL must be chosen before mujoco is loaded. Heavy: it draws with EGL."""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageSequence

import biped_env
import ppo
from biped import HERE

# Weights measured during the port of the biped (documentation/features/portage-bipede.md): a robot that walks.
WALKER = HERE.parents[1] / "documentation" / "features" / "portage-bipede" / "time-limit" / "seed1.npz"


def make_gif(*options):
    environment = {name: value for name, value in os.environ.items()
                   if name not in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL")}
    command = [sys.executable, "make_gif.py", *map(str, options)]
    return subprocess.run(command, cwd=HERE, env=environment, capture_output=True, text=True)


def durations(path: Path) -> list[int]:
    """How long each picture of a GIF is shown, in milliseconds."""
    with Image.open(path) as gif:
        assert gif.size == (400, 225)
        return [picture.info["duration"] for picture in ImageSequence.Iterator(gif)]


@pytest.mark.heavy
def test_the_gif_of_a_walk_lasts_8_seconds_and_stays_small(tmp_path):
    if not WALKER.is_file():
        pytest.skip("the weights of the port are not in this copy")
    out = tmp_path / "new" / "walk.gif"
    result = make_gif("--weights", WALKER, "--out", out)
    assert result.returncode == 0, result.stderr
    assert "episode 0: no fall" in result.stdout
    assert out.stat().st_size < 2 * 2**20  # 2 MB, the limit of the repository
    # Two identical pictures are merged into one shown for longer: only the total is known.
    assert sum(durations(out)) == 8000


@pytest.mark.heavy
def test_the_gif_stops_at_the_fall(tmp_path):
    # Networks that have learned nothing: the robot falls within a few seconds.
    torch.manual_seed(0)
    weights = tmp_path / "policy.npz"
    ppo.save_policy(ppo.Policy(biped_env.OBS_DIM, biped_env.ACTION_DIM), weights)
    out = tmp_path / "fall.gif"
    result = make_gif("--weights", weights, "--out", out, "--seconds", 16, "--seed", 2)
    assert result.returncode == 0, result.stderr
    assert "episode 2: fell after" in result.stdout
    actions = round(float(result.stdout.split("fell after ")[1].split(" s")[0]) / 0.02)
    # A picture every 2 actions (40 ms) before the fall, and one of the fall.
    assert sum(durations(out)) == 40 * (math.ceil(actions / 2) + 1)


@pytest.mark.heavy
def test_the_gif_takes_the_name_of_the_weights(tmp_path):
    # The weights of --preset run are checkpoints/run.npz: their GIF is checkpoints/run.gif.
    weights = tmp_path / "run.npz"
    ppo.save_policy(ppo.Policy(biped_env.OBS_DIM, biped_env.ACTION_DIM), weights)
    result = make_gif("--weights", weights, "--seconds", 0.1)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "run.gif").is_file() and f"GIF written: {tmp_path / 'run.gif'}" in result.stdout


@pytest.mark.parametrize("options, message", [
    (["--out", "walk.mp4"], "must end with .gif"),
    (["--weights", "missing.npz"], "Weights file not found"),
    (["--seconds", "0"], "must be at least 0.02 (one action) and at most 16"),
    (["--seconds", "0.005"], "must be at least 0.02 (one action) and at most 16"),
    (["--seed", "-1"], "must be between 0"),
])
def test_wrong_options_give_a_clear_message(tmp_path, options, message):
    result = make_gif(*[option.replace("walk.mp4", str(tmp_path / "walk.mp4")) for option in options])
    assert result.returncode != 0 and message in result.stderr
