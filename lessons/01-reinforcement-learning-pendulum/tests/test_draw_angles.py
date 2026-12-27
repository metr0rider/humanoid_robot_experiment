"""Test of draw_angles.py. The picture is heavy: it draws with EGL, like make_gif.py."""

import os
import subprocess
import sys

import pytest
from PIL import Image

from draw_angles import observation_at
from pendulum import HERE


def draw(*options):
    # In a process of its own: MUJOCO_GL must be chosen before mujoco is loaded.
    environment = {name: value for name, value in os.environ.items() if name not in ("DISPLAY", "MUJOCO_GL")}
    command = [sys.executable, "draw_angles.py", *map(str, options)]
    return subprocess.run(command, cwd=HERE, env=environment, capture_output=True, text=True)


def test_the_observations_written_on_the_picture():
    assert observation_at(0) == pytest.approx([0, 1, 0], abs=1e-6)
    assert observation_at(90) == pytest.approx([1, 0, 0], abs=1e-6)
    assert observation_at(180) == pytest.approx([0, -1, 0], abs=1e-6)


@pytest.mark.heavy
def test_the_picture_is_drawn(tmp_path):
    out = tmp_path / "new" / "angles.png"
    result = draw("--out", out)
    assert result.returncode == 0, result.stderr
    with Image.open(out) as picture:
        assert picture.size == (900, 380)


def test_another_kind_of_file_is_refused(tmp_path):
    result = draw("--out", tmp_path / "angles.jpg")
    assert result.returncode == 1 and "must end with .png" in result.stderr
