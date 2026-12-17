"""Test of make_gif.py. Heavy: it draws with EGL, like the lesson on a computer without a screen."""

import os
import subprocess
import sys

import pytest
from PIL import Image, ImageSequence

from pendulum import HERE, REFERENCE


def make_gif(*options):
    # In a process of its own: MUJOCO_GL must be chosen before mujoco is loaded.
    environment = {name: value for name, value in os.environ.items() if name not in ("DISPLAY", "MUJOCO_GL")}
    command = [sys.executable, "make_gif.py", "--weights", str(REFERENCE), *map(str, options)]
    return subprocess.run(command, cwd=HERE, env=environment, capture_output=True, text=True)


@pytest.mark.heavy
def test_the_gif_lasts_8_seconds_and_stays_small(tmp_path):
    out = tmp_path / "new" / "swing.gif"
    result = make_gif("--out", out)
    assert result.returncode == 0, result.stderr
    assert out.stat().st_size < 2 * 2**20  # 2 MB, the limit of the repository
    with Image.open(out) as gif:
        assert gif.size == (320, 320)
        # Two identical pictures are merged into one shown for longer: hence the durations.
        assert sum(picture.info["duration"] for picture in ImageSequence.Iterator(gif)) == 8000


def test_another_kind_of_file_is_refused(tmp_path):
    result = make_gif("--out", tmp_path / "swing.mp4")
    assert result.returncode == 1 and "must end with .gif" in result.stderr
