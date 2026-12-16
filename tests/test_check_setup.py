"""Tests for check_setup.py.

They run the script in a separate process, as a reader would, so that the
GPU or the packages can be hidden with environment variables or options.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

# Without PyTorch, the script fails for another reason ("PyTorch is not
# installed"), and these tests would pass without proving anything.
pytest.importorskip("torch")

SCRIPT = Path(__file__).resolve().parent.parent / "check_setup.py"


def run_check_setup(extra_env: dict[str, str], python_options: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    env = {**os.environ, **extra_env}
    return subprocess.run(
        [sys.executable, *python_options, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=300
    )


def assert_failed_cleanly(result: subprocess.CompletedProcess) -> None:
    assert result.returncode != 0
    assert "FAILED" in result.stdout
    assert "INSTALL.md" in result.stdout
    assert "OK:" not in result.stdout
    # A clean failure is one FAILED line, not a Python error dumped on the reader.
    assert "Traceback" not in result.stderr


def test_fails_clearly_without_gpu():
    # An empty CUDA_VISIBLE_DEVICES hides every GPU from PyTorch and Warp,
    # like a machine without a usable NVIDIA GPU or driver.
    result = run_check_setup({"CUDA_VISIBLE_DEVICES": ""})

    assert_failed_cleanly(result)
    assert "FAILED: PyTorch does not see any GPU" in result.stdout


def test_fails_clearly_when_packages_are_missing():
    # python -S starts Python without its site-packages folder: none of the
    # installed packages can be found, like a virtual environment that was
    # not activated.
    result = run_check_setup({}, python_options=("-S",))

    assert_failed_cleanly(result)
    assert "FAILED: PyTorch is not installed" in result.stdout


def test_fails_clearly_when_rendering_backend_cannot_load():
    # MuJoCo loads its drawing backend when it is imported. An invalid backend
    # name fails there, on every machine, like a missing EGL library would.
    result = run_check_setup({"MUJOCO_GL": "not-a-backend"})

    assert_failed_cleanly(result)
    assert "Offscreen rendering failed (MUJOCO_GL=not-a-backend)" in result.stdout


def test_fails_clearly_when_rendering_cannot_draw():
    # GLFW draws through a window: with no display, MuJoCo imports fine but
    # fails when it starts drawing, inside the rendering check itself.
    result = run_check_setup({"MUJOCO_GL": "glfw", "DISPLAY": "", "WAYLAND_DISPLAY": ""})

    assert_failed_cleanly(result)
    assert "Offscreen rendering failed (MUJOCO_GL=glfw)" in result.stdout
