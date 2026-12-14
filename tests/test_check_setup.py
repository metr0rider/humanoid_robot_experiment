"""Tests for check_setup.py.

They run the script in a separate process, as a reader would, so that the
JAX platform can be forced with environment variables.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

# Without JAX, the script fails for another reason ("JAX is not installed"),
# and these tests would pass without proving anything.
pytest.importorskip("jax")

SCRIPT = Path(__file__).resolve().parent.parent / "check_setup.py"


def run_check_setup(extra_env: dict[str, str]) -> subprocess.CompletedProcess:
    env = {**os.environ, **extra_env}
    return subprocess.run(
        [sys.executable, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=300
    )


def assert_failed_cleanly(result: subprocess.CompletedProcess) -> None:
    assert result.returncode != 0
    assert "FAILED" in result.stdout
    assert "INSTALL.md" in result.stdout
    assert "OK:" not in result.stdout


def test_fails_clearly_without_gpu():
    # JAX_PLATFORMS=cpu hides the GPU from JAX, like a machine without CUDA.
    result = run_check_setup({"JAX_PLATFORMS": "cpu"})

    assert_failed_cleanly(result)
    assert "does not see any GPU" in result.stdout


def test_fails_clearly_when_gpu_backend_cannot_start():
    # Asking for CUDA while hiding every GPU makes JAX unable to start its
    # GPU backend, like a broken or mismatched CUDA plugin.
    result = run_check_setup({"JAX_PLATFORMS": "cuda", "CUDA_VISIBLE_DEVICES": ""})

    assert_failed_cleanly(result)
    assert "could not start its GPU backend" in result.stdout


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
