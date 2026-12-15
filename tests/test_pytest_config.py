"""Tests of the pytest settings: the root pytest.ini and the lesson one (D-020).

Each lesson is tested in its own pytest process, with the pytest.ini of the
lesson template. These tests build small repositories in a temporary folder,
run pytest there and read its summary. No JAX or GPU is needed.
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LESSON_SETTINGS = ROOT / "lessons" / "_template" / "pytest.ini"

PASSING_TEST = "def test_ok():\n    assert True\n"
FAILING_TEST = "def test_broken():\n    assert False\n"
HEAVY_TEST = "import pytest\n\n\n@pytest.mark.heavy\ndef test_slow():\n    assert True\n"


def run_pytest(folder: Path, *options: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *options],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=120,
    )


def make_lesson(lessons: Path, name: str, value: str) -> Path:
    """A lesson with its own env.py and a test that imports it."""
    lesson = lessons / name
    (lesson / "tests").mkdir(parents=True)
    shutil.copy(LESSON_SETTINGS, lesson / "pytest.ini")
    (lesson / "env.py").write_text(f"VALUE = {value!r}\n")
    (lesson / "tests" / "test_env.py").write_text(
        f"import env\n\n\ndef test_uses_this_lesson_code():\n    assert env.VALUE == {value!r}\n"
    )
    return lesson


def test_each_lesson_tests_its_own_code(tmp_path):
    # Two lessons with a module and a test file of the same name, as happens
    # when code is copied from one lesson to the next.
    # Each is run from outside its folder ("python -m pytest lessons/NN-name"),
    # so only the lesson's pytest.ini (pythonpath = .) makes "import env" work.
    for name, value in (("00-first", "first"), ("01-second", "second")):
        lesson = make_lesson(tmp_path / "lessons", name, value)
        result = run_pytest(tmp_path, str(lesson))
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 passed" in result.stdout


def test_heavy_lesson_tests_run_only_when_asked(tmp_path):
    lesson = make_lesson(tmp_path, "00-first", "first")
    (lesson / "tests" / "test_training.py").write_text(HEAVY_TEST)

    quick = run_pytest(lesson)
    heavy = run_pytest(lesson, "-m", "heavy")

    assert "1 passed, 1 deselected" in quick.stdout, quick.stdout
    assert "1 passed, 1 deselected" in heavy.stdout, heavy.stdout
    assert "test_slow" not in quick.stdout


def test_root_settings_collect_only_the_root_tests(tmp_path):
    shutil.copy(ROOT / "pytest.ini", tmp_path / "pytest.ini")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_root.py").write_text(PASSING_TEST)
    # A failing lesson test must not be collected by the root run: lessons are
    # run by tests/test_lessons_run.py, each in its own process.
    broken = tmp_path / "lessons" / "00-first" / "tests"
    broken.mkdir(parents=True)
    (broken / "test_env.py").write_text(FAILING_TEST)

    result = run_pytest(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
