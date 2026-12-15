"""Runs the tests of every lesson, each in its own pytest process (D-020).

A lesson is standalone: run in its own process, with its own pytest.ini, its
tests import its own code even when another lesson has files of the same name.
So "python -m pytest" at the root is still the only command to remember.
"""

import subprocess
import sys
from pathlib import Path

import pytest

LESSONS = Path(__file__).resolve().parent.parent / "lessons"
NO_TESTS_COLLECTED = 5  # pytest exit code when a lesson has no test of this kind


def lesson_folders() -> list[Path]:
    """Every lesson folder; folders starting with '_' (the template) are not lessons."""
    return sorted(p for p in LESSONS.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))


def failed_lessons(*options: str) -> list[str]:
    """Run pytest in each lesson; return the output of those that failed."""
    failures = []
    for lesson in lesson_folders():
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *options],
            cwd=lesson,
            capture_output=True,
            text=True,
        )
        if result.returncode not in (0, NO_TESTS_COLLECTED):
            failures.append(f"{lesson.name}:\n{result.stdout}{result.stderr}")
    return failures


def test_quick_tests_of_every_lesson_pass():
    assert failed_lessons() == []


@pytest.mark.heavy
def test_heavy_tests_of_every_lesson_pass():
    assert failed_lessons("-m", "heavy") == []
