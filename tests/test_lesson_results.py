"""The settings of trainings kept in documentation/ still read with the code of lesson 02.

The gallery of behaviours (documentation/features/galerie-comportements.md) kept
the settings files of its tries, some written before the code had a "mirror"
part. This test is here, not in the lesson, because a lesson reads nothing
outside its own folder.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LESSON = ROOT / "lessons" / "02-biped-walking"
KEPT = ROOT / "documentation" / "features" / "galerie-comportements"


def test_the_tries_kept_for_the_lesson_still_read(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(LESSON))
    import biped

    for name in "biped", "biped_env", "ppo":  # the other tests must not find them
        sys.modules.pop(name)
    for folder in "mirrored-starts", "mirrored-starts-symmetry-cost", "limping-walk":
        settings = biped.read_settings(KEPT / folder / "seed1.json")
        assert settings["mirror"] == biped.MirrorSettings()
    assert biped.read_settings(KEPT / "mirrored-starts" / "seed1.json")["start"].mirror_share == 0.5
