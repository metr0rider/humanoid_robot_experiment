"""The motorized pendulum of lesson 01 moves like the first model of the project.

Lesson 01 has its own copy of models/pendule_motorise.xml (D-009), with names
in English and without the end stop. This comparison is here, not in the
lesson, because a lesson reads nothing outside its own folder.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
ORIGINAL = ROOT / "models" / "pendule_motorise.xml"
LESSON = ROOT / "lessons" / "01-reinforcement-learning-pendulum" / "motorized_pendulum.xml"


def swing(path: Path, torques: np.ndarray) -> np.ndarray:
    """The angle of the pendulum after each physics step, started at 1 rad."""
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    data.qpos[0] = 1.0
    angles = []
    for torque in torques:
        data.ctrl[0] = torque
        mujoco.mj_step(model, data)
        angles.append(data.qpos[0])
    return np.array(angles)


def test_lesson_pendulum_moves_like_the_original():
    # Same masses, inertia, friction, gravity and motor give the same movement.
    # The torque goes up to 3 N·m, so the limit of 2 N·m is compared too.
    torques = 3 * np.sin(np.arange(1000) * 0.002 * 7)
    original = swing(ORIGINAL, torques)
    # Away from its end stop (3.14 rad), otherwise the two models must differ.
    assert 1 < np.abs(original).max() < 2.5
    assert swing(LESSON, torques) == pytest.approx(original, abs=1e-9)


def test_lesson_pendulum_has_no_end_stop_and_english_names():
    model = mujoco.MjModel.from_xml_path(str(LESSON))
    assert (model.nq, model.nv, model.nu) == (1, 1, 1)
    assert not model.joint("pivot").limited[0]
    assert model.actuator("motor").ctrlrange.tolist() == [-2, 2]
    assert [model.body(i).name for i in range(model.nbody)] == ["world", "bar", "ball"]
