"""The robot: biped.xml is what the lesson says it is."""

from pathlib import Path

import mujoco
import pytest

MODEL = Path(__file__).resolve().parent.parent / "biped.xml"


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL))


def test_the_biped_has_six_motors_and_three_free_directions(model):
    assert (model.nu, model.nv) == (6, 9)
    # The motors are in the order of the joints they drive, after the three of the pelvis.
    assert [int(joint) for joint in model.actuator_trnid[:, 0]] == [3, 4, 5, 6, 7, 8]


def test_both_feet_touch_the_ground_when_the_biped_stands(model):
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data, 40)  # 0.2 s: its weight presses the feet on the ground
    touching = {model.geom(geom).name for contact in data.contact for geom in contact.geom}
    assert touching == {"ground", "left_foot", "right_foot"}


def test_the_two_legs_are_the_same_apart_from_their_side(model):
    for part in ("thigh", "shin", "foot"):
        left, right = model.body(f"left_{part}"), model.body(f"right_{part}")
        assert left.mass == right.mass
        assert left.pos[[0, 2]].tolist() == right.pos[[0, 2]].tolist()
        assert left.pos[1] == -right.pos[1]
