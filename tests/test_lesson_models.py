"""The robots of lessons 01 and 02 move like the first models of the project.

Lesson 01 has its own copy of models/pendule_motorise.xml (D-009), with names
in English and without the end stop. Lesson 02 has its own copy of
models/bipede.xml, with the solver settings of D-003 written in the file. These
comparisons are here, not in the lessons, because a lesson reads nothing
outside its own folder.
"""

import sys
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


BIPED_ORIGINAL = ROOT / "models" / "bipede.xml"
BIPED_LESSON = ROOT / "lessons" / "02-biped-walking" / "biped.xml"
BIPED_JOINTS = ["root_x", "root_z", "root_pitch",
                "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"]


def original_biped() -> mujoco.MjModel:
    """The first model, with the settings that jax-examples/biped/train_biped.py gives it after loading (D-003)."""
    model = mujoco.MjModel.from_xml_path(str(BIPED_ORIGINAL))
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = model.opt.ls_iterations = 10
    return model


def stumble(model: mujoco.MjModel, actions: np.ndarray) -> tuple[np.ndarray, int]:
    """The positions after each physics step, and the largest number of contacts at once."""
    data = mujoco.MjData(model)
    positions, contacts = [], 0
    for action in actions:
        data.ctrl[:] = action
        mujoco.mj_step(model, data)
        positions.append(data.qpos.copy())
        contacts = max(contacts, data.ncon)
    return np.array(positions), contacts


def test_lesson_biped_moves_like_the_original():
    # 2 seconds of random commands, each kept for 20 ms: the robot stands, stumbles and falls.
    # They go up to 1.5, so the limit of the motors is compared too.
    actions = np.repeat(np.random.default_rng(0).uniform(-1.5, 1.5, (100, 6)), 4, axis=0)
    original, contacts = stumble(original_biped(), actions)
    assert contacts > 4  # a foot touches with 4 corners at most: both feet touched together
    assert np.abs(original[:, 2]).max() > 0.7  # it really falls
    copy, _ = stumble(mujoco.MjModel.from_xml_path(str(BIPED_LESSON)), actions)
    assert copy == pytest.approx(original, abs=1e-9)


def test_lesson_biped_has_the_same_joints_motors_and_memory():
    original, copy = original_biped(), mujoco.MjModel.from_xml_path(str(BIPED_LESSON))
    assert [copy.joint(i).name for i in range(copy.njnt)] == BIPED_JOINTS
    assert [copy.actuator(i).name for i in range(copy.nu)] == BIPED_JOINTS[3:]
    # MuJoCo Warp keeps room for the contacts from these two numbers.
    assert (copy.njmax, copy.nconmax) == (original.njmax, original.nconmax)
    for name in ("jnt_range", "dof_damping", "dof_armature", "body_mass", "geom_friction", "actuator_gear",
                 "actuator_ctrlrange"):
        assert getattr(copy, name) == pytest.approx(getattr(original, name)), name


RECORDING = ROOT / "documentation" / "features" / "choix-pile" / "b" / "env_a_ref.npz"


@pytest.mark.heavy
def test_lesson_biped_follows_the_rules_of_the_jax_version(monkeypatch):
    # 60 actions recorded with the environment of jax-examples/biped/train_biped.py (JAX), that end with a fall.
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    monkeypatch.syspath_prepend(str(BIPED_LESSON.parent))
    import biped_env

    sys.modules.pop("biped_env")  # the other tests must not find it
    biped_env.start_gpu()
    recorded = np.load(RECORDING)
    env = biped_env.BipedEnv(2)
    env.positions.copy_(torch.tensor(recorded["qpos0"], device="cuda").expand(2, -1))
    observations, rewards, ends = [], [], []
    for action in recorded["raw"]:
        obs, reward, failed, timed_out, _ = env.step(torch.tensor(action, device="cuda").expand(2, -1))
        observations.append(obs[0].cpu().numpy())
        rewards.append(float(reward[0]))
        ends.append(bool(failed[0] | timed_out[0]))
    # The same end, at the same action, with the same penalty.
    assert ends == recorded["done"].tolist() and ends.index(True) > 30
    assert rewards[ends.index(True)] == pytest.approx(recorded["rew"][ends.index(True)], abs=0.5)
    assert rewards[ends.index(True)] < -9
    # The same beginning: later, the tiny gaps of each computation grow with the contacts.
    early = 30  # 0.6 s
    height_and_angles = [0, 1, 5, 6, 7, 8, 9, 10]
    gap = np.abs(np.array(observations) - recorded["obs"][1:])[:early]
    print(f"Largest gaps: angles {gap[:, height_and_angles].max():.1e}, speeds {gap.max():.1e}")
    assert gap[:, height_and_angles].max() < 5e-3
    assert np.abs(np.array(rewards) - recorded["rew"])[:early].max() < 5e-3
