"""Reference without learning: how fast can the motorized pendulum swing up?

A controller written by hand pushes in the direction of the movement until the
pendulum has the energy to reach the top, then holds it there. Its time is the
reference for the success criterion of ppo-pendule.md.

Run from the root of the repository:
python documentation/features/ppo-pendule/swing_up_by_hand.py
"""

from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).resolve().parents[3] / "models" / "pendule_motorise.xml"
MAX_TORQUE = 2.0  # N·m, the limit of the motor
PHYSICS_STEPS = 10  # one action every 10 x 2 ms = 20 ms
EPISODE_SECONDS = 10
UPRIGHT = 0.2  # rad from the vertical


def angle_from_top(angle):
    """Distance to the vertical, between -pi and pi, whatever the number of turns."""
    return angle % (2 * np.pi) - np.pi


def load_model():
    """The pendulum without its end stop, which would hold it at the top."""
    xml = MODEL.read_text()
    assert 'range="-3.14 3.14"' in xml
    return mujoco.MjModel.from_xml_string(xml.replace('range="-3.14 3.14"', ""))


def upright_after(model, inertia, gravity_torque, angle, speed):
    """Time after which the pendulum stays upright until the end (None: never)."""
    data = mujoco.MjData(model)
    data.qpos[0], data.qvel[0] = angle, speed
    action_seconds = PHYSICS_STEPS * model.opt.timestep
    upright = []
    for _ in range(round(EPISODE_SECONDS / action_seconds)):
        angle, speed = data.qpos[0], data.qvel[0]
        error = angle_from_top(angle)
        if abs(error) < 0.25 and abs(speed) < 1.5:  # close to the top: hold
            torque = -40 * error - 8 * speed
        else:  # at rest at the top, the energy is gravity_torque
            missing = gravity_torque - (0.5 * inertia * speed**2 - gravity_torque * np.cos(angle))
            torque = MAX_TORQUE * np.sign(missing * (speed if abs(speed) > 1e-3 else 1))
        data.ctrl[0] = np.clip(torque, -MAX_TORQUE, MAX_TORQUE)
        mujoco.mj_step(model, data, PHYSICS_STEPS)
        upright.append(abs(angle_from_top(data.qpos[0])) < UPRIGHT)
    if not upright[-1]:
        return None
    late = np.flatnonzero(~np.array(upright))
    # Counted as in evaluate.py of lesson 01: late[-1] is the index, from 0, of
    # the last action that did not leave it upright; the next one does.
    return (late[-1] + 2) * action_seconds if len(late) else 0.0


def main():
    model = load_model()
    inertia = 1 / float(model.dof_invweight0[0])
    data = mujoco.MjData(model)
    data.qpos[0] = np.pi / 2
    mujoco.mj_forward(model, data)
    gravity_torque = abs(float(data.qfrc_bias[0]))
    print(f"MuJoCo {mujoco.__version__}")
    print(f"Torque to hold it horizontal: {gravity_torque:.2f} N·m")
    print(f"Largest angle the motor can hold: {np.degrees(np.arcsin(MAX_TORQUE / gravity_torque)):.1f}°")
    for name, low, high in (
        ("hanging (±0.2 rad, at rest)", (-0.2, 0), (0.2, 0)),
        ("anywhere (speed up to 1 rad/s)", (-np.pi, -1), (np.pi, 1)),
    ):
        starts = [np.random.default_rng(seed).uniform(low, high) for seed in range(100)]
        times = [upright_after(model, inertia, gravity_torque, *start) for start in starts]
        done = [t for t in times if t is not None]
        print(f"{name}: {len(done)}/100 upright, after {np.mean(done):.2f} s on average, {max(done):.2f} s at most")


if __name__ == "__main__":
    main()
