"""Code shared by the scripts of lesson 00, and tested in tests/.

Each numbered script (01_model.py ... 06_render_gif.py) imports what it needs
from here, so that the lesson shows each piece of code once.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

# The model sits next to this file: the scripts work from any folder.
MODEL_PATH = Path(__file__).resolve().parent / "pendulum.xml"
GRAVITY = 9.81  # m/s², the same value as in pendulum.xml


def load_model(path: Path = MODEL_PATH) -> mujoco.MjModel:
    """Read the MJCF file and build the model, or stop with a clear message."""
    if not path.is_file():
        sys.exit(f"Model file not found: {path}. Run the script from a copy of the whole lesson folder.")
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    except ValueError as error:  # MuJoCo explains what is wrong in the file
        sys.exit(f"Could not load the model {path}: {error}")


# --- Native MuJoCo, on the CPU ---------------------------------------------


def simulate_cpu(model: mujoco.MjModel, start_angle: float, seconds: float):
    """Simulate one pendulum; return the time and the angle after every step."""
    data = mujoco.MjData(model)  # the state: positions, velocities, time...
    data.qpos[0] = start_angle  # qpos holds the joint positions (here, one angle)
    steps = round(seconds / model.opt.timestep)
    times, angles = np.empty(steps), np.empty(steps)
    for i in range(steps):
        mujoco.mj_step(model, data)  # advance the physics by one timestep
        times[i], angles[i] = data.time, data.qpos[0]
    return times, angles


def measured_period(times: np.ndarray, angles: np.ndarray) -> float:
    """Mean time between two passes through the vertical in the same direction."""
    upward = np.where((angles[:-1] < 0) & (angles[1:] >= 0))[0]
    # Linear interpolation between the two steps around each crossing.
    crossings = times[upward] - angles[upward] * (times[upward + 1] - times[upward]) / (
        angles[upward + 1] - angles[upward]
    )
    if len(crossings) < 2:
        raise ValueError("The pendulum did not swing long enough to measure its period.")
    return float(np.mean(np.diff(crossings)))


def theoretical_period(rod_mass: float, ball_mass: float, length: float, ball_radius: float,
                       amplitude: float) -> float:
    """Period of the pendulum computed by hand, without any simulation.

    The rod is treated as a thin rod and the ball as a solid sphere. For small
    swings, T0 = 2 pi sqrt(I / (m g d)): I is the inertia around the pivot, m
    the total mass, d the distance from the pivot to the centre of mass. Large
    swings are a little slower: the series 1 + a²/16 + 11 a⁴/3072 corrects it.
    """
    inertia = rod_mass * length**2 / 3 + ball_mass * (length**2 + 2 / 5 * ball_radius**2)
    mass = rod_mass + ball_mass
    distance = (rod_mass * length / 2 + ball_mass * length) / mass
    small_swings = 2 * math.pi * math.sqrt(inertia / (mass * GRAVITY * distance))
    return small_swings * (1 + amplitude**2 / 16 + 11 * amplitude**4 / 3072)


def pendulum_dimensions(model: mujoco.MjModel) -> dict[str, float]:
    """The masses and sizes needed by theoretical_period, read from the model."""
    return {
        "rod_mass": float(model.body("bar").mass[0]),
        "ball_mass": float(model.body("ball").mass[0]),
        "length": float(-model.body("ball").pos[2]),  # the ball hangs 0.5 m below the pivot
        "ball_radius": float(model.geom("ball").size[0]),
    }


# --- MJX, on the GPU --------------------------------------------------------


def require_gpu():
    """Return the GPU seen by JAX, or stop with a clear message."""
    import jax

    gpus = [device for device in jax.devices() if device.platform == "gpu"]
    if not gpus:
        sys.exit(f"JAX does not see any GPU (only {jax.devices()}). Run: python check_setup.py")
    return gpus[0]


def mjx_trajectory(model: mujoco.MjModel, start_angle: float, steps: int) -> np.ndarray:
    """Simulate one pendulum with MJX; return the angle after every step."""
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    gpu = require_gpu()
    mjx_model = mjx.put_model(model, device=gpu)  # copy the model to the GPU
    data = mjx.make_data(model, device=gpu)
    data = data.replace(qpos=data.qpos.at[0].set(start_angle))

    @jax.jit
    def rollout(data):
        def one_step(data, _):
            data = mjx.step(mjx_model, data)
            return data, data.qpos[0]

        # lax.scan repeats one_step and keeps the angle of every step.
        _, angles = jax.lax.scan(one_step, data, None, length=steps)
        return angles

    return np.asarray(rollout(data))


def make_batch_rollout(model: mujoco.MjModel, steps: int):
    """A compiled function: start angles (one per pendulum) -> final angles."""
    import jax
    from mujoco import mjx

    gpu = require_gpu()
    mjx_model = mjx.put_model(model, device=gpu)
    template = mjx.make_data(model, device=gpu)

    def start_at(angle):
        return template.replace(qpos=template.qpos.at[0].set(angle))

    # vmap turns functions written for one pendulum into functions for a batch.
    step_all = jax.vmap(lambda data: mjx.step(mjx_model, data))

    @jax.jit
    def rollout(start_angles):
        batch = jax.vmap(start_at)(start_angles)
        batch = jax.lax.fori_loop(0, steps, lambda _, data: step_all(data), batch)
        return batch.qpos[:, 0]

    return rollout
