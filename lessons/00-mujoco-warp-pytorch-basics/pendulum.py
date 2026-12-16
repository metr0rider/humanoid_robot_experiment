"""Code shared by the scripts of lesson 00, and tested in tests/.

Each numbered script (01_model.py ... 07_render_gif.py) imports what it needs
from here, so that the lesson shows each piece of code once.

The file has two parts:
- native MuJoCo on the CPU: load the model, simulate one pendulum, measure its
  period and compute the period expected by physics;
- MuJoCo Warp and PyTorch on the GPU: prepare the GPU, simulate many pendulums
  at once, and record a physics step as a CUDA graph to replay it quickly.

The GPU libraries (torch, warp, mujoco_warp) are imported inside the functions
that use them, not at the top of the file: scripts 01, 02 and 07 only need the
CPU part, and they keep working on a computer where these libraries are
missing or slow to load.
"""

from __future__ import annotations  # lets us write types like dict[str, float] in signatures

import math
import sys
from pathlib import Path

import mujoco  # native MuJoCo: the physics engine itself, running on the CPU
import numpy as np  # arrays of numbers on the CPU

# The model sits next to this file. Building the path from __file__ (this
# file's own location) rather than from the current folder means the scripts
# work whatever folder they are started from.
MODEL_PATH = Path(__file__).resolve().parent / "pendulum.xml"
GRAVITY = 9.81  # m/s², the same value as in pendulum.xml


def load_model(path: Path = MODEL_PATH) -> mujoco.MjModel:
    """Read the MJCF file and build the model, or stop with a clear message.

    An MjModel holds everything that does not change during a simulation:
    bodies, joints, masses, shapes, the timestep... The changing state
    (angles, speeds, time) lives in a separate object, MjData.
    """
    # Check the file first: MuJoCo's own message for a missing file is less clear.
    if not path.is_file():
        sys.exit(f"Model file not found: {path}. Run the script from a copy of the whole lesson folder.")
    try:
        # MuJoCo reads the XML, computes what it implies (masses from
        # volumes and densities, inertias...) and returns the compiled model.
        return mujoco.MjModel.from_xml_path(str(path))
    except ValueError as error:  # MuJoCo explains what is wrong in the file
        # sys.exit with a text prints it and stops the program, without the
        # long Python traceback that would hide the useful line.
        sys.exit(f"Could not load the model {path}: {error}")


# --- Native MuJoCo, on the CPU ---------------------------------------------


def simulate_cpu(model: mujoco.MjModel, start_angle: float, seconds: float):
    """Simulate one pendulum; return the time and the angle after every step.

    Both are NumPy arrays with one value per step. This is the reference run:
    the GPU versions below are compared with it.
    """
    data = mujoco.MjData(model)  # the state: positions, velocities, time...
    data.qpos[0] = start_angle  # qpos holds the joint positions (here, one angle)

    # The number of steps: for example 5 s / 0.002 s = 2 500 steps.
    # round() rather than int(): 5 / 0.002 gives 2499.9999... in floating point.
    steps = round(seconds / model.opt.timestep)

    # Reserve the arrays once, then fill them: faster than growing a list.
    times, angles = np.empty(steps), np.empty(steps)
    for i in range(steps):
        mujoco.mj_step(model, data)  # advance the physics by one timestep
        times[i], angles[i] = data.time, data.qpos[0]
    return times, angles


def measured_period(times: np.ndarray, angles: np.ndarray) -> float:
    """Mean time between two passes through the vertical in the same direction.

    The period is the time of one full swing, there and back. The pendulum
    crosses the vertical (angle 0) twice per period: once going one way, once
    going back. Counting only the crossings "from negative to positive" gives
    one crossing per period.
    """
    # Indices i where the angle goes from negative (step i) to positive or
    # zero (step i + 1): the pendulum crossed the vertical between them.
    upward = np.where((angles[:-1] < 0) & (angles[1:] >= 0))[0]

    # The exact crossing falls between two steps. Drawing a straight line
    # between the two points (linear interpolation) and finding where it
    # reaches 0 gives a time much more precise than the 2 ms of a step.
    crossings = times[upward] - angles[upward] * (times[upward + 1] - times[upward]) / (
        angles[upward + 1] - angles[upward]
    )
    # Two crossings at least are needed to measure one interval between them.
    if len(crossings) < 2:
        raise ValueError("The pendulum did not swing long enough to measure its period.")
    # np.diff gives the time between consecutive crossings: one period each.
    return float(np.mean(np.diff(crossings)))


def theoretical_period(rod_mass: float, ball_mass: float, length: float, ball_radius: float,
                       amplitude: float) -> float:
    """Period of the pendulum computed by hand, without any simulation.

    The rod is treated as a thin rod and the ball as a solid sphere. For small
    swings, T0 = 2 pi sqrt(I / (m g d)): I is the inertia around the pivot, m
    the total mass, d the distance from the pivot to the centre of mass. Large
    swings are a little slower: the series 1 + a²/16 + 11 a⁴/3072 corrects it.
    """
    # Inertia around the pivot, the "rotational mass":
    # - thin rod turning around one end: m L² / 3;
    # - solid sphere: 2/5 m r² around its own centre, plus m L² because that
    #   centre is at distance L from the pivot (parallel axis theorem).
    inertia = rod_mass * length**2 / 3 + ball_mass * (length**2 + 2 / 5 * ball_radius**2)
    mass = rod_mass + ball_mass
    # Centre of mass: the rod's is at its middle (L / 2), the ball's at L;
    # their average, weighted by the masses.
    distance = (rod_mass * length / 2 + ball_mass * length) / mass
    small_swings = 2 * math.pi * math.sqrt(inertia / (mass * GRAVITY * distance))
    return small_swings * (1 + amplitude**2 / 16 + 11 * amplitude**4 / 3072)


def pendulum_dimensions(model: mujoco.MjModel) -> dict[str, float]:
    """The masses and sizes needed by theoretical_period, read from the model.

    Reading them from the model, rather than typing them again here, means the
    theory follows pendulum.xml if someone changes it.
    """
    return {
        # model.body("bar") finds a body by the name given in the XML.
        # MuJoCo computed its mass from the volume and the density.
        "rod_mass": float(model.body("bar").mass[0]),
        "ball_mass": float(model.body("ball").mass[0]),
        # pos is the position of the ball relative to its parent (the bar):
        # (0, 0, -0.5), so the ball hangs 0.5 m below the pivot.
        "length": float(-model.body("ball").pos[2]),
        # For a sphere, size[0] is its radius.
        "ball_radius": float(model.geom("ball").size[0]),
    }


# --- MuJoCo Warp and PyTorch, on the GPU -----------------------------------
#
# MuJoCo Warp is MuJoCo rewritten to run on an NVIDIA GPU, with NVIDIA's Warp
# library. Its state lives in GPU memory, as Warp arrays. PyTorch can look at
# these arrays as its own tensors without copying them ("zero copy"), which
# is how a learning algorithm written in PyTorch will read the robot's state.


def start_gpu() -> str:
    """Check the GPU, and make PyTorch and Warp share one CUDA stream.

    A CUDA stream is the queue in which the GPU receives its work, done in
    order. PyTorch and Warp must share one stream, so that their work stays in
    order. PyTorch's default stream is the GPU's "null stream", on which a CUDA
    graph cannot be recorded: hence one new, dedicated stream for both.
    Returns the name of the GPU.

    Every script that uses the GPU calls this function first, once.
    """
    import torch

    # Without a CUDA GPU nothing below can work: stop now with a message that
    # says what to do, rather than with an obscure error later.
    if not torch.cuda.is_available():
        sys.exit("PyTorch does not see any CUDA GPU. From the root of the repository, run: python check_setup.py")
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING  # keep warnings, hide Warp's banner and loading messages
    wp.init()  # Warp finds the GPU and prepares its compiler

    # Create a new stream (not the default one) and make it PyTorch's current
    # stream, then tell Warp to use that very same stream. From now on, a step
    # of MuJoCo Warp and a PyTorch computation queued after it run in order.
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    return torch.cuda.get_device_name()


def warp_batch(model: mujoco.MjModel, start_angles):
    """Put the model and a batch of pendulums on the GPU with MuJoCo Warp.

    start_angles is a PyTorch tensor with one angle per pendulum. Returns the
    model and the data of MuJoCo Warp, and `angles`: a PyTorch view of the
    angles, sharing the memory of MuJoCo Warp (no copy, see 06_zero_copy.py).
    """
    import mujoco_warp as mjw
    import warp as wp

    # MuJoCo Warp starts from the native model: it is still loaded with
    # native MuJoCo (load_model), then copied to the GPU.
    warp_model = mjw.put_model(model)  # copy the model to the GPU

    # MuJoCo Warp calls each independent copy of the simulation a "world".
    # All the worlds share the same model but each has its own state: here,
    # one pendulum per world, all simulated together by each step.
    data = mjw.make_data(model, nworld=len(start_angles))  # one "world" per pendulum

    # data.qpos is a Warp array with one row per world and one column per
    # joint position. wp.to_torch shows it to PyTorch as a tensor without
    # copying it: writing into the tensor writes into MuJoCo Warp's state.
    qpos = wp.to_torch(data.qpos)  # shape (pendulums, 1): the same memory, seen by PyTorch
    qpos[:, 0] = start_angles  # [:, 0]: every row (world), first column (the pivot angle)

    # qpos[:, 0] is itself a view, not a copy: it follows the simulation.
    return warp_model, data, qpos[:, 0]


def warp_trajectory(model: mujoco.MjModel, start_angle: float, steps: int) -> np.ndarray:
    """Simulate one pendulum with MuJoCo Warp; return the angle after every step.

    This is the GPU counterpart of simulate_cpu, for a batch of a single
    pendulum, so that both results can be compared step by step.
    """
    import mujoco_warp as mjw
    import torch

    warp_model, data, angles = warp_batch(model, torch.tensor([start_angle], device="cuda"))

    # Keep the trajectory on the GPU while simulating. Copying each angle to
    # the CPU at every step (with .item() or .cpu()) would force the program
    # to wait for the GPU 2 500 times, and be much slower.
    trajectory = torch.empty(steps, device="cuda")  # stays on the GPU until the end
    for i in range(steps):
        mjw.step(warp_model, data)  # one physics step for every world of the batch
        trajectory[i] = angles[0]  # a copy from GPU memory to GPU memory
    return trajectory.cpu().numpy()  # one single copy to the CPU, at the end


def record_step(warp_model, data):
    """Record one physics step as a CUDA graph, to replay it with replay().

    A step of MuJoCo Warp is made of many small GPU programs ("kernels"), and
    Python sends them to the GPU one by one, which takes time. A CUDA graph
    records that whole list once; replaying it then costs a single command.

    Recording only writes the list down: the recorded step is not executed.
    The data still moves forward by one step, because of the first step below.
    """
    import mujoco_warp as mjw
    import warp as wp

    # The first call of a kernel compiles or loads it, which cannot happen
    # during a recording: one step taken outside the recording does it first.
    mjw.step(warp_model, data)  # a first step outside the recording loads the kernels
    with wp.ScopedCapture() as capture:  # everything sent to the GPU in this block is recorded
        mjw.step(warp_model, data)
    return capture.graph


def replay(graph, times: int = 1) -> None:
    """Replay a recorded step several times: a single command to the GPU each time.

    The graph always works on the same GPU memory as when it was recorded: it
    advances the same `data`, and the PyTorch views of it see the result.
    """
    import warp as wp

    for _ in range(times):
        wp.capture_launch(graph)
