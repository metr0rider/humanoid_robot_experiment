"""The task of lesson 01: a motorized pendulum that must swing up and stay up.

In reinforcement learning, the "environment" is everything that is not the
learner: here, the simulated pendulum and the rules of the exercise. At each
step it goes like this:

    the learner receives an observation  (what it knows about the pendulum)
    the learner answers with an action   (how strongly the motor pushes)
    the environment simulates 20 ms, then gives a reward (a score: was it good?)

An "episode" is one attempt: 500 actions, 10 seconds. Then the pendulum is put
back at a new starting point.

The file has three parts:
- the rules, written with PyTorch only: observation, reward, starting points.
  They work on the GPU for the training, and on the CPU to draw the pendulum;
- one pendulum in native MuJoCo, on the CPU: to show it in a window or a GIF;
- PendulumEnv: a batch of pendulums simulated together on the GPU with MuJoCo
  Warp. It holds no knowledge about the learning: see ppo.py for that.

Angles: 0 when the pendulum hangs down, pi (or -pi, or 3 pi...) when it is
upright. The pendulum can make full turns, so the angle can grow without limit.
"""

from __future__ import annotations  # lets us write types like tuple[int, int] in signatures

import math
import sys
from pathlib import Path

import mujoco
import torch

# The model sits next to this file: the scripts work whatever folder they are started from.
MODEL_PATH = Path(__file__).resolve().parent / "motorized_pendulum.xml"

PHYSICS_STEPS = 10  # physics steps of 2 ms per action: the motor receives a new order every 20 ms
EPISODE_STEPS = 500  # actions per episode: 500 x 20 ms = 10 s
MAX_TORQUE = 2.0  # N·m, the limit of the motor, the same value as in motorized_pendulum.xml
OBS_DIM = 3  # numbers in an observation: sine, cosine, speed
ACTION_DIM = 1  # numbers in an action: the order given to the motor

# The speed is divided by this value in the observation. A pendulum falling
# from the top reaches about 9 rad/s: the result stays close to [-1, 1], like
# the sine and the cosine. Neural networks learn better from such numbers.
SPEED_SCALE = 8.0  # rad/s

# The two costs of the reward (see reward() below).
SPEED_COST = 0.001
TORQUE_COST = 0.001

# The starting points: (middle of the angles, spread of the angles, spread of
# the speeds). "0, 0.2, 0" means an angle between -0.2 and 0.2 rad, at rest.
STARTS = {
    "hanging": (0.0, 0.2, 0.0),  # the real exercise: swing up from the bottom
    "upright": (math.pi, 0.1, 0.0),  # the easy case: only stay up
    "anywhere": (0.0, math.pi, 1.0),  # any angle, used to train the swing-up
}


def load_model(path: Path = MODEL_PATH) -> mujoco.MjModel:
    """Read the MJCF file and build the model, or stop with a clear message."""
    if not path.is_file():
        sys.exit(f"Model file not found: {path}. Run the script from a copy of the whole lesson folder.")
    try:
        return mujoco.MjModel.from_xml_path(str(path))
    except ValueError as error:  # MuJoCo explains what is wrong in the file
        sys.exit(f"Could not load the model {path}: {error}")


# --- The rules of the exercise ----------------------------------------------
#
# Each function receives tensors with one value per pendulum, and computes the
# result for all the pendulums at once.


def distance_from_top(angle: torch.Tensor) -> torch.Tensor:
    """Angle between the pendulum and the upright position, from -pi to pi.

    0 means upright. The number of full turns does not matter: the remainder
    (%) of the division by one turn, 2 pi, removes them.
    """
    return angle % (2 * math.pi) - math.pi


def observe(angle: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """What the learner sees of each pendulum: 3 numbers, one row per pendulum.

    The angle is given by its sine and cosine, not as it is: 3.13 and -3.13 rad
    are almost the same position (upright), but two very different numbers. Their
    sines and cosines are almost the same, and so are those of an angle plus one
    full turn.
    """
    # stack puts the three columns side by side: shape (pendulums, 3).
    return torch.stack([torch.sin(angle), torch.cos(angle), speed / SPEED_SCALE], dim=1)


def torque_of(action: torch.Tensor) -> torch.Tensor:
    """The torque of the motor for each action, between -2 and 2 N·m.

    The neural network can answer with any number. tanh squeezes it between -1
    and 1 without a sharp limit; it is then multiplied by the strength of the motor.
    """
    return MAX_TORQUE * torch.tanh(action)


def reward(angle: torch.Tensor, speed: torch.Tensor, torque: torch.Tensor) -> torch.Tensor:
    """The score of each pendulum for one step: at most 1, when upright and at rest.

    The height of the ball is what we want: 0 at the bottom, 1 at the top. The
    two small costs ask for calm: turning fast or pushing hard is worth a little
    less. They are small, because the pendulum needs speed to reach the top.
    """
    height = (1 - torch.cos(angle)) / 2
    return height - SPEED_COST * speed**2 - TORQUE_COST * torque**2


def draw_starts(start: str, count: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random starting angles and speeds for `count` pendulums (see STARTS).

    The generator produces the random numbers: started from the same seed, it
    always gives the same ones.
    """
    if start not in STARTS:
        raise ValueError(f"Unknown start '{start}': choose one of {', '.join(STARTS)}.")
    middle, angle_spread, speed_spread = STARTS[start]
    # rand gives numbers between 0 and 1: 2 x rand - 1 is between -1 and 1.
    # One row per pendulum: the first column for the angle, the second for the speed.
    random = 2 * torch.rand(count, 2, generator=generator, device=generator.device) - 1
    return middle + angle_spread * random[:, 0], speed_spread * random[:, 1]


def episode_start(start: str, seed: int) -> tuple[float, float]:
    """The starting angle and speed of the episode number `seed`.

    The evaluation, the window and the GIF all use this function: episode 3 is
    the same everywhere, on the GPU as on the CPU.
    """
    angles, speeds = draw_starts(start, 1, torch.Generator().manual_seed(seed))
    return float(angles[0]), float(speeds[0])


# --- One pendulum on the CPU, with native MuJoCo -----------------------------
#
# MuJoCo Warp draws nothing. To watch a trained pendulum, the same episode is
# played in native MuJoCo. `act` is the way to act: a function that gives the
# actions from the observations.


def put_at(model: mujoco.MjModel, data: mujoco.MjData, angle: float, speed: float) -> None:
    """Begin an episode with this angle (rad) and this speed (rad/s)."""
    mujoco.mj_resetData(model, data)  # forget the previous episode
    data.qpos[0], data.qvel[0] = angle, speed
    mujoco.mj_forward(model, data)  # place the bar and the ball, ready to be drawn


@torch.no_grad()
def act_once(model: mujoco.MjModel, data: mujoco.MjData, act) -> None:
    """Observe, choose an action, simulate 20 ms: one step of PendulumEnv, for one pendulum."""
    # The rules above expect tensors with one value per pendulum: here, a single one.
    obs = observe(torch.tensor([data.qpos[0]], dtype=torch.float32), torch.tensor([data.qvel[0]], dtype=torch.float32))
    data.ctrl[0] = torque_of(act(obs)[0, 0]).item()
    mujoco.mj_step(model, data, PHYSICS_STEPS)


# --- The batch of pendulums on the GPU ---------------------------------------
#
# Warp and MuJoCo Warp are imported inside the functions that use them: drawing
# a trained pendulum needs neither of them, nor a GPU.


def start_gpu() -> str:
    """Check the GPU, and make PyTorch and Warp share one CUDA stream (lesson 00).

    Every script that uses the GPU calls this function first, once. Returns the
    name of the GPU.
    """
    if not torch.cuda.is_available():
        sys.exit("PyTorch does not see any CUDA GPU. From the root of the repository, run: python check_setup.py")
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING  # keep warnings, hide Warp's banner and loading messages
    wp.init()
    # A CUDA stream is the queue of the work sent to the GPU. With one queue
    # for both, the physics and the computations of PyTorch stay in order.
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
    return torch.cuda.get_device_name()


class PendulumEnv:
    """Many pendulums simulated together on the GPU. Call start_gpu() before.

    ppo.py only relies on what follows, so the same learning code can be used
    with another robot:
    - num_envs, obs_dim, action_dim: the sizes;
    - reset(): puts every pendulum at a start, returns the observations;
    - step(action): see below.
    """

    obs_dim = OBS_DIM
    action_dim = ACTION_DIM

    def __init__(self, num_envs: int, start: str = "anywhere", seed: int = 0, spread_ends: bool = False,
                 use_graph: bool = True):
        """Put `num_envs` pendulums on the GPU.

        spread_ends: start the first episodes at different moments of their 10
        seconds. For the training only: without it, all the episodes would end
        at the same step, and the learner would never see a mix of beginnings
        and ends.
        use_graph: replay the physics as a CUDA graph (lesson 00). Only the
        tests set it to False, to check that the result is the same.
        """
        import mujoco_warp as mjw
        import warp as wp

        if num_envs < 1:
            raise ValueError(f"At least one pendulum is needed, not {num_envs}.")
        self.num_envs = num_envs
        self.start = start
        self.spread_ends = spread_ends
        self.generator = torch.Generator(device="cuda").manual_seed(seed)

        model = load_model()
        self.warp_model = mjw.put_model(model)  # copy the model to the GPU
        self.data = mjw.make_data(model, nworld=num_envs)  # one "world" per pendulum

        # PyTorch views of the state of MuJoCo Warp: the same memory, no copy.
        # Each has one row per pendulum and a single column, hence [:, 0].
        self.angle = wp.to_torch(self.data.qpos)[:, 0]
        self.speed = wp.to_torch(self.data.qvel)[:, 0]
        self.motor = wp.to_torch(self.data.ctrl)[:, 0]

        # The number of actions already taken in the current episode of each pendulum.
        self.steps = torch.zeros(num_envs, dtype=torch.long, device="cuda")

        self.graph = None
        if use_graph:
            self._physics()  # a first run compiles the programs of the GPU, impossible while recording
            with wp.ScopedCapture() as capture:  # records the 10 physics steps, to replay them at once
                self._physics()
            self.graph = capture.graph
        self.reset()

    def reset(self) -> torch.Tensor:
        """Put every pendulum at a random start; return the observations."""
        self._restart(torch.ones(self.num_envs, dtype=torch.bool, device="cuda"))
        if self.spread_ends:
            self.steps.random_(0, EPISODE_STEPS, generator=self.generator)
        return observe(self.angle, self.speed)

    def reset_to(self, angles, speeds) -> torch.Tensor:
        """Put every pendulum at a chosen start (for the evaluation); return the observations."""
        self._restart(torch.ones(self.num_envs, dtype=torch.bool, device="cuda"))
        # copy_ writes into the existing memory, the one MuJoCo Warp reads.
        self.angle.copy_(torch.as_tensor(angles, dtype=torch.float32))
        self.speed.copy_(torch.as_tensor(speeds, dtype=torch.float32))
        return observe(self.angle, self.speed)

    def step(self, action: torch.Tensor):
        """Apply one action per pendulum (shape: pendulums, 1), simulate 20 ms.

        Returns five tensors with one row per pendulum:
        - obs: the observation to answer next. If the episode has just ended,
          it is already the first one of the new episode;
        - reward: the score of this step;
        - failed: the episode stopped because of a failure. Nothing can fail
          here, a pendulum does not fall: it is true only if the simulation
          diverged (gave impossible numbers), which should never happen;
        - timed_out: the episode stopped because its 10 seconds are over;
        - final_obs: the observation before the new start. The same as obs,
          except when the episode has just ended.

        Why two kinds of end: after a failure, there is nothing more to win.
        When the time is over, the pendulum would have kept winning points: the
        learner must not believe that everything stops there (see ppo.py).
        """
        torque = torque_of(action[:, 0])
        self.motor.copy_(torque)  # written straight into the memory of MuJoCo Warp
        self._simulate()
        self.steps += 1

        # isfinite is false for "nan" (not a number) and for infinity.
        failed = ~(torch.isfinite(self.angle) & torch.isfinite(self.speed))
        timed_out = (self.steps >= EPISODE_STEPS) & ~failed
        # The results must always be usable numbers: one broken simulation must
        # not spoil the computations made on the whole batch. Hence 0 instead.
        final_obs = torch.where(failed[:, None], 0.0, observe(self.angle, self.speed))
        score = torch.where(failed, 0.0, reward(self.angle, self.speed, torque))

        self._restart(failed | timed_out)
        obs = observe(self.angle, self.speed)
        return obs, score, failed, timed_out, final_obs

    def _physics(self) -> None:
        """Ten physics steps of MuJoCo Warp, for every pendulum."""
        import mujoco_warp as mjw

        for _ in range(PHYSICS_STEPS):
            mjw.step(self.warp_model, self.data)

    def _simulate(self) -> None:
        """The same ten steps, replayed as one CUDA graph if it was recorded."""
        if self.graph is None:
            self._physics()
        else:
            import warp as wp

            wp.capture_launch(self.graph)

    def _restart(self, ended: torch.Tensor) -> None:
        """Put the pendulums where `ended` is true at a random start; leave the others alone."""
        # The angle and the speed say everything about a pendulum: writing new ones
        # is enough. For a robot that touches the ground, MuJoCo Warp also
        # remembers the contacts: mujoco_warp.reset_data must then be called
        # first, recorded as a CUDA graph to stay fast (lesson 02 does it).
        angles, speeds = draw_starts(self.start, self.num_envs, self.generator)
        # where(condition, a, b) takes a where the condition is true, b elsewhere.
        self.angle.copy_(torch.where(ended, angles, self.angle))
        self.speed.copy_(torch.where(ended, speeds, self.speed))
        self.steps.masked_fill_(ended, 0)  # writes 0 where `ended` is true
