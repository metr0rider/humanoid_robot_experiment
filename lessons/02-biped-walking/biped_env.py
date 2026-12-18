"""The task of lesson 02: a biped that must move forward without falling.

As in lesson 01, the "environment" is everything that is not the learner: the
simulated robot and the rules of the exercise. At each step:

    the learner receives an observation  (what it knows about the robot)
    the learner answers with an action   (one order for each of the six motors)
    the environment simulates 20 ms, then gives a reward (a score: was it good?)

An "episode" is one attempt. It stops when the robot falls, or after 800
actions, 16 seconds. Then the robot is put back on its feet.

The file has two parts:
- the rules, written with PyTorch only: observation, reward, fall, starting
  postures;
- BipedEnv: a batch of bipeds simulated together on the GPU with MuJoCo Warp.
  It holds no knowledge about the learning: see ppo.py for that.

The state of a robot is made of 9 positions and 9 speeds, in the order of the
joints in biped.xml:

    0  x      how far it went forward (m)
    1  z      how much the pelvis went up (m); 0 when the robot stands
    2  pitch  how much it leans (rad); 0 when upright, positive forward
    3-8       left hip, knee and ankle, then right hip, knee and ankle (rad)
"""

from __future__ import annotations  # lets us write types like tuple[int, int] in signatures

import sys
from pathlib import Path

import mujoco
import torch

# The model sits next to this file: the scripts work whatever folder they are started from.
MODEL_PATH = Path(__file__).resolve().parent / "biped.xml"

PHYSICS_STEPS = 4  # physics steps of 5 ms per action: the motors receive new orders every 20 ms
EPISODE_STEPS = 800  # actions per episode at most: 800 x 20 ms = 16 s
OBS_DIM = 17  # numbers in an observation (see observe)
ACTION_DIM = 6  # numbers in an action: one order per motor

# The columns of the positions and of the speeds (see above).
X, Z, PITCH = 0, 1, 2
JOINTS = slice(3, 9)  # columns 3 to 8

STANDING_HEIGHT = 0.745  # height of the pelvis when the robot stands (m), the same value as in biped.xml
OBS_LIMIT = 10.0  # no number of an observation goes beyond this

# The fall: pelvis too low, or too much leaning, for 3 actions in a row.
LOWEST_HEIGHT = 0.5  # m
LARGEST_PITCH = 0.7  # rad, 40 degrees
FALL_STEPS = 3
FALL_PENALTY = 10.0  # points lost

# The reward (see reward below).
PITCH_STRICTNESS = 3.0
HEIGHT_STRICTNESS = 12.0
ALIVE_POINTS = 0.5
SPEED_POINTS = 1.5  # points for each m/s forward
SLOWEST, FASTEST = -0.5, 1.5  # m/s: going faster than 1.5 m/s brings nothing more
ORDER_COST = 0.015
ROCKING_COST = 0.05

# The starting posture: knees slightly bent, legs slightly apart (rad).
START_JOINTS = (0.03, 0.12, -0.08, -0.03, 0.12, -0.08)
START_JOINTS_SPREAD = 0.01
START_PITCH_SPREAD = 0.015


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
# Each function receives tensors with one row per robot, and computes the
# result for all the robots at once. [:, PITCH] takes one column: the pitch of
# every robot.


def height_of(positions: torch.Tensor) -> torch.Tensor:
    """Height of the pelvis above the ground, in metres."""
    return STANDING_HEIGHT + positions[:, Z]


def observe(positions: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
    """What the learner sees of each robot: 17 numbers, one row per robot.

    Height of the pelvis, pitch, then the speeds of the three directions
    (forward, up, pitch), the angles of the six joints and their speeds. The
    distance already covered is left out: walking is the same everywhere.
    """
    obs = torch.cat([
        torch.stack([height_of(positions), positions[:, PITCH]], dim=1),
        speeds[:, :3],
        positions[:, JOINTS],
        speeds[:, JOINTS],
    ], dim=1)
    # A violent fall can give huge speeds, that would disturb the networks.
    return obs.clamp(-OBS_LIMIT, OBS_LIMIT)


def orders_of(action: torch.Tensor) -> torch.Tensor:
    """The orders given to the motors, between -1 and 1 (1: full strength, see "gear" in biped.xml).

    The neural network can answer with any number. tanh squeezes it between -1
    and 1 without a sharp limit.
    """
    return torch.tanh(action)


def reward(positions: torch.Tensor, speeds: torch.Tensor, orders: torch.Tensor) -> torch.Tensor:
    """The score of each robot for one step: at most 2.75, upright at 1.5 m/s or more.

    Going forward brings points, but they are multiplied by two numbers between
    0 and 1: `upright` is 1 when the torso is vertical, `tall` is 1 when the
    pelvis is at its standing height. Both drop quickly otherwise, so the robot
    gains little by throwing itself forward. Standing still brings 0.5 point.

    Two small costs are taken away: strong orders to the motors, and rocking
    the torso back and forth.
    """
    upright = torch.exp(-PITCH_STRICTNESS * positions[:, PITCH] ** 2)
    tall = torch.exp(-HEIGHT_STRICTNESS * (height_of(positions) - STANDING_HEIGHT) ** 2)
    progress = ALIVE_POINTS + SPEED_POINTS * speeds[:, X].clamp(SLOWEST, FASTEST)
    costs = ORDER_COST * (orders**2).sum(dim=1) + ROCKING_COST * speeds[:, PITCH] ** 2
    return upright * tall * progress - costs


def is_falling(positions: torch.Tensor) -> torch.Tensor:
    """True for each robot whose pelvis is too low, or that leans too much."""
    return (height_of(positions) < LOWEST_HEIGHT) | (positions[:, PITCH].abs() > LARGEST_PITCH)


def count_falling_steps(falling_steps: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """One more action spent falling, or back to 0 if the robot caught itself."""
    # where(condition, a, b) takes a where the condition is true, b elsewhere.
    return torch.where(is_falling(positions), falling_steps + 1, 0)


def has_diverged(positions: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
    """True for each robot whose simulation gave impossible numbers.

    isfinite is false for "nan" (not a number) and for infinity. all(dim=1):
    for the 9 numbers of the robot.
    """
    return ~(torch.isfinite(positions) & torch.isfinite(speeds)).all(dim=1)


def how_episodes_end(falling_steps: torch.Tensor, steps: torch.Tensor,
                     diverged: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Which robots have just fallen, and which have reached the end of the 16 seconds.

    A robot falls after FALL_STEPS actions in a row spent falling. A fall at
    the last action is a fall, not the end of the time. A diverged simulation
    is neither.
    """
    fallen = (falling_steps >= FALL_STEPS) & ~diverged
    time_over = (steps >= EPISODE_STEPS) & ~fallen & ~diverged
    return fallen, time_over


def draw_starts(count: int, generator: torch.Generator) -> torch.Tensor:
    """The starting positions of `count` robots: standing, with small random differences.

    They are small, because the robot has to learn to walk, not to catch itself.
    Without any, all the robots would begin in the same way. randn gives
    numbers that follow the bell curve: most of them between -1 and 1, rarely
    beyond 3. The generator produces them: started from the same seed, it always
    gives the same ones.
    """
    random = torch.randn(count, 1 + ACTION_DIM, generator=generator, device=generator.device)
    positions = torch.zeros(count, 9, device=generator.device)
    positions[:, PITCH] = START_PITCH_SPREAD * random[:, 0]
    middle = torch.tensor(START_JOINTS, device=generator.device)
    positions[:, JOINTS] = middle + START_JOINTS_SPREAD * random[:, 1:]
    return positions


def episode_start(seed: int) -> torch.Tensor:
    """The 9 starting positions of the episode number `seed`, on the CPU.

    The window uses this function: episode 3 always begins in the same way.
    """
    return draw_starts(1, torch.Generator().manual_seed(seed))[0]


# --- One biped on the CPU, with native MuJoCo --------------------------------
#
# MuJoCo Warp draws nothing. To watch a trained biped, its episodes are played
# in native MuJoCo, with the same model and the same rules. `act` is the way
# to act: a function that gives the actions from the observations.


def put_at(model: mujoco.MjModel, data: mujoco.MjData, positions: torch.Tensor) -> None:
    """Begin an episode at these 9 positions, at rest."""
    mujoco.mj_resetData(model, data)  # forget the previous episode, the speeds too
    data.qpos[:] = positions.numpy()
    mujoco.mj_forward(model, data)  # place the bodies, ready to be drawn


def state_of(data: mujoco.MjData) -> tuple[torch.Tensor, torch.Tensor]:
    """The positions and the speeds of the robot, with one row, as the rules above expect them."""
    return torch.tensor(data.qpos[None], dtype=torch.float32), torch.tensor(data.qvel[None], dtype=torch.float32)


# The warnings of native MuJoCo when its simulation diverges.
DIVERGED_WARNINGS = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                     mujoco.mjtWarning.mjWARN_BADQACC)


@torch.no_grad()  # nothing is learned here
def act_once(model: mujoco.MjModel, data: mujoco.MjData, act) -> tuple[torch.Tensor, torch.Tensor]:
    """Observe, choose an action, simulate 20 ms: one step of BipedEnv, for one robot.

    Returns the positions and the speeds reached, for the rules above. When its
    simulation diverges, native MuJoCo puts the robot back at its start by
    itself, and only leaves a warning: the numbers returned are then "nan",
    the impossible numbers MuJoCo Warp would give.
    """
    positions, speeds = state_of(data)
    # MuJoCo computes with float64 numbers; the networks expect float32.
    data.ctrl[:] = orders_of(act(observe(positions, speeds)))[0].numpy()
    mujoco.mj_step(model, data, PHYSICS_STEPS)
    positions, speeds = state_of(data)
    # put_at clears the warnings at each new episode (mj_resetData).
    if any(data.warning[warning].number > 0 for warning in DIVERGED_WARNINGS):
        positions, speeds = torch.full_like(positions, torch.nan), torch.full_like(speeds, torch.nan)
    return positions, speeds


# --- The batch of bipeds on the GPU ------------------------------------------
#
# Warp and MuJoCo Warp are imported inside the functions that use them: drawing
# a trained robot needs neither of them, nor a GPU.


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


class BipedEnv:
    """Many bipeds simulated together on the GPU. Call start_gpu() before.

    ppo.py only relies on what follows, the same as for the pendulum of lesson 01:
    - num_envs, obs_dim, action_dim: the sizes;
    - reset(): puts every robot at a start, returns the observations;
    - step(action): see below.
    """

    obs_dim = OBS_DIM
    action_dim = ACTION_DIM

    def __init__(self, num_envs: int, seed: int = 0, use_graph: bool = True):
        """Put `num_envs` bipeds on the GPU.

        use_graph: replay the physics and the restarts as CUDA graphs (lesson
        00). Only the tests set it to False, to check that the result is the same.
        """
        import mujoco_warp as mjw
        import warp as wp

        if num_envs < 1:
            raise ValueError(f"At least one biped is needed, not {num_envs}.")
        self.num_envs = num_envs
        self.generator = torch.Generator(device="cuda").manual_seed(seed)

        model = load_model()
        self.warp_model = mjw.put_model(model)  # copy the model to the GPU
        # MuJoCo Warp warns when the search for the contact forces stops at its
        # limit of 10 tries. It often happens here, and robots learn well all
        # the same. Only this warning is hidden: &= ~ takes one item off the list.
        self.warp_model.opt.warn_overflow &= ~mjw.OverflowType.LS_ITERATIONS
        self.data = mjw.make_data(model, nworld=num_envs)  # one "world" per robot

        # PyTorch views of the state of MuJoCo Warp: the same memory, no copy.
        # Each has one row per robot.
        self.positions = wp.to_torch(self.data.qpos)
        self.speeds = wp.to_torch(self.data.qvel)
        self.motors = wp.to_torch(self.data.ctrl)
        # The robots to put back at zero, for MuJoCo Warp and, same memory, for PyTorch.
        self.to_reset = wp.zeros(num_envs, dtype=bool)
        self.to_reset_view = wp.to_torch(self.to_reset)

        # For each robot: the number of actions already taken in the episode, and
        # for how many actions in a row it has been falling.
        self.steps = torch.zeros(num_envs, dtype=torch.long, device="cuda")
        self.falling_steps = torch.zeros(num_envs, dtype=torch.long, device="cuda")
        # How many episodes ended in each way, for the log (see take_counts).
        self.counts = {name: torch.zeros((), dtype=torch.long, device="cuda")
                       for name in ("falls", "time_limits", "diverged")}

        self.run_physics, self.run_reset = self._physics, self._reset_data
        if use_graph:
            self.run_physics = self._record(self._physics)
            self.run_reset = self._record(self._reset_data)
        self.reset()

    def reset(self) -> torch.Tensor:
        """Put every robot at a random start; return the observations."""
        self._restart(torch.ones(self.num_envs, dtype=torch.bool, device="cuda"))
        return observe(self.positions, self.speeds)

    def step(self, action: torch.Tensor):
        """Apply one action per robot (shape: robots, 6), simulate 20 ms.

        Returns five tensors with one row per robot:
        - obs: the observation to answer next. If the episode has just ended,
          it is already the first one of the new episode;
        - reward: the score of this step;
        - failed: the episode is over, and nothing more could be won: the robot
          fell, or its simulation diverged (gave impossible numbers);
        - timed_out: the 16 seconds are over. The episode stopped although the
          robot could have gone on: the learner still counts what it would
          have won next. The first version of this training counted it as a
          failure; both were measured (documentation/features/portage-bipede.md);
        - final_obs: the observation before the new start. The same as obs,
          except when the episode has just ended.
        """
        orders = orders_of(action)
        self.motors.copy_(orders)  # written straight into the memory of MuJoCo Warp
        self.run_physics()
        self.steps += 1

        diverged = has_diverged(self.positions, self.speeds)
        self.falling_steps = count_falling_steps(self.falling_steps, self.positions)
        fallen, time_over = how_episodes_end(self.falling_steps, self.steps, diverged)
        for name, ended in ("falls", fallen), ("time_limits", time_over), ("diverged", diverged):
            self.counts[name] += ended.sum()

        score = reward(self.positions, self.speeds, orders)
        score = torch.where(fallen, score - FALL_PENALTY, score)
        # The results must always be usable numbers: one broken simulation must
        # not spoil the computations made on the whole batch.
        score = torch.where(diverged, -FALL_PENALTY, score)
        final_obs = torch.where(diverged[:, None], 0.0, observe(self.positions, self.speeds))

        failed = fallen | diverged
        timed_out = time_over
        self._restart(failed | timed_out)
        return observe(self.positions, self.speeds), score, failed, timed_out, final_obs

    def take_counts(self) -> dict[str, int]:
        """How many episodes ended by a fall, by the time limit and by a diverged simulation since the last call."""
        numbers = {name: int(count) for name, count in self.counts.items()}
        for count in self.counts.values():
            count.zero_()
        return numbers

    def _physics(self) -> None:
        """Four physics steps of MuJoCo Warp, for every robot."""
        import mujoco_warp as mjw

        for _ in range(PHYSICS_STEPS):
            mjw.step(self.warp_model, self.data)

    def _reset_data(self) -> None:
        """Put the robots chosen in `to_reset` back to zero, with all that MuJoCo Warp remembers.

        The positions and the speeds do not say everything about a robot that
        touches the ground: to find the contact forces faster, the simulation
        starts its search from the forces of the previous step.
        """
        import mujoco_warp as mjw

        mjw.reset_data(self.warp_model, self.data, reset=self.to_reset)

    def _record(self, work):
        """Record a piece of work of Warp as a CUDA graph; return the function that replays it.

        Without it, reset_data would take twice as long as the physics.
        """
        import warp as wp

        work()  # a first run compiles the programs of the GPU, impossible while recording
        with wp.ScopedCapture() as capture:
            work()
        return lambda: wp.capture_launch(capture.graph)

    def _restart(self, ended: torch.Tensor) -> None:
        """Put the robots where `ended` is true at a random start; leave the others alone."""
        self.to_reset_view.copy_(ended)
        self.run_reset()  # everything to zero, the speeds too
        # where(condition, a, b) takes a where the condition is true, b elsewhere.
        # [:, None] gives the condition a column, to use it for the 9 positions.
        starts = draw_starts(self.num_envs, self.generator)
        self.positions.copy_(torch.where(ended[:, None], starts, self.positions))
        self.steps.masked_fill_(ended, 0)  # writes 0 where `ended` is true
        self.falling_steps.masked_fill_(ended, 0)
