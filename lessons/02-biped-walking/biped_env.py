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
  postures. The numbers of the reward and of the fall are settings, that
  `python biped.py train` lets you change (RewardSettings, FallSettings);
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

import math
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import mujoco
import torch

# The model sits next to this file: the scripts work whatever folder they are started from.
MODEL_PATH = Path(__file__).resolve().parent / "biped.xml"

PHYSICS_STEPS = 4  # physics steps of 5 ms per action: the motors receive new orders every 20 ms
EPISODE_STEPS = 800  # actions per episode at most: 800 x 20 ms = 16 s
ACTION_SECONDS = 0.02  # time between two actions: 4 physics steps of 5 ms
OBS_DIM = 17  # numbers in an observation (see observe)
ACTION_DIM = 6  # numbers in an action: one order per motor

# The columns of the positions and of the speeds (see above).
X, Z, PITCH = 0, 1, 2
JOINTS = slice(3, 9)  # columns 3 to 8

STANDING_HEIGHT = 0.745  # height of the pelvis when the robot stands (m), the same value as in biped.xml

# The sizes of the legs (m), the same as in biped.xml, seen from the side:
# x forward, z up, from the joint to the next one.
HIP_BELOW_PELVIS = 0.07
THIGH = SHIN = 0.30
SOLE_MIDDLE = 0.075  # the middle of the sole is 7.5 cm in front of the ankle...
SOLE_BELOW_ANKLE = 0.075  # ...and 7.5 cm below it
HALF_SOLE = 0.15  # half the length of the foot
OBS_LIMIT = 10.0  # no number of an observation goes beyond this

# The starting posture: knees slightly bent, legs slightly apart (rad). A
# positive hip angle sends the leg back: the robot starts with its right leg in
# front (see StartSettings for the other side).
START_JOINTS = (0.03, 0.12, -0.08, -0.03, 0.12, -0.08)
START_JOINTS_SPREAD = 0.01
START_PITCH_SPREAD = 0.015


@dataclass(frozen=True)  # frozen: the settings cannot be changed by mistake during a training
class RewardSettings:
    """The numbers of the reward (see reward below). 0 switches a term off.

    The default values are those of the lesson. Each one is also an option of
    `python biped.py train`: --speed-points 2 changes speed_points.
    """

    pitch_strictness: float = 3.0  # how fast the points drop when the torso leans
    height_strictness: float = 12.0  # how fast the points drop when the pelvis is not at its standing height
    alive_points: float = 0.5  # points for each step, standing still included
    speed_points: float = 1.5  # points for each m/s forward
    slowest: float = -0.5  # m/s: going back faster than this costs nothing more
    fastest: float = 1.5  # m/s: going faster than this brings nothing more
    # A speed to follow (see reward below), off by default: with speed_points at
    # 0, it asks for a speed instead of "as fast as possible".
    target_points: float = 0.0  # points for each action at the target speed, fewer away from it
    target_speed: float = 0.75  # m/s; 0 asks the robot to stand still
    target_width: float = 0.25  # m/s: this far from the target, about a third of the points
    order_cost: float = 0.015  # cost of strong orders to the motors
    rocking_cost: float = 0.05  # cost of rocking the torso back and forth
    # The walk (see gait_reward below), off by default.
    step_points: float = 0.0  # points for each step: the foot behind passes in front
    step_gap: float = 0.10  # m: by at least this much
    step_lift: float = 0.0  # s: a step pays only if its foot was in the air this long since the last step; 0: always
    step_travel: float = 0.0  # m: a step pays only if the feet went forward this much since the last step; 0: always
    pause_gap: float = 0.0  # m: a step pays nothing if, since the last step, both feet stood this close; 0: off
    pause_cost: float = 0.0  # points lost for each second with both feet on the ground, side by side
    pause_width: float = 0.10  # m: feet closer than this, forward, are side by side (for pause_cost)
    lift_points: float = 0.0  # points for each second with one foot in the air and the other on the ground
    flight_points: float = 0.0  # points for each second with both feet in the air, as in a run
    lift_height: float = 0.03  # m: a foot higher than this is in the air
    longest_lift: float = 0.5  # s: a foot in the air longer than this brings nothing more
    symmetry_cost: float = 0.0  # cost of a step unlike the previous one, in length and in duration

    def check(self) -> None:
        """Stop with ValueError if a setting is impossible."""
        check_numbers(self)
        for name in ("pitch_strictness", "height_strictness", "order_cost", "rocking_cost", "symmetry_cost",
                     "target_points", "target_speed", "step_lift", "step_travel", "pause_gap", "pause_cost",
                     "flight_points"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative, not {getattr(self, name)}: 0 switches it off.")
        for name in "step_gap", "lift_height", "longest_lift", "target_width", "pause_width":
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be above 0, not {getattr(self, name)}.")
        if self.slowest >= self.fastest:
            raise ValueError(f"slowest ({self.slowest}) must be lower than fastest ({self.fastest}).")


@dataclass(frozen=True)
class FallSettings:
    """When a robot has fallen: pelvis too low, or too much leaning, for fall_steps actions in a row."""

    lowest_height: float = 0.5  # m, height of the pelvis
    largest_pitch: float = 0.7  # rad, 40 degrees
    fall_steps: int = 3  # actions in a row
    fall_penalty: float = 10.0  # points lost

    def check(self) -> None:
        """Stop with ValueError if a setting is impossible."""
        check_numbers(self)
        if not 0 < self.lowest_height < STANDING_HEIGHT:
            raise ValueError(f"lowest_height must be between 0 and the standing height {STANDING_HEIGHT} m, "
                             f"not {self.lowest_height}.")
        if not 0 < self.largest_pitch <= math.pi:
            raise ValueError(f"largest_pitch must be between 0 and pi (3.14) rad, not {self.largest_pitch}.")
        if not 1 <= self.fall_steps <= EPISODE_STEPS:
            raise ValueError(f"fall_steps must be at least 1 and at most the {EPISODE_STEPS} actions "
                             f"of an episode, not {self.fall_steps}.")
        if self.fall_penalty < 0:
            raise ValueError(f"fall_penalty cannot be negative, not {self.fall_penalty}: 0 switches it off.")


@dataclass(frozen=True)
class StartSettings:
    """How the episodes begin during the training.

    The starting posture has the right leg in front. Its mirror, the two legs
    swapped, has the left one in front: with mirror_share at 0.5, half of the
    starts are mirrored, and no leg is favoured from the start.
    """

    mirror_share: float = 0.0  # share of the starts with the left leg in front; 0: never

    def check(self) -> None:
        """Stop with ValueError if a setting is impossible."""
        check_numbers(self)
        if not 0 <= self.mirror_share <= 1:
            raise ValueError(f"mirror_share must be between 0 and 1, not {self.mirror_share}.")


def check_numbers(settings) -> None:
    """Stop with ValueError if a setting is not a number of its type, or is nan or infinite."""
    for field in fields(settings):
        value = getattr(settings, field.name)
        # bool is a kind of int in Python: True would pass for 1.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field.name} must be a number, not {value!r}.")
        if field.type == "int" and not isinstance(value, int):
            raise ValueError(f"{field.name} must be a whole number, not {value}.")
        # A whole number too large for a float (10**400, from a file) is not finite either.
        if abs(value) > sys.float_info.max or not math.isfinite(value):
            raise ValueError(f"{field.name} must be a finite number, not {value}.")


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


def turned(x: float | torch.Tensor, z: float | torch.Tensor,
           angle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The point (x, z), turned by `angle` the way the joints of biped.xml turn.

    Every joint turns around the axis y, that goes from the right to the left
    of the robot. A positive angle leans the torso forward, and sends a leg
    backward: a point below the joint goes back.
    """
    cos, sin = torch.cos(angle), torch.sin(angle)
    return x * cos + z * sin, z * cos - x * sin


def ankles_of(positions: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Where each ankle is, and the angle of its foot: (x, z, angle), left then right.

    Found by following the leg from the pelvis, joint after joint; feet_of and
    sole_corners place the sole from there.
    """
    pitch = positions[:, PITCH]
    hip_x, hip_z = turned(0.0, -HIP_BELOW_PELVIS, pitch)
    hip_x, hip_z = positions[:, X] + hip_x, height_of(positions) + hip_z
    ankles = []
    for first in 3, 6:  # the columns of the left, then the right hip
        hip, knee, ankle = (positions[:, first + i] for i in range(3))
        # The angles add up: the knee turns with the thigh, the foot with the shin.
        thigh_x, thigh_z = turned(0.0, -THIGH, pitch + hip)
        shin_x, shin_z = turned(0.0, -SHIN, pitch + hip + knee)
        ankles.append((hip_x + thigh_x + shin_x, hip_z + thigh_z + shin_z, pitch + hip + knee + ankle))
    return ankles


def feet_of(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the feet are: their forward position and the height of their lowest point.

    Each result has one row per robot and two columns, left then right foot.
    The forward position is the one of the middle of the sole (m, as x); the
    height is the one of the lowest corner of the sole above the ground (m):
    about 0 when the foot stands on the ground.

    MuJoCo also computes these positions, but on its own data, robot by
    robot: here they come from the 9 positions alone, by following the leg
    from the pelvis, joint after joint.
    """
    forwards, heights = [], []
    for ankle_x, ankle_z, foot in ankles_of(positions):
        middle_x, _ = turned(SOLE_MIDDLE, -SOLE_BELOW_ANKLE, foot)
        _, heel_z = turned(SOLE_MIDDLE - HALF_SOLE, -SOLE_BELOW_ANKLE, foot)
        _, toe_z = turned(SOLE_MIDDLE + HALF_SOLE, -SOLE_BELOW_ANKLE, foot)
        forwards.append(ankle_x + middle_x)
        heights.append(ankle_z + torch.minimum(heel_z, toe_z))
    return torch.stack(forwards, dim=1), torch.stack(heights, dim=1)


def sole_corners(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The forward position and the height of the heel and of the toe of each sole (m).

    Four columns: left heel, left toe, right heel, right toe. A foot that rolls
    on its toe moves its heel, not its toe: the sliding is measured on them.
    """
    forwards, heights = [], []
    for ankle_x, ankle_z, foot in ankles_of(positions):
        for corner in SOLE_MIDDLE - HALF_SOLE, SOLE_MIDDLE + HALF_SOLE:
            x, z = turned(corner, -SOLE_BELOW_ANKLE, foot)
            forwards.append(ankle_x + x)
            heights.append(ankle_z + z)
    return torch.stack(forwards, dim=1), torch.stack(heights, dim=1)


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


# The mirror of an observation and of an action: the two legs swapped. The
# observation holds 5 numbers of the pelvis, then the angles of the left and of
# the right leg (columns 5-7, 8-10), then their speeds (11-13, 14-16); an action,
# the orders of the left leg (0-2), then of the right one (3-5). The legs are the
# same and turn around the same axis: swapping them needs no change of sign.
PELVIS_NUMBERS = 5
LEG = 3  # joints, and motors, per leg
_LEFT, _RIGHT = list(range(LEG)), list(range(LEG, 2 * LEG))
MIRROR_ACTION = _RIGHT + _LEFT
MIRROR_OBS = (list(range(PELVIS_NUMBERS))
              + [PELVIS_NUMBERS + i for i in MIRROR_ACTION]  # the angles of the joints
              + [PELVIS_NUMBERS + ACTION_DIM + i for i in MIRROR_ACTION])  # their speeds


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    """The observation of the mirrored robot: the same pelvis, the two legs swapped."""
    return obs[..., MIRROR_OBS]


def mirror_action(action: torch.Tensor) -> torch.Tensor:
    """The mirror of an action: the orders of the left leg go to the right one, and back."""
    return action[..., MIRROR_ACTION]


def orders_of(action: torch.Tensor) -> torch.Tensor:
    """The orders given to the motors, between -1 and 1 (1: full strength, see "gear" in biped.xml).

    The neural network can answer with any number. tanh squeezes it between -1
    and 1 without a sharp limit.
    """
    return torch.tanh(action)


def reward(positions: torch.Tensor, speeds: torch.Tensor, orders: torch.Tensor,
           settings: RewardSettings = RewardSettings()) -> torch.Tensor:
    """The score of each robot for one step. With the default settings: at most
    2.75, upright at 1.5 m/s or more.

    Going forward brings points, but they are multiplied by two numbers between
    0 and 1: `upright` is 1 when the torso is vertical, `tall` is 1 when the
    pelvis is at its standing height. Both drop quickly otherwise, so the robot
    gains little by throwing itself forward. Standing still brings 0.5 point.

    A target speed can bring points too, off by default (target_points 0):
    all of them at target_speed, fewer and fewer away from it, along a bell
    curve; they are multiplied by upright and tall as well, so a robot bent in
    two at the right speed does not get them.

    Two small costs are taken away: strong orders to the motors, and rocking
    the torso back and forth.

    This function only looks at the present moment. The terms of the walk
    (steps, lifted feet, alike steps) need to remember the past steps: they
    are in gait_reward below, and BipedEnv.step adds both scores.
    """
    s = settings
    upright = torch.exp(-s.pitch_strictness * positions[:, PITCH] ** 2)
    tall = torch.exp(-s.height_strictness * (height_of(positions) - STANDING_HEIGHT) ** 2)
    progress = s.alive_points + s.speed_points * speeds[:, X].clamp(s.slowest, s.fastest)
    if s.target_points:  # off: not even computed, the reward stays the same to the last digit
        progress = progress + s.target_points * torch.exp(-((speeds[:, X] - s.target_speed) / s.target_width) ** 2)
    costs = s.order_cost * (orders**2).sum(dim=1) + s.rocking_cost * speeds[:, PITCH] ** 2
    return upright * tall * progress - costs


@dataclass
class Gait:
    """What each robot remembers of its last steps, one value per robot.

    The reward of the walk needs it: a step is a movement that lasts, not
    something seen in a single position.
    """

    ahead: torch.Tensor  # 1: the left foot is in front, -1: the right one, 0: not known yet
    step_time: torch.Tensor  # s since the last step began
    widest: torch.Tensor  # m, largest gap between the feet since the last step began
    last_length: torch.Tensor  # m, widest gap of the last complete step; 0: none yet
    last_duration: torch.Tensor  # s, duration of the last complete step
    air_time: torch.Tensor  # s in the air of each foot, two columns: left, right
    longest_air: torch.Tensor  # s, the longest time in the air of each foot since the last step, two columns
    paused: torch.Tensor  # 1 if both feet stood side by side on the ground since the last step, else 0
    step_place: torch.Tensor  # m, forward position of the middle of the feet when the last step began

    @staticmethod
    def start(count: int, device: torch.device | str = "cpu") -> Gait:
        """The memory of `count` robots that have not moved yet."""
        zeros = [torch.zeros(count, device=device) for _ in range(5)]
        return Gait(*zeros, air_time=torch.zeros(count, 2, device=device),
                    longest_air=torch.zeros(count, 2, device=device), paused=torch.zeros(count, device=device),
                    step_place=torch.zeros(count, device=device))

    def forget(self, ended: torch.Tensor) -> None:
        """Clear the memory of the robots where `ended` is true: they begin a new episode."""
        for memory in vars(self).values():
            memory.masked_fill_(ended if memory.dim() == 1 else ended[:, None], 0)


def gait_reward(gait: Gait, forward: torch.Tensor, height: torch.Tensor,
                settings: RewardSettings = RewardSettings()) -> tuple[torch.Tensor, Gait]:
    """The points of the walk for one action, and the memory that follows.

    forward and height: where the feet are now (see feet_of). Five terms,
    each one switched off by 0:
    - a step: the foot that was behind passes in front by at least step_gap.
      The first foot that goes in front also counts. Moving the feet by a few
      millimetres around the same place brings nothing. With step_lift above
      0, the foot must also have been in the air that long since the last
      step: a foot dragged in front brings nothing. With step_travel above
      0, the middle of the feet must also have gone forward that much since
      the last step: quick short steps that open the feet wide but travel
      little bring nothing (the first step always counts). With pause_gap above 0, a
      step after a stop with both feet side by side on the ground (closer
      than pause_gap, both lower than lift_height) brings nothing either: the
      foot behind must pass the other in one move;
    - a stop: each second with both feet on the ground side by side (closer
      than pause_width) costs pause_cost, a gentler way to ask the same;
    - a lift: one foot in the air, the other on the ground, paid for each
      second, during longest_lift seconds at most. Both feet in the air is a
      jump: nothing;
    - a flight: both feet in the air, as between two strides of a run, paid
      for each second with flight_points, during longest_lift seconds at most
      (the feet must come down);
    - symmetry: when a step ends, it is compared with the previous one, made
      by the other foot. Their difference in length (widest gap between the
      feet) and in duration, each divided by their mean, costs symmetry_cost.
      Alike steps cost nothing; the first complete step has nothing to be
      compared with.
    """
    s = settings
    gap = forward[:, 0] - forward[:, 1]  # positive when the left foot is in front
    # Which foot is clearly in front now: 1, -1, or 0 when they are close.
    now = torch.where(gap >= s.step_gap, 1.0, torch.where(gap <= -s.step_gap, -1.0, 0.0))
    stepped = (now != 0) & (now != gait.ahead)
    step_time = gait.step_time + ACTION_SECONDS
    # A step is complete when the next one begins: from one change of the front foot to the next.
    complete = stepped & (gait.ahead != 0)
    length, duration = gait.widest, step_time
    compared = complete & (gait.last_length > 0)
    difference = ((length - gait.last_length).abs() / ((length + gait.last_length) / 2)
                  + (duration - gait.last_duration).abs() / ((duration + gait.last_duration) / 2))
    # where computes both sides: the division is done even where nothing is compared (0/0 there).
    symmetry = torch.where(compared, difference, 0.0)

    up = height > s.lift_height
    air_time = torch.where(up, gait.air_time + ACTION_SECONDS, 0.0)
    longest_air = torch.maximum(gait.longest_air, air_time)
    paid = stepped
    if s.step_lift:  # off: not even computed, the reward stays the same to the last digit
        # The foot that comes in front: the left one (column 0) when the gap is positive.
        foot = torch.where(now > 0, 0, 1)
        carried = longest_air.gather(1, foot[:, None])[:, 0]
        paid = stepped & (carried >= s.step_lift - 1e-6)  # 1e-6: 5 x 0.02 in float32 is just under 0.1
    place = forward.mean(dim=1)  # the middle of the feet
    if s.step_travel:  # off: not even computed
        travelled = (place - gait.step_place >= s.step_travel - 1e-6) | (gait.ahead == 0)
        paid = paid & travelled
    paused = gait.paused
    if s.pause_gap:  # off: not even computed, the reward stays the same to the last digit
        together = (gap.abs() < s.pause_gap) & ~up.any(dim=1)
        paused = torch.where(together, 1.0, gait.paused)
        paid = paid & (paused == 0)
        paused = torch.where(stepped, 0.0, paused)  # a new step begins: forget the stop
    stopped = 0.0
    if s.pause_cost:  # off: not even computed
        stopped = ((gap.abs() < s.pause_width) & ~up.any(dim=1)).float()
    one_foot_up = up[:, 0] ^ up[:, 1]  # ^: one or the other, not both
    lifted = one_foot_up & (air_time.max(dim=1).values <= s.longest_lift + 1e-6)
    flying = 0.0
    if s.flight_points:  # off: not even computed
        flying = (up.all(dim=1) & (air_time.min(dim=1).values <= s.longest_lift + 1e-6)).float()

    score = (s.step_points * paid + s.lift_points * ACTION_SECONDS * lifted + s.flight_points * ACTION_SECONDS * flying
             - s.symmetry_cost * symmetry - s.pause_cost * ACTION_SECONDS * stopped)
    memory = Gait(
        ahead=torch.where(stepped, now, gait.ahead),
        step_time=torch.where(stepped, 0.0, step_time),
        widest=torch.where(stepped, gap.abs(), torch.maximum(gait.widest, gap.abs())),
        last_length=torch.where(complete, length, gait.last_length),
        last_duration=torch.where(complete, duration, gait.last_duration),
        air_time=air_time,
        longest_air=torch.where(stepped[:, None], air_time, longest_air),  # from this step on
        paused=paused,
        step_place=torch.where(stepped, place, gait.step_place),
    )
    return score, memory


def is_falling(positions: torch.Tensor, fall: FallSettings = FallSettings()) -> torch.Tensor:
    """True for each robot whose pelvis is too low, or that leans too much."""
    return (height_of(positions) < fall.lowest_height) | (positions[:, PITCH].abs() > fall.largest_pitch)


def count_falling_steps(falling_steps: torch.Tensor, positions: torch.Tensor,
                        fall: FallSettings = FallSettings()) -> torch.Tensor:
    """One more action spent falling, or back to 0 if the robot caught itself."""
    # where(condition, a, b) takes a where the condition is true, b elsewhere.
    return torch.where(is_falling(positions, fall), falling_steps + 1, 0)


def has_diverged(positions: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
    """True for each robot whose simulation gave impossible numbers.

    isfinite is false for "nan" (not a number) and for infinity. all(dim=1):
    for the 9 numbers of the robot.
    """
    return ~(torch.isfinite(positions) & torch.isfinite(speeds)).all(dim=1)


def how_episodes_end(falling_steps: torch.Tensor, steps: torch.Tensor, diverged: torch.Tensor,
                     fall: FallSettings = FallSettings()) -> tuple[torch.Tensor, torch.Tensor]:
    """Which robots have just fallen, and which have reached the end of the 16 seconds.

    A robot falls after fall.fall_steps actions in a row spent falling. A fall at
    the last action is a fall, not the end of the time. A diverged simulation
    is neither.
    """
    fallen = (falling_steps >= fall.fall_steps) & ~diverged
    time_over = (steps >= EPISODE_STEPS) & ~fallen & ~diverged
    return fallen, time_over


def mirrored(positions: torch.Tensor) -> torch.Tensor:
    """The same positions with the two legs swapped: the left leg takes the angles of the right one.

    The two legs of biped.xml are the same, and every joint turns around the
    same axis: the mirror of a posture is a posture of the robot too.
    """
    return torch.cat([positions[:, :3], positions[:, 6:9], positions[:, 3:6]], dim=1)


def draw_starts(count: int, generator: torch.Generator, mirror_share: float = 0.0) -> torch.Tensor:
    """The starting positions of `count` robots: standing, with small random differences.

    They are small, because the robot has to learn to walk, not to catch itself.
    Without any, all the robots would begin in the same way. randn gives
    numbers that follow the bell curve: most of them between -1 and 1, rarely
    beyond 3. The generator produces them: started from the same seed, it always
    gives the same ones.

    mirror_share: the share of the robots that start mirrored, left leg in
    front (StartSettings). At 0, no other number is drawn: the starts are
    those of the lesson, to the last digit.
    """
    random = torch.randn(count, 1 + ACTION_DIM, generator=generator, device=generator.device)
    positions = torch.zeros(count, 9, device=generator.device)
    positions[:, PITCH] = START_PITCH_SPREAD * random[:, 0]
    middle = torch.tensor(START_JOINTS, device=generator.device)
    positions[:, JOINTS] = middle + START_JOINTS_SPREAD * random[:, 1:]
    if mirror_share:
        # rand: numbers between 0 and 1, evenly spread; below the share, the robot starts mirrored.
        flip = torch.rand(count, generator=generator, device=generator.device) < mirror_share
        positions = torch.where(flip[:, None], mirrored(positions), positions)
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
    The evaluation also uses reset_to(starts), to choose the first starts.
    """

    obs_dim = OBS_DIM
    action_dim = ACTION_DIM

    def __init__(self, num_envs: int, seed: int = 0, use_graph: bool = True,
                 reward: RewardSettings = RewardSettings(), fall: FallSettings = FallSettings(),
                 start: StartSettings = StartSettings()):
        """Put `num_envs` bipeds on the GPU.

        reward, fall, start: the settings of the exercise; checked here (ValueError).
        use_graph: replay the physics and the restarts as CUDA graphs (lesson
        00). Only the tests set it to False, to check that the result is the same.
        """
        import mujoco_warp as mjw
        import warp as wp

        if num_envs < 1:
            raise ValueError(f"At least one biped is needed, not {num_envs}.")
        reward.check()
        fall.check()
        start.check()
        self.num_envs = num_envs
        self.reward_settings, self.fall, self.start = reward, fall, start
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
        self.gait = Gait.start(num_envs, "cuda")  # what each robot remembers of its steps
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

    def reset_to(self, starts: torch.Tensor) -> torch.Tensor:
        """Put every robot at a chosen start (for the evaluation); return the observations.

        starts: the 9 positions of each robot, shape (robots, 9), for example
        torch.stack([episode_start(seed) for seed in seeds]): robot i then
        begins as episode seeds[i] begins in the window. Only this first start
        is chosen: an episode that ends goes on with a random start, as in the
        training.
        """
        if tuple(starts.shape) != (self.num_envs, 9):
            raise ValueError(f"One start of 9 positions per robot is needed, shape ({self.num_envs}, 9), "
                             f"not {tuple(starts.shape)}.")
        self._restart(torch.ones(self.num_envs, dtype=torch.bool, device="cuda"))
        # copy_ writes into the existing memory, the one MuJoCo Warp reads.
        self.positions.copy_(starts)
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
        self.falling_steps = count_falling_steps(self.falling_steps, self.positions, self.fall)
        fallen, time_over = how_episodes_end(self.falling_steps, self.steps, diverged, self.fall)
        for name, ended in ("falls", fallen), ("time_limits", time_over), ("diverged", diverged):
            self.counts[name] += ended.sum()

        score = reward(self.positions, self.speeds, orders, self.reward_settings)
        walk, self.gait = gait_reward(self.gait, *feet_of(self.positions), self.reward_settings)
        score = score + walk
        score = torch.where(fallen, score - self.fall.fall_penalty, score)
        # The results must always be usable numbers: one broken simulation must
        # not spoil the computations made on the whole batch.
        score = torch.where(diverged, -self.fall.fall_penalty, score)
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
        starts = draw_starts(self.num_envs, self.generator, self.start.mirror_share)
        self.positions.copy_(torch.where(ended[:, None], starts, self.positions))
        self.steps.masked_fill_(ended, 0)  # writes 0 where `ended` is true
        self.falling_steps.masked_fill_(ended, 0)
        self.gait.forget(ended)
