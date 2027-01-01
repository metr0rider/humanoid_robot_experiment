# Lesson 02 — A 2D biped learns to walk

## Goal

Teach a robot with two legs to walk, with the PPO of lesson 01. The robot is a **biped** in two dimensions, a torso and two legs with six motors, that can fall forward or backward but not sideways.

The same robot and the same code also give four other behaviours, each from its own settings of the reward: it stands still, it limps, it runs, and, stopped early in its training, it falls.

By the end of this lesson, you will know:

- what changes from a pendulum to a biped: 17 observed numbers instead of 3, 6 motors instead of 1, falls that end the episode;
- how a reward says what walking is, one term after another, and how a robot finds the easiest way to get the points instead of walking;
- how a mirror loss, added to PPO, makes the two legs act alike;
- how one reward with different settings, saved in small files called presets, gives five behaviours;
- how to measure whether a robot really walks, and not only whether it gets points;
- how to train the walk yourself, in about 7.5 minutes on the Jetson, or watch the policies given with the lesson without training.

**Before you start**: [lesson 01](../01-reinforcement-learning-pendulum/README.md), where PPO is explained step by step, and [lesson 00](../00-mujoco-warp-pytorch-basics/README.md), for MuJoCo, MuJoCo Warp and PyTorch tensors. This lesson only recalls PPO; it explains what is new.

## Setup

**The same environment as lessons 00 and 01**: the same packages, at the same versions, in `requirements-jetson.txt`. If you have already set it up for one of them, there is nothing to install: activate it and go on.

From the root of the repository, once you have cloned the repository (the `git clone` and `cd` of step 3 of [`INSTALL.md`](../../INSTALL.md)):

```bash
# The first time only: a virtual environment, then PyTorch from its own index (INSTALL.md, steps 3 and 4)
python3 -m venv ~/venvs/humanoid
source ~/venvs/humanoid/bin/activate
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0

# The packages this lesson asks for, at their exact versions, then the check
pip install -r lessons/02-biped-walking/requirements-jetson.txt
python check_setup.py           # ends with "OK: … Your setup is ready."
```

In every new terminal, activate the environment again: `source ~/venvs/humanoid/bin/activate`. These versions were tested on an NVIDIA Jetson AGX Thor (JetPack 7, CUDA 13). Why PyTorch comes from its own index, what each package is for, and what to do when the check fails: [`INSTALL.md`](../../INSTALL.md).

## Concepts

### From a pendulum to a biped

The learning is the one of lesson 01: an actor that chooses the actions, a critic that predicts the return, the advantage, the clipped loss. The file [`ppo.py`](ppo.py) is the same as in lesson 01, except for the size of its networks: 128 neurons per layer instead of 64, since a biped is harder to drive than a pendulum. What changes is the exercise:

| | Pendulum (lesson 01) | Biped (this lesson) |
|---|---|---|
| What the agent observes | 3 numbers | 17 numbers |
| What it controls | 1 motor | 6 motors |
| Neurons per layer | 64 | 128 |
| Weights of the actor | 4 481 | 19 590 |
| An episode | 10 s, 500 actions | 16 s at most, 800 actions |
| How an episode ends | the time limit only | a fall, or the time limit |
| The reward | the height of the ball | several terms, each with its setting |
| Actions in a training | 20 million | 50 million |

The actor of the biped holds 17 × 128 + 128 weights in its first layer, 128 × 128 + 128 in the second and 128 × 6 + 6 in its output: 19 590 numbers to learn, plus the 6 spreads of its noise, one per motor.

Four settings of PPO differ from the pendulum:

| Setting | Pendulum | Biped | Why |
|---|---|---|---|
| `gamma` | 0.995 | 0.99 | a reward 69 actions later (1.4 s) counts half, instead of 138 actions later |
| `reward_scale` | 0.1 | 1 | the rewards are not made smaller |
| `max_change` | 0.02 | none | no limit on the KL divergence |
| `entropy_weight` | 0 | 0.005 | a small bonus for keeping noise |

`gamma` and `entropy_weight` are values used with RSL-RL, which I reproduced by hand for the first version of this robot. The two additions of lesson 01, smaller rewards and the limit on the KL divergence, were compared on this biped with 3 **seeds** of 20 million actions each (a seed is the number that fixes the random draws of a training: the first weights, the starts, the noise of the actions): with them, the mean return was 1 807; without them, 1 764. With 3 seeds, such a small gap cannot be told from chance. The limit almost never acted: the noise of the biped stays large enough that an update cannot move the policy far. The simplest version was kept: without them.

### Many robots at once

The biped learns from 1 024 robots simulated together on the GPU by MuJoCo Warp, as the pendulums of lesson 01. Each one takes 64 actions, then PPO learns from the 65 536 actions of the collection: 762 updates make the 50 million actions of a training. On the Jetson, simulation and learning together run at about 111 000 actions per second.

This is the method of Rudin et al. (2021): thousands of robots on one GPU, and PPO, teach a robot to walk in minutes instead of days. A biped falls often at the start, so many tries are needed: here, 50 million actions of 20 ms are 11.6 days of walking, learned in 7.5 minutes.

The time limit and the fall are the two kinds of end of lesson 01. On the pendulum, only the time limit happened. Here both do. A fall is a real failure: nothing more to win, and a penalty. At the end of the 16 seconds, the robot could have gone on walking: the critic still counts what it would have won next. Measured on this biped with 3 seeds of 50 million actions: when the end of the 16 seconds was counted as a failure, the mean return of the trained robots was 1 953; counted apart, 2 060, with no fall in either case. The two are told apart.

### What walking is: a reward made of terms

On the pendulum, the reward was the height of the ball: there was only one way to get it. For a biped, "walk" has to be turned into numbers, and every number can be reached in a way nobody wanted. Walking is only one **gait**, one way of moving the legs; running and hopping are others.

The reward of the biped is a sum of **terms**: each gives points, or takes some away, for one thing. Each term has its settings, such as how many points it gives. The first ones only look at the present moment: going forward, staying upright, staying high. Others need to remember the past steps: a step is a movement that lasts, not something seen in a single position. Each one is explained in *The reward and the loss, term by term*, at the end of *The environment*.

A robot does not learn what the person who wrote the reward meant. It learns what pays: finding a way to get the points without doing what was meant is called **reward hacking**. With a reward that only paid the speed, the trained biped went forward at 1.66 m/s, upright, but almost only one foot made steps: 1.38 steps per second for the right foot, 0.03 for the left one. Nothing in the reward asked both feet to work. Each term of the walk was added after a robot showed that it was missing; *What went wrong* tells the story.

Two ways are used for walking robots:

- **A clock**, or gait clock: the reward follows a rhythm given in advance, and says when each foot should be in the air and when on the ground. Siekmann et al. (2021) get standing, walking, hopping, running and skipping from one such reward, only by changing its settings. But the rhythm is imposed, and the robot must also be told the time of the clock.
- **No clock**: the reward pays what is seen, such as one foot in the air and the other on the ground, or the time a foot stays in the air. van Marum et al. (2023) start with a clock, then switch to a reward of the time each foot is in the air, since a fixed rhythm suits rough ground poorly. van Marum et al. (2024) use no clock at all: with only the terms that follow the speed and the direction asked, their robot hops on both feet; a reward for one foot on the ground makes it walk.

This lesson has no clock: the robot chooses its own rhythm. Its terms are close to those of van Marum et al., but not the same formulas.

### The two legs alike: the mirror loss

The first trainings of the biped never used both legs alike. In the first tries, the right foot made almost all the steps, staying in front, and the left one followed it, low: first with the reward that only paid the speed, then with the first rewards of the walk. Once both feet made real steps, the robot limped, four tries in a row: the steps of one leg were longer, or slower, than those of the other. A larger cost on unlike steps made the limp worse, and starting half of the robots with the other leg in front was not enough (*What went wrong*).

A new idea fixed it, from Yu, Turk and Liu (2018). Take a situation of the robot, and its **mirror**: the same pelvis, the two legs swapped. A policy without a preferred leg answers the mirror of a situation with the mirror of its answer. The gap between the two is the **mirror loss**, added to the loss of PPO at each batch. It is 0 when the two legs act alike, larger otherwise, and the actor learns to make it smaller, as it learns everything else.

Why was it needed? The two legs of the biped are the same, and a good walk uses them alike: what the left leg does at one moment, the right leg does half a step later. But PPO cannot know it. For the network, the 17 numbers it sees and the 6 orders it gives are only numbers: nothing tells it that the left hip and the right hip are the same joint, on two sides of the robot. For it, the two legs are independent, and nothing stops it from giving each leg a different role. The mirror loss is what tells it, at each batch, that the robot is symmetric.

The mirror of this robot is simple: its two legs are the same, and every joint turns around the same axis. Swapping the legs swaps columns, with no change of sign:

```python
# From biped_env.py:
def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    """The observation of the mirrored robot: the same pelvis, the two legs swapped."""
    return obs[..., MIRROR_OBS]


def mirror_action(action: torch.Tensor) -> torch.Tensor:
    """The mirror of an action: the orders of the left leg go to the right one, and back."""
    return action[..., MIRROR_ACTION]
```

The loss, in [`biped.py`](biped.py):

```python
# From biped.py:
def mirror_loss(policy: ppo.Policy, obs: torch.Tensor) -> torch.Tensor:
...
    actions, mirrored, noise = mirror_parts(policy, obs)
    gap = ((actions - mirrored) ** 2 / (2 * noise.detach())).sum(-1).mean()
    log_std = policy.log_std
    return gap + ((log_std - biped_env.mirror_action(log_std)) ** 2).sum()
```

`actions` are the answers of the actor to the situations of the batch, `mirrored` the mirrors of its answers to the mirrored situations. Two differences from Yu et al.:

- the gap is divided by the noise of the actions. The noise falls from 0.61 to about 0.11 during a training; a plain squared gap, as in the paper, would weigh much less at the end than at the start. Divided by the noise, it keeps the same weight, as the loss of PPO does. The noise in this division is not learned (`detach`): otherwise, the actor could lower the loss by making more noise;
- the second part makes the noise of the two legs alike too.

Why in the loss, and not in the reward? Yu et al. explain it: this gap depends on the weights of the actor themselves. PPO learns from rewards that the actions earned in the world; a reward that changes when the weights change breaks this. In the loss, its gradient is computed directly, as for the rest. `ppo.py` gives a place for such an extra loss, the same in both lessons:

```python
# From ppo.py:
if extra_loss is not None:
    loss = loss + extra_loss(policy, obs[batch])
```

Its weight, `mirror_weight`, was chosen by a rule written before the runs: the largest weight that lowers the mirror gap without losing more than 10 % of the mean reward, measured on short runs of 2 million actions. The weights 0.01, 0.1, 1 and 10 were tried; 1 was the largest that kept 90 % (97 %); 10 kept 81 %.

The effect, measured on the gallery: the robots trained without the loss had a **mirror gap** of 7.7 to 9.3 at the end (the gap between the answer and the mirror of the answer, in widths of the noise, for each motor on average). In the first training with the loss, it stayed between 0.03 and 0.06 from start to end, and the steps of both feet became the same, in length and in duration.

Two limits. A policy without a preferred leg can still limp: the mirror of a limp on the left leg is a limp on the right one. And a symmetric policy can stay stuck in a symmetric pose, as Abdolhosseini et al. (2019) show: if the situation is its own mirror, the answer is its own mirror too, and the robot never puts one foot in front. They start from poses that are not symmetric, with random noise on each joint. Here the starting pose has the right leg slightly in front, with a small random spread on each joint (*The environment*); for the walk and the run, half of the robots start with the left leg in front instead (`mirror_share` 0.5), so that no leg is favoured from the start.

### Presets: five behaviours from one reward

Every term of the reward, and every setting of PPO, is an option of the training: `python biped.py train --speed-points 3` pays twice as many points for each m/s. A behaviour needs many options together; a **preset** keeps them in a small file of [`presets/`](presets/), in the same format as the settings saved after a training:

```bash
python biped.py train --preset walk     # the settings of presets/walk.json
```

An option given on the command line still wins over the preset: `--preset walk --seed 7` trains the walk with another seed. Without `--out`, the weights go to `checkpoints/walk.npz`.

Four presets give four behaviours; the fifth, the fall, is the walk stopped early:

| Behaviour | Preset | What it asks |
|---|---|---|
| stand | `stand` | a target speed of 0 m/s; no term of the walk; 12.5 million actions |
| limp | `limp` | 0.75 m/s and the terms of the walk, with a large cost on unlike steps and no mirror loss |
| walk | `walk` | 0.75 m/s, the terms of the walk, the mirror loss and mirrored starts |
| run | `run` | 1.6 m/s, the terms of the walk, and points for both feet in the air |
| fall | `walk`, `--save-at 2` | the weights of the walk at 2 % of its training |

The idea is the one of Siekmann et al. (2021), several behaviours from the settings of one reward, without their clock. The settings that differ between the presets are in *The reward and the loss, term by term*; what each one gives is in *Results*.

`--save-at 2,5,10,25` also saves the weights at these percents of the training: `checkpoints/walk.at02.npz` is the walk after 2 % of its training, about 1 million actions. It is the same robot as the walk, earlier, and at that stage it falls.

### Measuring a walk

The return says how many points a robot got, not how it got them. In the gallery, a robot making quick short steps, 4.4 per second, earned 2 950 points per episode; a robot that walked earned 2 163. [`evaluate.py`](evaluate.py) plays episodes without noise and measures what a person would look at: the speed, the height of the pelvis, the tilt of the torso, the steps of each foot (how many per second, how long, how quick), the sliding of the feet on the ground, the time with both feet in the air, and the time with both feet side by side on the ground.

Each behaviour has its definition, written before its trainings, from these measures; the walk was made stricter each time a robot passed it without walking well (*What went wrong*):

| Behaviour | Its definition |
|---|---|
| all but fall | no fall; upright: the torso leans 10° at most on average, 30° at most at any moment |
| stand | slower than 0.1 m/s, forward or back; the pelvis at 90 % of its standing height at least |
| walk | 0.5 to 1.0 m/s; pelvis at 85 % at least; each foot makes steps, the one that steps less at least 70 % as often as the other; steps of 0.25 m at least, 3 per second at most in all; the steps of each foot at least 90 % of those of the other, in length and in duration; sliding 0.10 m/s at most; both feet in the air 5 % of the time at most, side by side on the ground 10 % at most |
| limp | 0.5 to 1.0 m/s; pelvis at 85 % at least; one foot makes less than half of the steps of the other, or steps shorter or quicker than 70 % of those of the other |
| run | 1.3 m/s at least; pelvis at 80 % at least; alternating feet, as the walk; both feet in the air 10 % of the time at least |
| fall | falls before the end of the 16 s |

The protocol is the one of lesson 01: 10 episodes (seeds 0 to 9), then 100 others (seeds 100 to 199). A behaviour is reached when at least 9 of the first 10 succeed, then at least 90 of the 100 others. van Marum et al. (2024) ask the same of walking robots: measures that anyone can repeat, rather than videos.

```bash
python evaluate.py --behaviour run --weights policies/run.npz
```

## The robot

A torso and two legs, described in [`biped.xml`](biped.xml). Here are the parts that matter: the time step, the three joints that tie the pelvis to the world, one leg (the other is the same), and the motors.

```xml
<!-- From biped.xml: -->
<option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" iterations="10" ls_iterations="10"/>
...
<body name="pelvis" pos="0 0 0.745">
...
  <joint name="root_x" type="slide" axis="1 0 0" damping="0.1"/>
  <joint name="root_z" type="slide" axis="0 0 1" damping="0.1"/>
  <joint name="root_pitch" type="hinge" axis="0 1 0" damping="1.0"/>
  <geom name="pelvis" type="box" size="0.13 0.13 0.09" mass="5" rgba="0.2 0.35 0.85 1"/>
  <geom name="torso" type="capsule" fromto="0 0 0.02  0 0 0.38" size="0.085" mass="8" rgba="0.2 0.35 0.85 1"/>
...
  <body name="left_thigh" pos="0 0.105 -0.07">
    <joint name="left_hip" type="hinge" axis="0 1 0" range="-1.2 1.2"/>
    <geom name="left_thigh" type="capsule" fromto="0 0 0  0 0 -0.30" size="0.055" mass="2" rgba="0.85 0.35 0.2 1"/>
    <body name="left_shin" pos="0 0 -0.30">
      <joint name="left_knee" type="hinge" axis="0 1 0" range="-0.1 2.2"/>
      <geom name="left_shin" type="capsule" fromto="0 0 0  0 0 -0.30" size="0.043" mass="1.4" rgba="0.9 0.65 0.25 1"/>
      <body name="left_foot" pos="0 0 -0.30">
        <joint name="left_ankle" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
        <geom name="left_foot" type="box" pos="0.075 0 -0.035" size="0.15 0.065 0.04" mass="0.8" rgba="0.25 0.7 0.35 1"/>
      </body>
    </body>
  </body>
...
<actuator>
  <motor name="left_hip" joint="left_hip" gear="35"/>
  <motor name="left_knee" joint="left_knee" gear="30"/>
  <motor name="left_ankle" joint="left_ankle" gear="18"/>
...
</actuator>
```

| Element | What it says |
|---|---|
| `option` | steps of 5 ms; `implicitfast` is the **integrator**, the way each step is computed from the one before, and it stays stable with the friction of the joints; 10 tries to find the forces of the contacts, against 100 by default, enough for this robot |
| `body name="pelvis"` | the pelvis, 0.745 m above the ground when the robot stands; the torso and the legs hang from it |
| `root_x`, `root_z` | two **slide** joints: the pelvis moves forward and back, up and down |
| `root_pitch` | a hinge: the pelvis leans forward or back. Nothing else can move: no joint lets the robot fall sideways or turn, so it lives in a plane |
| `geom name="pelvis"`, `"torso"` | a box of 5 kg and a capsule of 8 kg |
| `left_hip`, `left_knee`, `left_ankle` | three hinges around the same axis `y`, each with its `range` in radians; the knee goes from −0.1 (almost straight) to 2.2 (126°): it cannot bend forward |
| `left_thigh`, `left_shin` | two capsules of 0.30 m, 2 kg and 1.4 kg |
| `left_foot` | a box of 0.30 m long, 0.8 kg, whose middle is 7.5 cm in front of the ankle |
| `motor` | one per joint; the order goes from −1 to 1, and `gear` is the strength: 35 N·m at the hip, 30 at the knee, 18 at the ankle |

The whole robot weighs 21.4 kg. Each leg has the same motors, the same masses and the same ranges as the other: this is why the mirror of a situation is a situation of the robot too.

The starting pose has the knees slightly bent and the legs slightly apart (*The environment*). The robot of this lesson cannot fall sideways: walking is hard enough to learn with this help.

## The environment

The rules of the exercise are in [`biped_env.py`](biped_env.py). Its class `BipedEnv` simulates 1 024 bipeds together on the GPU, as `PendulumEnv` did. In short:

| Question | For the biped |
|---|---|
| What the agent sees | the height, the lean and the speeds of the pelvis; the angles and speeds of the six joints |
| What it does | it gives an order to each of the six motors, 50 times per second |
| What it receives | points for going forward upright, for its steps, minus some costs |
| When it stops | when it falls, or after 16 seconds |

**Observation**: 17 numbers.

```python
# From biped_env.py:
obs = torch.cat([
    torch.stack([height_of(positions), positions[:, PITCH]], dim=1),
    speeds[:, :3],
    positions[:, JOINTS],
    speeds[:, JOINTS],
], dim=1)
```

In order: the height of the pelvis (m), its lean (rad, positive forward), the three speeds of the pelvis (forward, up, lean), the angles of the six joints (left hip, knee, ankle, then right), and their six speeds. The distance already covered is left out: walking is the same everywhere, and the network has nothing to learn from it. A violent fall can give huge speeds: every number is kept between −10 and 10.

Unlike the pendulum, no angle needs a sine and a cosine: no joint of the biped makes full turns, and a robot that leans more than 0.7 rad is falling. The numbers are given as they are, in metres, radians and their speeds per second.

**Action**: six numbers, one per motor. As on the pendulum, `tanh` squeezes each one between −1 and 1, then the motor multiplies it by its `gear`: an action of 1 at the hip gives 35 × tanh(1) = 26.7 N·m. Each action lasts 20 ms, 4 steps of the physics.

**Reward**: points for going forward upright and for the steps, minus some costs. Every term is explained in *The reward and the loss, term by term*, at the end of this section.

**The fall.** A robot falls when its pelvis is lower than 0.5 m, or when it leans more than 0.7 rad (40°), during 3 actions in a row:

```python
# From biped_env.py:
def is_falling(positions: torch.Tensor, fall: FallSettings = FallSettings()) -> torch.Tensor:
    """True for each robot whose pelvis is too low, or that leans too much."""
    return (height_of(positions) < fall.lowest_height) | (positions[:, PITCH].abs() > fall.largest_pitch)
```

A robot that catches itself within the 3 actions goes on. A fall costs 10 points (`fall_penalty`) and ends the episode: it is a failure, nothing more to win. These settings are saved with the weights of each training: `render` and `evaluate.py` use the same ones.

**Episode**: 800 actions, 16 seconds at most. Every robot starts standing, at rest, in the same pose with small random differences: knees slightly bent (0.12 rad), the right leg slightly in front (the right hip at −0.03 rad, the left one at +0.03), each joint changed by about 0.01 rad, the lean by about 0.015 rad. They are small on purpose: the robot has to learn to walk, not to catch itself. With `mirror_share` 0.5 (presets `walk` and `run`), half of the starts of the training have the left leg in front instead. The measures of `evaluate.py` always start with the right leg in front.

**Two kinds of end**: a fall is a failure; the end of the 16 seconds is a time limit, where the robot would have gone on scoring (*Many robots at once*). A third one, rare, is a simulation that gives impossible numbers: it counts as a failure too.

### The reward and the loss, term by term

Two sums decide what the biped learns, and they should not be mixed up:

- the **reward** is given by the environment to each robot after each action, 50 times per second. It says how good this moment is. The robot tries to collect as much of it as possible over an episode: its return;
- the **loss** is computed by PPO, once per batch, during the update. It says how the weights of the network should change. The optimizer makes it as small as possible.

The rewards enter the loss through the advantage of each action: how much better the rewards that followed it were than the critic expected (lesson 01, *The advantage*).

**The reward.** Each term either gives points (a **reward**, with a plus sign), takes some away (a **cost**, or penalty, with a minus sign), or multiplies other terms by a number between 0 and 1. The robot only receives the total, one number per action: it never sees the terms one by one. Here it is, for one action of 20 ms:

$$
r = u \cdot t \cdot \left( a + s + g \right) + P_{\text{step}} + P_{\text{lift}} + P_{\text{flight}} - \left( C_{\text{orders}} + C_{\text{rocking}} + C_{\text{pause}} + C_{\text{symmetry}} + C_{\text{fall}} \right)
$$

The first part, the present moment, is the function `reward`:

```python
# From biped_env.py:
def reward(positions: torch.Tensor, speeds: torch.Tensor, orders: torch.Tensor,
           settings: RewardSettings = RewardSettings()) -> torch.Tensor:
...
    s = settings
    upright = torch.exp(-s.pitch_strictness * positions[:, PITCH] ** 2)
    tall = torch.exp(-s.height_strictness * (height_of(positions) - STANDING_HEIGHT) ** 2)
    progress = s.alive_points + s.speed_points * speeds[:, X].clamp(s.slowest, s.fastest)
    if s.target_points:  # off: not even computed, the reward stays the same to the last digit
        progress = progress + s.target_points * torch.exp(-((speeds[:, X] - s.target_speed) / s.target_width) ** 2)
    costs = s.order_cost * (orders**2).sum(dim=1) + s.rocking_cost * speeds[:, PITCH] ** 2
    return upright * tall * progress - costs
```

The steps need a memory: a second function, `gait_reward`, remembers for each robot which foot was in front, how long each foot has been in the air, and how long the last step lasted. The fall is added by `step` in `BipedEnv`. Every term, with its value in the preset `walk`:

| Term | What it computes | What it stands for | Gives or takes | `walk` |
|---|---|---|---|---|
| $u$, `upright` | $e^{-3\theta^2}$, $\theta$ the lean of the torso in radians | standing straight: 1 when the torso is vertical, 0.91 at 10°, 0.23 at 40° | × multiplies $a$, $s$, $g$ | strictness 3 |
| $t$, `tall` | $e^{-12(h - 0.745)^2}$, $h$ the height of the pelvis in metres | standing high: 1 at the standing height, 0.89 when 10 cm lower | × multiplies $a$, $s$, $g$ | strictness 12 |
| $a$, `alive_points` | a fixed number at each action | still being up: falling early loses all the points that would have followed | + reward | 0.5 |
| $s$, `speed_points` | $1.5 \times v$, the forward speed $v$ in m/s kept between −0.5 and 1.5 | going forward, as fast as possible; going back makes it negative | + reward (− when going back) | 0, off |
| $g$, `target_points` | $1.5 \, e^{-((v - 0.75)/0.25)^2}$ | going at the speed asked: 1.5 at 0.75 m/s, 0.55 at 0.5 or 1.0 m/s, almost 0 standing still | + reward | 1.5 at 0.75 m/s, width 0.25 |
| $P_{\text{step}}$, `step_points` | 20 points, once, when the foot behind passes in front by 0.35 m (`step_gap`), if it was in the air at least 0.1 s (`step_lift`) and the middle of the feet went 0.28 m forward since the last step (`step_travel`) | a real step: a dragged foot, or wide steps that travel little, bring nothing | + reward | 20 |
| $P_{\text{lift}}$, `lift_points` | 5 points per second (0.1 per action) while one foot is in the air and the other on the ground, during 0.5 s at most (`longest_lift`) | carrying a foot, as in a walk | + reward | 5 per second |
| $P_{\text{flight}}$, `flight_points` | points per second while both feet are in the air, during 0.5 s at most | the moment of a run when nothing touches the ground | + reward | 0, off |
| $C_{\text{orders}}$, `order_cost` | $0.015 \sum_{i=1}^{6} o_i^2$, $o_i$ the order of motor $i$, between −1 and 1: 0.09 at most | strong orders to the motors: spending effort for nothing | − cost | 0.015 |
| $C_{\text{rocking}}$, `rocking_cost` | $0.05 \, \omega^2$, $\omega$ the speed of the lean in rad/s | rocking the torso back and forth | − cost | 0.05 |
| $C_{\text{pause}}$, `pause_cost` | 5 points per second (0.1 per action) while both feet are on the ground and closer than 0.10 m (`pause_width`) | stopping with the feet side by side instead of stepping | − cost | 5 per second |
| $C_{\text{symmetry}}$, `symmetry_cost` | when a step ends, its difference with the previous one, made by the other foot: the gap in length divided by their mean length, plus the gap in duration divided by their mean duration | a limp: one step longer or slower than the other | − cost | 1 |
| $C_{\text{fall}}$, `fall_penalty` | 10 points, once, at the fall | falling: the episode ends, nothing more to win | − cost | 10 |

A foot is in the air above 3 cm (`lift_height`). Each term is switched off by 0, and each setting is an option of `python biped.py train`, with the same name: `--step-points 10`. All the terms are added up at each action. Only staying alive and going forward are multiplied by $u$ and $t$: a robot that throws itself forward or crouches to go faster sees these points melt. The steps and the costs are not multiplied.

Two examples of sizes. At best, per second, the walk earns 25 points for staying alive (0.5 × 50 actions) and 75 for going at its target speed (1.5 × 50); each step paid brings 20 at once. Two steps that differ by 10 % in length and 10 % in duration cost 0.1 + 0.1 = 0.2 point.

The presets change only some of these numbers:

| Preset | What changes from `walk` |
|---|---|
| `stand` | target speed 0 m/s; no step, no lift, no pause, no symmetry; no mirror loss |
| `limp` | steps of 0.25 m; `symmetry_cost` 20; no pause cost, no `step_travel`; no mirror loss |
| `run` | no points for staying alive; target speed 1.6 m/s, width 0.8; `flight_points` 100; no `step_travel` |
| `fall` | the walk itself, saved at 2 % of its training |

A simulation that gives impossible numbers (rare) receives −10 for its last action, and counts as a failure.

**The loss.** PPO computes four terms on each batch of the update, in `ppo.py` and `biped.py`:

$$
L = L_{\text{actor}} + 0.5 \, L_{\text{critic}} - 0.005 \, H + 1 \cdot L_{\text{mirror}}
$$

| Term | What it computes | What it makes the network do | Sign | `walk` |
|---|---|---|---|---|
| $L_{\text{actor}}$, `actor_loss` | $-\mathrm{mean}\left(\min\left(\rho A,\ \mathrm{clip}(\rho, 0.8, 1.2)\, A\right)\right)$, $\rho$ how much more likely an action has become, $A$ its advantage | make the actions that did better than expected more likely, and the others less, the actor gains nothing beyond 20 % of change | + minimized | `clip` 0.2 |
| $L_{\text{critic}}$, `critic_loss` | $\mathrm{mean}\left((V - R)^2\right)$, $V$ the value predicted by the critic, $R$ the score that followed | predict better the score that follows each situation | + minimized | `value_weight` 0.5 |
| $H$, the entropy | $\sum \log \sigma$ over the six motors, $\sigma$ the noise of the actions | keep some noise in the actions, to go on trying new ones | − a bonus: lowering $L$ raises $H$ | `entropy_weight` 0.005 |
| $L_{\text{mirror}}$, `mirror_loss` | the gap between the actions and the mirror of the actions in the mirrored situation, squared and divided by the noise, plus the gap between the noise of the two legs | use both legs alike | + minimized | `mirror_weight` 1 |

The first three come from lesson 01, where each one is explained; the mirror loss is explained in *The two legs alike: the mirror loss*. A reward is never in the loss directly: the robot is paid by the environment, and the loss turns what it was paid into a change of the weights.

## Training

Once the environment of *Setup* is ready, from this folder:

```bash
python biped.py train --preset walk
```

The walk of this lesson was trained with this command, with the settings of [`presets/walk.json`](presets/walk.json): seed 4, 1 024 bipeds, 50 million actions. 50 million actions are 762 updates of 65 536 actions (49 938 432 in all). It took **450 seconds** (449.6 s, from its log), 7.5 minutes, on an NVIDIA Jetson AGX Thor (JetPack 7.2.2, CUDA 13), with PyTorch 2.15.0, MuJoCo 3.17.0, MuJoCo Warp 3.17.0 and Warp 1.18.0, the versions of [`requirements-jetson.txt`](requirements-jetson.txt): about 111 000 actions per second. The mirror loss costs about 30 % more time (437 s against 338 s in two tries of the gallery): the actor also answers every mirrored situation of each batch.

The other presets, with the same command and their own name:

| Preset | Seed | Actions | Duration |
|---|---|---|---|
| `stand` | 2 | 12.5 million | 97 s |
| `limp` | 3 | 50 million | 368 s |
| `walk` | 4 | 50 million | 450 s |
| `run` | 5 | 50 million | 444 s |

The fall of the lesson is the walk saved at 2 % of its training: `python biped.py train --preset walk --save-at 2` writes it into `checkpoints/walk.at02.npz`, next to `checkpoints/walk.npz`.

Without `--preset`, `python biped.py train` trains with the default reward, the one that pays the speed: a robot that hurries forward on one leg (*What walking is*). Each setting of PPO, of the reward, of the fall, of the starts and of the mirror loss is an option, such as `--learning-rate 0.001` or `--seed 7`: `python biped.py train -h` lists them all, by group. If the GPU lacks memory, `--num-envs 256` trains with 256 bipeds instead of 1 024; it takes longer.

During the training, a line every 10 updates shows the progress: the number of actions, the mean reward per action, the length of the episodes, the noise and the speed. At the end, three files are written next to each other: the weights (`checkpoints/walk.npz`), the log of every update (`checkpoints/walk.csv`), and the settings used (`checkpoints/walk.json`), which `render` and `evaluate.py` read to judge the robot with the rules it learned with. The log also counts, at each update, the falls, the time limits, and the mirror gap.

**Without training**: the five policies of the lesson are given in [`policies/`](policies/), each with its settings: `stand.npz`, `limp.npz`, `walk.npz`, `run.npz` and `fall.npz`; with them, `foot-behind.npz`, the first failure of *What went wrong*. `python biped.py render`, `python evaluate.py` and `python make_gif.py` use your own weights if you have trained without `--preset` (`checkpoints/policy.npz`), or else, if `checkpoints/` holds no weights, the walk of the lesson; `--weights policies/run.npz` chooses another one. After a training with a preset, give its weights: `--weights checkpoints/walk.npz`; `plot.py` needs its log, `--log checkpoints/walk.csv`. What they write about the policies of the lesson, evaluations or GIFs, goes into `checkpoints/`: `policies/` stays as it was given.

Unlike the pendulum, the same seed does not give the same robot twice: two trainings of the biped on the GPU are never identical, and they can end on different gaits. *Results* gives how often each preset, trained again with its seed, reached its behaviour.

## Results

Five behaviours, one robot, one code: only the settings of the reward change, and, for the fall, the length of the training. The five policies are in [`policies/`](policies/). Each one was measured with the protocol of *Measuring a walk*, without noise, by `python evaluate.py --weights policies/<name>.npz --behaviour <name>`, all the figures in `results/<name>.evaluation.txt`; each animation was drawn by `python make_gif.py --weights policies/<name>.npz --seconds 6`, which writes `checkpoints/<name>.gif` (those of this page are in `results/`). Measured again on the GPU, the figures can differ a little: a lean of 0.1°, a return of a few points, and a few episodes for a robot that falls only sometimes. The verdicts of these five stay the same.

| Behaviour | Trained with | Successes, seeds 0 to 9 and 100 to 199 | Speed | Steps | Also | Return |
|---|---|---|---|---|---|---|
| walk | `walk` | 10 of 10, 100 of 100 | 0.77 m/s | 2.63 per second; 0.39 m in 0.38 s for both feet | pelvis at 90 % | 2 295 |
| stand | `stand` | 10 of 10, 100 of 100 | 0.00 m/s | none | pelvis at 100 %, feet side by side | 1 598 |
| limp | `limp` | 10 of 10, 100 of 100 | 0.74 m/s | 2.62 per second; left 0.18 m in 0.21 s, right 0.39 m in 0.55 s | pelvis at 95 % | 1 595 |
| run | `run` | 10 of 10, 100 of 100 | 1.61 m/s | 3.13 per second; 0.44 m in 0.31 to 0.32 s | both feet in the air 45 % of the time | 2 675 |
| fall | `walk`, at 2 % | 10 of 10, 100 of 100 falls | 0.09 m/s | none | falls after 1.5 to 2.8 s (seeds 0 to 9) | 34 |

The speed and the steps are the means of the 10 first episodes, those of the 100 others being the same to the hundredth, except the speed of the fall (0.05 m/s). The height of the pelvis is given as a share of its standing height, 0.745 m. Every behaviour except the fall leans less than 4° on average.

### The walk

![Animation of the biped walking to the right, seen from the side, the camera following it: the legs take turns, each foot lifted and put down in front of the other](results/walk.gif)

`python evaluate.py --behaviour walk` gives, with the walk of this folder:

| Episodes | Successes | Speed | Steps of each foot | Height of the pelvis | Lean, mean and largest | Return |
|---|---|---|---|---|---|---|
| seeds 0 to 9 | 10 out of 10 | 0.77 m/s | 1.31 per second, 0.39 m, 0.38 s | 90 % | 1.7°, 6.6° | 2 295 |
| seeds 100 to 199 | 100 out of 100 | 0.77 m/s | 1.31 per second, 0.39 m, 0.38 s | 90 % | 1.6°, 6.3° | 2 295 |

Both feet make the same steps, to the hundredth; the feet slide 0.04 m/s on the ground, are never both in the air, and stand side by side 1 % of the time at most. The pelvis stays about 7 cm lower than standing: the knees stay bent ([all the figures](results/walk.evaluation.txt)).

A GIF shows a gait; a still picture of one episode shows it in numbers. `python plot.py --episode 0 --weights policies/walk.npz --seconds 3` plays episode 0 in native MuJoCo and draws its first 3 seconds, into `checkpoints/walk.episode0.png` (the one of this page is `results/walk.episode.png`):

![Three curves against time, over 3 seconds of the walk. Top, the forward speed: from 0, it reaches 0.75 m/s in 0.4 s and stays between 0.7 and 0.85. Middle, the height of the pelvis: from 0.745 m, it goes down to about 0.65 and then rises and falls between 0.64 and 0.71 at each step. Bottom, the height of each foot: the right foot lifts first, then the left one, then the right one, each time to 0.14 to 0.19 m, about 0.35 s, while the other stays on the ground](results/walk.episode.png)

The feet take turns: one is lifted 15 to 19 cm while the other stays on the ground, and the pelvis drops a little at each step. The same pictures, for the failed tries, are in *What went wrong*.

**The learning curve**, drawn by `python plot.py --log results/walk.csv --out checkpoints/walk.training.png` from the log of the training of the walk of this folder (the one of this page is `results/walk.training.png`; without `--log`, `plot.py` draws your own training):

![Three curves against the number of actions, from 0 to 50 million. Top, the mean reward per action: −0.2 at the start, it rises to 0.5 at 2 million, dips a little, rises fast from 4 million on, reaches 2.4 at 10 million and ends close to 2.8. Middle, the length of the episodes: under 2 seconds until 2.5 million, 7 to 8 seconds between 3 and 5 million, 16 seconds from about 8 million on. Bottom, the share of the episodes ended by a fall: 100 % until 2.6 million, down to 60 %, back to about 85 % between 3.5 and 5 million, then down to almost 0 after 10 million](results/walk.training.png)

Every episode ends by a fall until 2.6 million actions: the robot cannot stand yet. Then its episodes last longer, 7 to 8 seconds between 3 and 5 million actions, while 85 % of them still end by a fall: it stands longer before falling. From 5 million on, the falls drop fast: fewer than 10 % after 7.4 million, and the first update without any fall comes at 8.0 million. The reward per action goes on rising long after: from 2.35 at 10 million to 2.83 at the end, while the episodes already last 16 seconds; the robot keeps improving its steps. The noise of the actions falls from 0.61 to 0.11.

### The four other behaviours

Each one changes some settings of the walk; the rest is the same.

![Animation of the biped standing still, seen from the side: upright, feet side by side, it does not move](results/stand.gif)

**Stand** (`presets/stand.json`): a target speed of 0 m/s, none of the terms of the steps, no mirror, and a quarter of the training, 12.5 million actions in 97 s. It does not move: 0.00 m/s, the pelvis at its standing height, the torso leaning 0.1°. Its return, 1 598, is almost all there is to win: 2 points per action (0.5 for being alive and 1.5 for the target speed) during 800 actions, minus small costs. Trained for 50 million actions, the same preset did worse in the gallery: 9 out of 10, then 92 out of 100, with rare falls coming back late in the training. Standing is learned in a few million actions.

![Animation of the biped limping to the right: the left foot makes short quick steps, the right foot long slow ones](results/limp.gif)

**Limp** (`presets/limp.json`): the settings the walk had during the gallery, before its last changes: steps paid from 0.25 m, no mirror loss and no mirrored starts, no cost for stops, and a strong cost on unlike steps (`symmetry_cost` 20 instead of 1). Both feet make as many steps, 1.31 per second each; but the left foot's are half as long and less than half as long in time (0.18 m in 0.21 s) as the right foot's (0.39 m in 0.55 s). Its return is lower than the walk's, 1 595: the cost of unlike steps is paid all along. *What went wrong* tells why a strong cost did not make the steps alike.

![Animation of the biped running to the right: quick alternating steps, both feet leaving the ground between them](results/run.gif)

**Run** (`presets/run.json`): a target speed of 1.6 m/s, with a wider bell (0.8 m/s, so slower tries still earn some points), no points for being alive, no `step_travel`, and 100 points per second with both feet in the air (`flight_points`). It runs at 1.61 m/s, with both feet in the air 45 % of the time, steps of 0.44 m, 3.13 per second. Each of these changes came after a failure: *What went wrong*.

![Animation of the biped falling: it stands, leans forward without moving its feet, its knees fold and it falls forward](results/fall.gif)

**Fall** (`python biped.py train --preset walk --save-at 2`): the walk itself, saved at 2 % of its training, after 983 040 actions. Its feet never leave the ground; it leans slowly and falls after 1.5 to 2.8 s, every time: forward in 6 episodes out of 10, backward in the other 4 (seeds 4, 5, 6 and 8). The animation, episode 0, falls forward and stops at the fall, after 1.6 s.

The same training, saved at 10 % (5 million actions, `--save-at 10`), already walks, slowly, with long slow steps: 0.53 m/s, steps of 0.64 m in about 1 s, and 4 falls out of 100. At the end, no fall. A second training of the walk, with the stages 2, 5, 10 and 25 % (seed 1, in the gallery, before `step_travel` was added), showed the way in more detail: at 2 %, it stands and then leans forward until it falls; at 5 %, it leans forward on purpose to go faster, without a step; at 10 %, it makes one step and falls after 2.7 s; at 25 %, it walks.

### The same seed, trained again

Unlike the pendulum of lesson 01, two trainings of the biped with the same seed, on the same Jetson, never give exactly the same robot (the cause has not been searched for), and the end can be another gait: the biped can find many ways to move, and a small difference early in a training can grow into another one. I stopped changing the settings and the reward when the presets succeeded often enough. Each preset was trained twice again with its seed, and the gallery had trained other seeds with the same settings:

| Behaviour | Same seed, twice again | Other seeds, same settings |
|---|---|---|
| stand | 2 of 2 | 2 of 2 (seeds 3, 4) |
| limp | 1 of 2: the other one slides forward, leaning 15°, without steps | 2 of 2 (seeds 2, 4), but by a foot that drags instead of short steps |
| walk | 2 of 2 | 2 of 3 (seeds 3, 8; seed 9 never learns to walk: 0.21 m/s) |
| run | 2 of 2, one of them a different run: long slow strides of 0.70 m, 1.69 per second, in the air 13 % of the time | 2 of 4 (seeds 2, 7; seed 3 dives forward and falls, seed 6 stays crouched and still) |
| fall | 2 of 2 | 2 of 2 (seeds 8, 9) |

These 8 trainings again took 45 minutes of the GPU in all. The papers know this too: Yu et al. (2018) got a trot or a gallop from their four-legged robot, depending on the seed; Siekmann et al. (2021) name, as a key difficulty, a reward precise enough to give the same gait whatever the seed.

When a training does not give its behaviour, train again with another seed, then measure:

```bash
python biped.py train --preset run --seed 7
python evaluate.py --weights checkpoints/run.npz --behaviour run
```

Seed 7 ran in the gallery (1.60 m/s, both feet in the air 35 % of the time). Trained again for this page with the command above, it gave a fast walk instead: 1.59 m/s, long steps of 0.70 m, never both feet in the air. If it happens to you, try another seed.

To try it all, from this folder:

```bash
python biped.py render                                    # watch the walk of the lesson in a window
python biped.py render --weights policies/run.npz         # another behaviour
python biped.py train --preset walk                       # train the walk yourself, in about 7.5 minutes
python evaluate.py --weights checkpoints/walk.npz --behaviour walk   # measure it
python biped.py render --weights checkpoints/walk.npz     # watch it
python plot.py --log checkpoints/walk.csv                 # draw its learning curve
python biped.py train -h                                  # all the options
```

## What went wrong

The page above gives the settings that work. They were found in 45 trainings, kept with their weights, logs and measures in the [gallery](../../documentation/features/galerie-comportements.md) of this project; its files are in [this folder](../../documentation/features/galerie-comportements/). Most of them failed, and nearly every failure is a robot that found a cheaper way to earn the points. Five of them are told here: each one explains a term of the reward, or a number of the definition of a walk.

Each picture is drawn by `plot.py --episode`, as the one of the walk in *Results*: the weights of each try are in the gallery, and those of the first one also in this folder, `policies/foot-behind.npz`. Under each picture, a GIF made by `make_gif.py --seconds 3` from the same weights shows the same episode, the same 3 seconds: episode 0 in native MuJoCo is the same at each run. To make the first GIF and its picture, from this folder, into `checkpoints/` (both make the folder if it is missing; those of this page are in `results/`):

```bash
python make_gif.py --seconds 3 --out checkpoints/foot-behind.gif \
    --weights policies/foot-behind.npz
python plot.py --episode 0 --seconds 3 --out checkpoints/foot-behind.png \
    --weights policies/foot-behind.npz
```

### A step paid too little, then too much

The first tries of the walk paid 5 points for each step: a foot passing the other by 10 cm. The robot followed the target speed, but its left foot never left the ground: the right foot made all the steps, 2.20 per second, and the left one followed it, low. A step paid even when its foot had not been lifted. `step_lift` was added: a step pays only if its foot was in the air for at least 0.1 s.

The next robot lifted its feet, and nearly stopped making steps: 0.19 per second, at 0.74 m/s.

![Three curves against time, over 3 seconds of try 2. Top, the forward speed: it reaches 0.7 m/s in 0.4 s and stays there. Middle, the height of the pelvis, rising and falling between 0.64 and 0.73 m. Bottom, the height of the feet: the right foot lifts to about 0.11 m and the left one to about 0.06 m, in turn, about twice per second](results/foot-behind.png)

![Animation, seen from the side, the camera following the robot, the same 3 seconds of try 2: the robot walks upright, its feet lifting in turn, the right foot higher; the right foot always lands in front and the left one comes up behind it, never passing it](results/foot-behind.gif)

Its feet do lift in turn, the right one up to 12 cm, the left one up to 7 cm. But the right foot stays in front, by 10.5 cm on average, and the left one catches up with it without ever passing it by more than 10 cm: one foot always leads, as in a child's gallop. It earns the target speed and the points of one foot in the air (`lift_points`), and almost no step. 5 points per step were too few to look for: the target speed brings 75 points per second.

The step was then paid 20 points. The next robot made 6.1 steps per second, of 0.12 m:

![Three curves against time, over 3 seconds of try 3. Top, the forward speed, steady close to 0.75 m/s. Middle, the height of the pelvis, low, between 0.63 and 0.68 m, with small quick waves. Bottom, the height of the feet: both feet lift in turn to about 0.07 m, more than three times per second each](results/trot-in-place.png)

![Animation, seen from the side, the camera following the robot, the same 3 seconds of try 3: the robot goes forward with its knees bent and its pelvis low, its feet lifting in turn, quickly and only a little, in many short steps](results/trot-in-place.gif)

It trots on the spot, its knees bent, its feet passing each other by just more than the 10 cm that make a step. Each step paid 20 points, so many small steps paid best: its return, 3 356 on average, is the highest of all the tries of the gallery. And it passed the definition of a walk of that time. The definition was the problem: it did not say what a step is. Two numbers were added to it, steps of 0.25 m at least and 3 steps per second at most, and the reward was changed too: a step pays only if its foot passes the other by 0.25 m (`step_gap`), then 0.35 m. Its settings are kept in `presets/trot-in-place.json` (*Going further*).

### A cost that made the limp worse

With steps of 0.25 m, the robot walked, with every number of the definition of that time. But its animation showed a limp: its steps were as long for both feet, 0.29 m, but those of the left foot lasted 0.29 s and those of the right one 0.49 s.

![Three curves against time, over 3 seconds of try 4. Top, the forward speed, steady close to 0.75 m/s. Middle, the height of the pelvis, with a deep drop to 0.64 m once per pair of steps, when the right foot lands. Bottom, the height of the feet: the right foot lifts high, to 0.15 to 0.17 m, for about 0.4 s; the left foot lifts lower, to about 0.08 m, for a shorter time](results/limping-walk.png)

![Animation, seen from the side, the camera following the robot, the same 3 seconds of try 4: the robot walks with a limp, the right foot lifted high and kept long in the air, the left one lifted low and put down quickly; the pelvis drops each time the right foot lands](results/limping-walk.gif)

The right foot is in the air 55 % of the time and rises to 18 cm; the left one, 21 % of the time and 9 cm. A number was added to the definition of a walk, the steps of each foot alike, and a cost on unlike steps already existed in the reward (`symmetry_cost`, 1). It was raised to 20. The limp became worse: steps of 0.20 m in 0.27 s for the left foot, 0.40 m in 0.59 s for the right one, and a return that fell from 2 372 to 1 600. The robot paid the cost rather than change its gait: the limp is chosen early in the training, and the cost did not get it out of it. Its settings became `presets/limp.json`, the limp of *Results* (trained again with seed 3, it limps the same way).

The robots of both tries, measured from starts with the left leg in front, kept the same limp on the same leg: the network itself preferred a leg. Two other ways were tried before the mirror loss. Half of the starts mirrored (`mirror_share` 0.5) made the lengths of the steps alike, 0.28 m, but not their durations, 0.34 and 0.21 s. Mirrored starts with `symmetry_cost` 10: the same. Then the mirror loss made the steps of both feet the same, 0.27 m in 0.22 s each (*The two legs alike*), at 4.4 steps per second: too many, which the next tries had to fix.

### A rule that stopped all learning

Paid from 0.35 m, the steps became long and alike: 0.39 m in 0.51 s for both feet, 1.94 per second. In its animation, the robot makes a step, brings both feet back to the middle, then makes another step. The picture shows it:

![Three curves against time, over 3 seconds of try 9. Top, the forward speed, close to 0.75 m/s. Middle, the height of the pelvis, between 0.69 and 0.75 m. Bottom, the height of the feet: after the first step, each foot lifts twice in a row, first low, to about 0.04 m, then high, to 0.11 to 0.15 m, before the other foot does the same](results/step-together.png)

![Animation, seen from the side, the camera following the robot, the same 3 seconds of try 9: the robot makes a step, brings its back foot beside the other, stands a moment with both feet side by side, then carries the same foot in front](results/step-together.gif)

Each foot moves twice: a low lift brings it beside the other, and a high one carries it in front. In between, both feet stand side by side on the ground: 32 % of the time. No number of the definition saw it. One was added, feet side by side on the ground 10 % of the time at most.

To fix the reward, a step was no longer paid after a stop with the feet side by side (`pause_gap`). The next robot never walked again: it stood still, its feet together, during the whole episode, and earned only the points of being alive, 400 per episode. A beginner's steps all have stops feet together, starting with the first step of every episode, which starts feet together: none of them paid, so the robot never learned that steps pay, and standing still was safer than trying. From 9 % of its training on, it no longer fell, and the noise of its actions dropped to 0.01: it had stopped trying anything.

A cost was used instead, 5 points per second with the feet side by side (`pause_cost`): a beginner's steps still pay, a little less when they stop. The next robot walked with every number of the definition, the feet side by side 2 % of the time. A rule that forbids can stop all learning; a cost that weighs lets the robot learn, then improve.

Then the robot was asked to stand straighter, with a stricter height (`height_strictness` 50 instead of 12). It stood still too, its feet apart, and never walked. A likely reason: the first tries of a step lower the pelvis, and they now cost more.

### Quick scissor steps

The settings of the walk were then trained with other seeds: two seeds out of four walked. One never learned to walk; the other made long steps, 0.37 m, but 3.5 per second, more than the 3 of the definition: at 0.76 m/s, it went forward only 0.22 m per step. Its feet opened wide and closed fast, like scissors. Each step paid 20 points, whatever the way it travelled: at 3.5 steps per second, up to 70 points per second, almost as much as the 75 of the target speed.

![Animation, seen from the side, the camera following the robot, 3 seconds of this seed: the robot walks upright, its legs opening wide and closing fast, in quick steps that travel little](results/scissor-steps.gif)

Paying each metre travelled by a step would not change anything: summed over a second, it is the speed again. A threshold was added instead, as for the lift: a step pays only if the middle of the feet went forward 0.28 m since the last one (`step_travel`). On the same seed, the robot then walked at 2.58 steps per second; on four seeds, three walked. It is the last term of `presets/walk.json`.

### The run that dived

The run was the walk with a target speed of 1.6 m/s. The first robot stood still: with a bell of 0.25 m/s, the target speed pays almost nothing at 1 m/s (0.005 point out of 1.5), so the first slow tries earned nothing, and nothing led the robot toward a run. With a wider bell, 0.8 m/s, it stood still again: standing paid the points of being alive for 16 s, more than the first falls forward. Without the points of being alive, it went forward: a fast walk at 1.47 m/s, but never both feet in the air. With a target of 2.2 m/s, it dived:

![Three curves against time, over the 0.9 seconds before the fall of a try of the run. Top, the forward speed rises steadily from 0 to 1.9 m/s. Middle, the height of the pelvis: it rises a little, then falls from 0.75 m to under 0.5 m. Bottom, the height of the feet: the right foot stays on the ground; the left foot rises higher and higher, up to 0.68 m, as the robot throws itself forward](results/run-dive.png)

![Animation, seen from the side, the camera following the robot, the 0.9 seconds of the same try of the run until its fall: the robot leans forward, its left leg swinging higher and higher in front, and falls](results/run-dive.gif)

It throws itself forward, its left leg rising high, and falls after 0.9 s, every time: a short dive at 0.9 m/s on average paid more than anything it found in 50 million actions. Nothing in the reward paid both feet in the air, so nothing asked for a run. `flight_points` was added: 5 points per second in the air were too few, the robot kept walking fast; 50 made it run on one seed out of four, 100 on three seeds out of five. Of the two others, one dived again, the other stayed crouched and still. On the seed that dived, a larger penalty for falling (50) stopped the dive, but the robot crouched still, leaning 19°: with a costly fall and no point for standing, the safest is to do nothing.

The run is the least reliable behaviour of the lesson. Heess et al. (2017) got running and jumping from a reward that mainly asks to go forward, on terrains full of obstacles; this lesson's biped, on flat ground, needed a term that pays the flight itself.

## Going further

**Experiments.** Each one is a command; the results given are those of one run of each command for this page. On the GPU, your own robot may differ.

- **The trot on the spot again**: `python biped.py train --preset trot-in-place`, then `python evaluate.py --weights checkpoints/trot-in-place.npz --behaviour walk`. For this page: 6.2 steps per second of 0.13 m, a return of 3 397, refused by the definition of a walk (in the gallery: 6.1 steps per second of 0.12 m). Watch it with `python biped.py render --weights checkpoints/trot-in-place.npz`.
- **The reward of the start**: `python biped.py train`, without preset. It pays the speed up to 1.5 m/s: for this page, 1.67 m/s, the right foot making 1.25 steps per second and the left one 0.01 (in the gallery: 1.66 m/s, 1.38 and 0.03).
- **The stages of a training**: `python biped.py train --preset walk --save-at 2,5,10,25`, then `python evaluate.py --weights checkpoints/walk.at10.npz --behaviour fall` for each stage. For this page, out of 100 episodes: 96 falls at 2 %, 86 at 5 %, 21 to 24 at 10 % (two measures of the same weights), none at 25 %, where it already walks. When does your robot stop falling?
- **Without the mirror loss**: `python biped.py train --preset walk --mirror-weight 0`. For this page, it limps: the left foot makes 0.46 steps per second of 0.19 m in 0.16 s, the right one 0.94 of 0.72 m in 0.90 s; no fall, 0.74 m/s, a return of 1 565 against 2 295 for the walk of the lesson.
- **Another speed**: `python biped.py train --preset walk --target-speed 0.5`. For this page, it walks at 0.52 m/s with fewer steps, and longer ones: 1.75 per second of 0.45 m, against 2.63 of 0.39 m for the walk of the lesson. A likely reason: `step_travel` pays a step only after 0.28 m, at most 1.86 steps per second at 0.52 m/s.
- **Straighter legs**: the walk keeps its pelvis at 90 % of its standing height. `--height-strictness 50` made the robot stand still; a milder value, such as 25, has not been tried.

**To read further.** Siekmann et al. (2021) take their gaits to a real biped, Cassie, outdoors; van Marum et al. (2024) to a real humanoid, Digit, that withstands pushes. Rudin et al. (2021) teach a four-legged robot to walk on slopes, stairs and obstacles, with ground that gets harder as the robot improves. Abdolhosseini et al. (2019) compare four ways of making a gait symmetric, the mirror loss among them.

**Lesson 03.** The same biped, trained with RSL-RL, the PPO library used by the papers above: why and when to leave the PPO written by hand, and what changes, measured against it on this same walk. It is planned because I want to explore it, as are the lessons after it; they will come when they come, with no date.

## References

The methods of this lesson come from these papers, each read in full in the version given:

- Yu, Turk, Liu, 2018. *Learning Symmetric and Low-Energy Locomotion*. ACM Transactions on Graphics 37(4), SIGGRAPH 2018, [arXiv:1801.08093](https://arxiv.org/abs/1801.08093), v3. The mirror loss, added to the loss of PPO and not to the reward, with the reason.
- Abdolhosseini, Ling, Xie, Peng, van de Panne, 2019. *On Learning Symmetric Locomotion*. MIG 2019, [doi:10.1145/3359566.3360070](https://doi.org/10.1145/3359566.3360070), the authors' version. Four ways of learning a symmetric gait compared; a symmetric policy stuck in a symmetric pose, and starts that are not symmetric.
- Siekmann, Godse, Fern, Hurst, 2021. *Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition*. ICRA 2021, [arXiv:2011.01387](https://arxiv.org/abs/2011.01387), v2. Standing, walking, running and other gaits from the settings of one reward, with a clock.
- van Marum, Sabatelli, Kasaei, 2023. *Learning Perceptive Bipedal Locomotion over Irregular Terrain*. [arXiv:2304.07236](https://arxiv.org/abs/2304.07236), v1. A reward of the time each foot stays in the air, instead of a clock.
- van Marum, Shrestha, Duan, Dugar, Dao, Fern, 2024. *Revisiting Reward Design and Evaluation for Robust Humanoid Standing and Walking*. [arXiv:2404.19173](https://arxiv.org/abs/2404.19173), v2. A walk without a clock, from a reward for one foot on the ground; measures that anyone can repeat to compare walking robots.
- Rudin, Hoeller, Reist, Hutter, 2021. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning*. CoRL 2021, [arXiv:2109.11978](https://arxiv.org/abs/2109.11978), v3. Thousands of robots on one GPU; the end by time limit told apart from the failure.

Also cited in the text, read in full too:

- Heess et al., 2017. *Emergence of Locomotion Behaviours in Rich Environments*. [arXiv:1707.02286](https://arxiv.org/abs/1707.02286), v2. Running, jumping and turning appearing from a reward that mainly asks to go forward, in varied terrains.
