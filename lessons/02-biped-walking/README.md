# Lesson 02 — A 2D biped learns to walk

**This lesson is being written.** To start the tutorial, read [lesson 00](../00-mujoco-warp-pytorch-basics/README.md).

## Goal

Teach a robot with two legs to walk, with the PPO of lesson 01. Nobody shows it how: it tries, falls, receives a score, and improves. The robot is a biped in two dimensions, a torso and two legs with six motors, that can fall forward or backward but not sideways.

The same robot and the same code also give four other behaviours, each from its own settings of the reward: it stands still, it limps, it runs, and, stopped early in its training, it falls.

By the end of this lesson, you will know:

- what changes from a pendulum to a biped: 17 observed numbers instead of 3, 6 motors instead of 1, falls that end the episode;
- how a reward says what walking is, one term after another, and how a robot finds the easiest way to get the points instead of walking;
- how a mirror loss, added to PPO, makes the two legs act alike;
- how one reward with different settings, saved in small files called presets, gives five behaviours;
- how to measure whether a robot really walks, and not only whether it gets points;
- how to train the walk yourself, in about 7.5 minutes on the Jetson, or watch the policies given with the lesson without training.

**Before you start**: [lesson 01](../01-reinforcement-learning-pendulum/README.md), where PPO is explained step by step, and [lesson 00](../00-mujoco-warp-pytorch-basics/README.md), for MuJoCo, MuJoCo Warp and PyTorch tensors. This lesson only recalls PPO; it explains what is new.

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

`gamma` and `entropy_weight` are the values used with RSL-RL, the library of lesson 03, for the first version of this robot. The two additions of lesson 01, smaller rewards and the limit on the KL divergence, were compared on this biped with 3 seeds of 20 million actions each: with them, the mean return was 1 807; without them, 1 764. With 3 seeds, such a small gap cannot be told from chance. The limit almost never acted: the noise of the biped stays large enough that an update cannot move the policy far. The simplest version was kept: without them.

### Many robots at once

The biped learns from 1 024 robots simulated together on the GPU by MuJoCo Warp, as the pendulums of lesson 01. Each one takes 64 actions, then PPO learns from the 65 536 actions of the collection: 762 updates make the 50 million actions of a training. On the Jetson, simulation and learning together run at about 111 000 actions per second.

This is the method of Rudin et al. (2021): thousands of robots on one GPU, and PPO, teach a robot to walk in minutes instead of days. A biped falls often at the start, so many tries are needed: here, 50 million actions of 20 ms are 11.6 days of walking, learned in 7.5 minutes.

The time limit and the fall are the two kinds of end of lesson 01. On the pendulum, only the time limit happened. Here both do. A fall is a real failure: nothing more to win, and a penalty. At the end of the 16 seconds, the robot could have gone on walking: the critic still counts what it would have won next. Measured on this biped with 3 seeds of 50 million actions: when the end of the 16 seconds was counted as a failure, the mean return of the trained robots was 1 953; counted apart, 2 060, with no fall in either case. The two are told apart.

### What walking is: a reward made of terms

On the pendulum, the reward was the height of the ball: there was only one way to get it. For a biped, "walk" has to be turned into numbers, and every number can be reached in a way nobody wanted.

The reward of the biped is a sum of **terms**: each gives points, or takes some away, for one thing. Each term has its settings, such as how many points it gives. The first ones only look at the present moment: going forward, staying upright, staying high. Others need to remember the past steps: a step is a movement that lasts, not something seen in a single position. They are explained in *The environment*.

A robot does not learn what the person who wrote the reward meant. It learns what pays. With a reward that only paid the speed, the trained biped went forward at 1.66 m/s, upright, but almost only one foot made steps: 1.38 steps per second for the right foot, 0.03 for the left one. Nothing in the reward asked both feet to work. Each term of the walk was added after a robot showed that it was missing; *What went wrong* tells the story.

Two ways are used for walking robots:

- **A clock**: the reward follows a rhythm given in advance, and says when each foot should be in the air and when on the ground. Siekmann et al. (2021) get standing, walking, hopping, running and skipping from one such reward, only by changing its settings. But the rhythm is imposed, and the robot must also be told the time of the clock.
- **No clock**: the reward pays what is seen, such as one foot in the air and the other on the ground, or the time a foot stays in the air. van Marum et al. (2023) start with a clock, then switch to a reward of the time each foot is in the air, since a fixed rhythm suits rough ground poorly. van Marum et al. (2024) use no clock at all: with only the terms that follow the speed and the direction asked, their robot hops on both feet; a reward for one foot on the ground makes it walk.

This lesson has no clock: the robot chooses its own rhythm. Its terms are close to those of van Marum et al., but not the same formulas.

### The two legs alike: the mirror loss

The two legs of the biped are the same. A good walk uses them alike: what the left leg does at one moment, the right leg does half a step later. Nothing in PPO knows it. In the gallery of this lesson, the robots that made real steps without help ended up preferring one leg: four tries in a row limped.

The fix comes from Yu, Turk and Liu (2018). Take a situation of the robot, and its **mirror**: the same pelvis, the two legs swapped. A policy without a preferred leg answers the mirror of a situation with the mirror of its answer. The gap between the two is the **mirror loss**, added to the loss of PPO at each batch. It is 0 when the two legs act alike, larger otherwise, and the actor learns to make it smaller, as it learns everything else.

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

Why in the loss, and not in the reward? Yu et al. explain it: the mirror gap depends on the weights of the actor themselves. PPO learns from rewards that the actions earned in the world; a reward that changes when the weights change breaks this. In the loss, its gradient is computed directly, as for the rest. `ppo.py` gives a place for such an extra loss, the same in both lessons:

```python
# From ppo.py:
if extra_loss is not None:
    loss = loss + extra_loss(policy, obs[batch])
```

Its weight, `mirror_weight`, was chosen by a rule written before the runs: the largest weight that lowers the mirror gap without losing more than 10 % of the mean reward, measured on short runs of 2 million actions. The weights 0.01, 0.1, 1 and 10 were tried; 1 was the largest that kept 90 % (97 %); 10 kept 81 %.

The effect, measured on the gallery: the robots trained without the loss had a **mirror gap** of 7.7 to 9.3 at the end (the gap between the answer and the mirror of the answer, in widths of the noise, for each motor on average). In the first training with the loss, it stayed between 0.03 and 0.06 from start to end, and the steps of both feet became the same, in length and in duration.

Two limits. A policy without a preferred leg can still limp: the mirror of a limp on the left leg is a limp on the right one. And a symmetric policy can stay stuck in a symmetric pose, as Abdolhosseini et al. (2019) show: if the situation is its own mirror, the answer is its own mirror too, and the robot never puts one foot in front. They start from poses that are not symmetric, with random noise on each joint. Here the starting pose has the right leg slightly in front, with a small random spread on each joint (*The environment*); for the walk and the run, half of the robots start with the left leg in front instead (`mirror_share` 0.5), so that no leg is favoured from the start.

### Presets: five behaviours from one reward

Every term of the reward, and every setting of PPO, is an option of the training: `python biped.py train --target-speed 1.6` asks for a faster robot. A behaviour needs many options together; a **preset** keeps them in a small file of [`presets/`](presets/), in the same format as the settings saved after a training:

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

The idea is the one of Siekmann et al. (2021), several behaviours from the settings of one reward, without their clock. The details of each preset are in *The environment* and *Results*.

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
| `option` | steps of 5 ms; `implicitfast` stays stable with the friction of the joints; 10 tries to find the forces of the contacts, against 100 by default, enough for this robot |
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

**Reward, the present moment.** Points for going forward, multiplied by two numbers between 0 and 1, `upright` and `tall`, minus two small costs:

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

- `upright` is 1 when the torso is vertical, and drops when it leans: 0.91 at 10°, 0.23 at 40° (`pitch_strictness` 3).
- `tall` is 1 when the pelvis is at its standing height, 0.745 m: 0.89 when it is 10 cm lower (`height_strictness` 12). Together, they keep the robot from throwing itself forward or crouching to go faster: its points would melt.
- `progress`: 0.5 point for each action alive (`alive_points`), plus points for the speed. By default, 1.5 points per m/s (`speed_points`), up to 1.5 m/s: "as fast as possible". The presets use a **target speed** instead: up to 1.5 points (`target_points`) at the speed asked (`target_speed`), fewer and fewer away from it, along a bell curve of width 0.25 m/s (`target_width`). Walking at 0.75 m/s for the walk, it gets all of them; at 0.5 or 1.0 m/s, 0.55; standing still, almost 0.
- `costs`: strong orders to the motors (`order_cost` 0.015, on the squares of the six orders), and rocking the torso back and forth (`rocking_cost` 0.05, on the square of the speed of its lean).

**Reward, the steps.** A second function, `gait_reward`, looks at the feet. It remembers, for each robot, which foot was in front, how long each foot has been in the air, how long the last step lasted. Its terms, each switched off by 0, with their values in the preset `walk`:

| Term | What it pays or costs | `walk` |
|---|---|---|
| `step_points` | points for each step: the foot behind passes in front by at least `step_gap` | 20 points, 0.35 m |
| `step_lift` | a step pays only if its foot was in the air at least this long: a foot dragged in front brings nothing | 0.1 s |
| `step_travel` | a step pays only if the middle of the feet went forward this much since the last one: wide steps that travel little bring nothing | 0.28 m |
| `lift_points` | points for each second with one foot in the air and the other on the ground, up to `longest_lift` | 5 per second, 0.5 s |
| `pause_cost` | points lost for each second with both feet on the ground, side by side | 5 per second |
| `symmetry_cost` | a cost when a step differs from the previous one, made by the other foot, in length and in duration | 1 |
| `flight_points` | points for each second with both feet in the air, as in a run | 0 (100 for the run) |

A foot is in the air above 3 cm (`lift_height`). These terms are added to the first ones at each action. Every setting of both functions is an option of `python biped.py train`, with the same name: `--step-points 10`.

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

## Training

Once the [installation](../../INSTALL.md) is done, from this folder:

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

**Without training**: the five policies of the lesson are given in [`policies/`](policies/), each with its settings: `stand.npz`, `limp.npz`, `walk.npz`, `run.npz` and `fall.npz`. `python biped.py render`, `python evaluate.py` and `python make_gif.py` use your own weights if you have trained (`checkpoints/policy.npz`), or else the walk of the lesson; `--weights policies/run.npz` chooses another one. What they write about the policies of the lesson, evaluations or GIFs, goes into `checkpoints/`: `policies/` stays as it was given.

Unlike the pendulum, the same seed does not give the same robot twice: two trainings of the biped on the GPU are never identical, and they can end on different gaits. *Results* gives how often each preset, trained again with its seed, reached its behaviour.

## Results

Being written: they will come from real training runs.

## Going further

Being written.
