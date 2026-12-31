# Lesson 00 — MuJoCo, MuJoCo Warp and PyTorch basics, on a pendulum

![A blue bar with a red ball at its end swings from left to right above a grey floor, on a light blue sky, for 5 seconds; each swing is a little smaller than the previous one.](results/pendulum.gif)

## Goal

By the end of this lesson, you will know:

- how a robot is described for the MuJoCo physics engine, and how a simulation moves forward step by step;
- how to check that a simulation tells the truth, by comparing it with a computation done by hand;
- what a PyTorch tensor is, and how one line of PyTorch computes on a whole batch of numbers on the GPU;
- how MuJoCo Warp runs the same physics on the GPU, for thousands of pendulums at the same time, and why a CUDA graph makes it fast;
- how PyTorch reads and changes the state of the simulation without copying it;
- how to make images and a GIF of a simulation, without a screen.

**Before you start**: basic Python (functions, loops, lists). No physics engine, no PyTorch and no machine learning knowledge is needed. You can read the whole lesson without running anything; to run it yourself, set up its environment first (*Setup*, below).

The example is a simple pendulum: a bar hanging from a pivot, with a ball at its end. It has no motor and learns nothing. It is small enough to understand completely, and it is the starting point of lesson 01, where a pendulum with a motor learns to swing up.

## Setup

**The same environment as lessons 01 and 02**: the same packages, at the same versions, in `requirements-jetson.txt`. If you have already set it up for one of them, there is nothing to install: activate it and go on.

From the root of the repository, once you have cloned the repository (the `git clone` and `cd` of step 3 of [`INSTALL.md`](../../INSTALL.md)):

```bash
# The first time only: a virtual environment, then PyTorch from its own index (INSTALL.md, steps 3 and 4)
python3 -m venv ~/venvs/humanoid
source ~/venvs/humanoid/bin/activate
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0

# The packages this lesson asks for, at their exact versions, then the check
pip install -r lessons/00-mujoco-warp-pytorch-basics/requirements-jetson.txt
python check_setup.py           # ends with "OK: … Your setup is ready."
```

In every new terminal, activate the environment again: `source ~/venvs/humanoid/bin/activate`. These versions were tested on an NVIDIA Jetson AGX Thor (JetPack 7, CUDA 13). Why PyTorch comes from its own index, what each package is for, and what to do when the check fails: [`INSTALL.md`](../../INSTALL.md).

## Concepts

### How this tutorial works

Each lesson is a folder of its own, with its text (this file), its code, its model, its results and its tests. Every number, curve and GIF you see comes from a real run, and the lesson tells you exactly how to get it again. The rules are in [`lessons/README.md`](../README.md); technical terms are explained in the [glossary](../../GLOSSARY.md).

The code of this lesson is in seven small scripts, numbered in reading order. Each one runs alone, from any folder:

```bash
python lessons/00-mujoco-warp-pytorch-basics/01_model.py
```

The pieces of code they share are in [`pendulum.py`](pendulum.py).

### The tools

Learning to control a robot in simulation needs two kinds of tools:

- a **physics engine**, which computes how the robot moves: given its shape, its masses, its motors and the forces applied, where is it 2 ms later?
- a **numerical computing library**, which runs the learning: a neural network that decides the motor commands, and the algorithm that improves it from experience. These computations are made of huge numbers of multiplications, which a GPU does fast.

Here are the tools you will meet most often in robot learning, what each one does, and how it is used. The first three are the ones of this tutorial.

#### MuJoCo: the physics engine

MuJoCo (*Multi-Joint dynamics with Contact*) computes the motion of articulated bodies: robots, animals, mechanisms. You describe the robot in a text file (its parts, how they are attached, their masses, its motors); MuJoCo then computes, step after step, how it moves under gravity, contacts with the ground and the forces of its motors. It is fast and precise on contacts, which is why it is widely used to train walking robots and robot hands. It started as a commercial product, was bought by Google DeepMind in 2021 and is free and open source since 2022. Its collection of ready-made models, *MuJoCo Menagerie*, holds many real robots.

What you do with it, in Python:

```python
import mujoco

model = mujoco.MjModel.from_xml_path("pendulum.xml")  # read the robot description
data = mujoco.MjData(model)                           # its state: positions, speeds, time
data.qpos[0] = 0.6                                    # start the pendulum at 0.6 rad
for _ in range(500):
    mujoco.mj_step(model, data)                       # advance the physics by one timestep
print(data.time, data.qpos[0])                        # 1 s later: time and angle
```

It also comes with an interactive viewer, to look at a model and move it with the mouse (it needs a screen):

```bash
python -m mujoco.viewer --mjcf=pendulum.xml
```

What MuJoCo does not do: it does not learn. It only answers "what happens next?"; deciding what the motors should do is the job of the learning code.

First used in: lesson 00. [MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/overview.html)

#### MuJoCo Warp: MuJoCo on the GPU

MuJoCo runs on the CPU, one robot after the other. **MuJoCo Warp** is MuJoCo rewritten to run on NVIDIA GPUs, developed together by Google DeepMind and NVIDIA, and installed as a separate package (`mujoco-warp`). It computes the same physics, from the same model files, but for thousands of copies of the robot at the same time, each in a different situation (each copy is called a *world*). This is what makes training fast: a learning algorithm needs millions of attempts, and MuJoCo Warp runs thousands of them in parallel.

It is written with **Warp**, an NVIDIA library to write GPU programs in Python. A GPU program is called a *kernel*; one step of MuJoCo Warp launches many small kernels, one for each stage of the physics (positions, forces, contacts, solver…).

The same simulation as above, for 1 024 pendulums:

```python
import mujoco_warp as mjw

warp_model = mjw.put_model(model)                 # copy the model to the GPU
warp_data = mjw.make_data(model, nworld=1024)     # 1 024 states on the GPU
mjw.step(warp_model, warp_data)                   # one step for all of them
```

What changes for you: the state lives in the GPU's memory, as Warp arrays with one row per world (`warp_data.qpos` has the shape 1 024 × 1 here); computations run in 32-bit floating point numbers instead of MuJoCo's 64-bit, which is precise enough for learning (measured below). MuJoCo Warp is still young: its documentation calls it a beta, and some features of MuJoCo are missing; the tutorial's models stay within what it supports. It does not draw: images are drawn with MuJoCo.

First used in: lesson 00. [MuJoCo Warp documentation](https://mujoco.readthedocs.io/en/stable/mjwarp/) · [Warp](https://nvidia.github.io/warp/)

#### PyTorch: computing on the GPU

**PyTorch**, made by Meta, is the most widely used library for neural networks, in research and in industry. Its basic object is the **tensor**: an array of numbers, like a NumPy array, that can live in the GPU's memory. An operation on a tensor (`torch.cos`, `+`, `*`…) applies to every element at once, on the GPU:

```python
import torch

angles = torch.linspace(0.0, 1.0, 5, device="cuda")   # 5 angles, in the GPU's memory
heights = 0.5 * (1 - torch.cos(angles))                # 5 heights, computed in one go
```

PyTorch also computes derivatives automatically (*autograd*): this is what makes learning possible, because to improve a neural network you need to know in which direction to change each of its numbers. This lesson only uses tensors; autograd comes with learning, in lesson 01.

PyTorch and Warp can **share** an array in the GPU's memory without copying it: `wp.to_torch` gives a PyTorch tensor that points to the memory of a Warp array. This is how the learning code of the next lessons reads the state of thousands of robots and writes their motor commands, with no copy at each step.

First used in: lesson 00. [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html)

#### Neural networks and their optimizers

To learn, a robot needs a **neural network**: a function made of many adjustable numbers (its *parameters*), which turns what the robot senses into motor commands. A robot does not see the way we do: it measures. Its *sensors* give numbers, such as the angle and speed of each joint, the forces under its feet, its tilt measured by an inertial unit, and sometimes images from a camera; together, these numbers are its *observation*. Learning means adjusting these numbers little by little. Two pieces of software are needed for that:

- a way to **build the network** from layers: a *linear* layer multiplies its inputs by a table of numbers, an *activation* such as `tanh` bends the result, and stacking a few of them gives a network able to represent complicated behaviours;
- an **optimizer**, which changes the parameters in the right direction. The derivative of the error tells, for each parameter, whether increasing it makes the error grow or shrink; the optimizer then moves each parameter a small step the other way. *Adam*, the most common optimizer, adapts the size of the step for each parameter.

PyTorch provides both pieces: `torch.nn` for the layers, `torch.optim` for the optimizers.

```python
import torch

network = torch.nn.Sequential(          # 3 inputs -> 64 -> 1 output
    torch.nn.Linear(3, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1)
)
optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)

observation = torch.tensor([[0.6, 0.0, 1.0]])
loss = (network(observation) - 1.0).pow(2).mean()   # how far the output is from a target
loss.backward()                                     # compute the derivatives
optimizer.step()                                    # change the parameters a little
```

This example was run on the Jetson (PyTorch 2.15). Lessons 01 and 02 build their network with `torch.nn` and train it with `torch.optim.Adam` in the same way; what they write by hand is the learning algorithm around them, PPO.

[PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html)

#### Ready-made reinforcement learning: Stable-Baselines3, RSL-RL

**Reinforcement learning** is learning by trial and error: the robot acts, receives a reward that says how well it did, and its network is adjusted so that good actions become more likely. An algorithm such as **PPO** (*Proximal Policy Optimization*) organizes this: it lets the robot try many times, measures which actions paid off, then improves the network without changing it too abruptly. Writing such an algorithm takes a few hundred lines; libraries provide it ready to use.

**Stable-Baselines3** is the reference library on the PyTorch side: PPO, SAC, DQN and other algorithms, carefully tested and documented. It works with any *environment* that follows the interface of the **Gymnasium** library: an object that receives an action and returns the new observation (what the robot's sensors now measure) and its reward. Gymnasium also provides classic examples, some of them simulated with MuJoCo.

```python
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

env = make_vec_env("Pendulum-v1", n_envs=4, seed=0)    # 4 pendulums with a motor, on the CPU
model = PPO(                                            # PPO with a small neural network
    "MlpPolicy", env, device="cpu", seed=0,
    n_steps=1024, gae_lambda=0.95, gamma=0.9, n_epochs=10, ent_coef=0.0,
    learning_rate=1e-3, clip_range=0.2, use_sde=True, sde_sample_freq=4,
)
model.learn(total_timesteps=100_000)                    # train
mean, spread = evaluate_policy(model, gym.make("Pendulum-v1"), n_eval_episodes=10)
model.save("ppo_pendulum")
```

`Pendulum-v1` is a classic Gymnasium task, with its own simple physics (not MuJoCo): a pendulum starts at a random angle and must be swung up and held upright with a weak motor. At each of the 200 steps of an episode, it loses points for being away from upright, for spinning fast and for pushing hard, so the best possible score is close to 0.

This example was run on the Jetson (Stable-Baselines3 2.9.2, Gymnasium 1.4.0, PyTorch 2.15, seed 0). Over 10 evaluation episodes, the mean score went from −1 114.7 before training to **−234.5** after 100 000 steps, which took 99 s on the CPU: the pendulum learned to swing up and stay upright. Its two packages are not in the `requirements-jetson.txt` of this lesson; to run it, install them first: `pip install stable-baselines3==2.9.2 gymnasium==1.4.0`. Its 10 test episodes start at random angles, without a seed, so the score changes from one run to the other: run again on 2026-12-31, the example gave −105.3, then −153.1, −133.6 and −116.6 when its model was evaluated three more times.

Trying it taught two things, which are also its limits for this tutorial:

- **The settings matter as much as the algorithm.** With its default settings (`PPO("MlpPolicy", env)`, one pendulum), the same training ran for 171 s and ended worse than it started: −1 178.3 instead of −980.2. The settings above, close to the ones that RL Zoo (the collection of tuned settings of Stable-Baselines3) gives for this pendulum, made the difference.
- **It is made for environments on the CPU.** Its environments run a few at a time, on the CPU, each step coming back to Python; Stable-Baselines3 even warns when PPO runs on the GPU with a small network, because each step handles too little data to keep the GPU busy. It is the simplest way to start, but it cannot use thousands of robots simulated on the GPU, which is what a walking robot needs.

**RSL-RL**, from ETH Zurich's Robotic Systems Lab, is a compact PPO in PyTorch made for exactly that case: thousands of environments on the GPU, whose observations and rewards stay on the GPU as tensors. It is one of the learning libraries of NVIDIA's Isaac Lab, and the one of **mjlab**, a framework that builds robot learning tasks on MuJoCo Warp. It was used to choose the tools of this tutorial (below), and comes in lesson 03, once PPO has been written by hand.

[Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/en/master/) · [RSL-RL](https://github.com/leggedrobotics/rsl_rl) · [mjlab](https://github.com/mujocolab/mjlab)

#### The other way: JAX, MJX and Brax

Before MuJoCo Warp, GPU training with MuJoCo went through another family of tools, from Google, which you will meet in many examples online:

- **JAX** is a numerical computing library, like PyTorch, built around transformations of functions: `jit` compiles a function for the GPU, `vmap` turns a function written for one example into one for a whole batch, `grad` computes derivatives. Networks and optimizers come from **Flax** and **Optax**;
- **MJX** is MuJoCo rewritten in JAX (`mujoco-mjx`). With `jit` and `vmap`, a whole training loop, physics and learning, compiles into a single GPU program;
- **Brax** provides PPO and other algorithms in JAX, which train on MJX environments; **MuJoCo Playground**, from Google DeepMind, gathered ready-made environments for them, up to its version 0.2 (its version 1.0 moved to PyTorch, see below).

The first version of this lesson was written with them, and they work: MJX follows MuJoCo to a millionth of a radian on this pendulum, and with the recommended settings of Playground 0.2, Brax taught a pendulum to swing up in 7 minutes on the Jetson. Two things made the tutorial leave them, explained in the next part. The JAX version of this lesson stays in the history of the repository (commit `ff9172b`).

[JAX](https://docs.jax.dev/en/latest/) · [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) · [Brax](https://github.com/google/brax) · [MuJoCo Playground](https://playground.mujoco.org/)

#### The two families side by side

| Role | PyTorch family (this tutorial) | JAX family |
|---|---|---|
| Arrays and derivatives on the GPU | PyTorch | JAX |
| Building a neural network | `torch.nn` | Flax |
| Optimizers (Adam…) | `torch.optim` | Optax |
| Physics engine on the GPU | MuJoCo Warp | MJX (or MuJoCo Warp, through MJX) |
| Ready-made reinforcement learning for GPU environments | RSL-RL, mjlab, MuJoCo Playground (from 1.0) | Brax, MuJoCo Playground (up to 0.2) |
| Ready-made reinforcement learning for CPU environments | Stable-Baselines3, Gymnasium | — |

Within a family, the pieces fit together. Across families, they mix badly: JAX cannot compute the derivatives of a PyTorch network, nor PyTorch those of a JAX function, and calling PyTorch in the middle of a compiled JAX loop breaks it into many small pieces. MuJoCo Warp does not have this problem with PyTorch: both share the GPU's memory without copies, and the repeated part, the physics, is made fast by a CUDA graph (shown below) instead of a JAX compilation.

#### Why the rest of the tutorial uses MuJoCo Warp and PyTorch

1. **It is the direction MuJoCo is taking.** MuJoCo Warp is developed by the MuJoCo team at Google DeepMind with NVIDIA. MJX itself can now run on MuJoCo Warp instead of JAX: its documentation says this Warp backend removes the bottlenecks of the JAX one on contacts and constraints, the JAX one staying a good option for small scenes. MuJoCo Playground, Google DeepMind's own collection of training environments, made the same move: up to its version 0.2, it was written in JAX for MJX and Brax; its version 1.0 is written in PyTorch, simulates with MuJoCo Warp (or native MuJoCo) and trains with RSL-RL, the old JAX code being kept apart. mjlab is built on MuJoCo Warp too.
2. **MJX no longer has a maintained learning library of its own.** MJX is still maintained, but Brax, the library made to train on it, is in maintenance mode: its README says that only its training part is still maintained, and points to MJX, MuJoCo Warp and Playground for the rest. Its latest release did not even run with JAX 0.12: Brax 0.14.2 calls a function that JAX 0.12 removed (`jax.device_put_replicated`), and the example above needed a hand-written repair. On the PyTorch side, RSL-RL, Stable-Baselines3 and mjlab are active, and PyTorch is what most of robot learning uses.
3. **It was measured, on the robot of this tutorial.** The 2D biped of lesson 02 was trained both ways on the Jetson, three times each: MJX with PPO written by hand in JAX, and MuJoCo Warp with RSL-RL's PPO in PyTorch. With the same starting network, both learned equally well: after 20 million steps, their rewards per step were the same within a few percent (2.19 to 2.31 and 2.20 to 2.22). None of the policies tested afterwards with 1 024 robots fell; those of MuJoCo Warp had trained longer, 50 million steps against 20 million. MuJoCo Warp + PyTorch trained 1.65 times faster with 1 024 robots in parallel, and 3.7 times faster with 4 096. On the physics alone, MuJoCo Warp computed 1.27 million biped steps per second, MJX 0.18 million. The full comparison is in [`documentation/features/choix-pile.md`](../../documentation/features/choix-pile.md).
4. **Understanding before using** stays the rule. Lessons 01 and 02 write PPO by hand, in a few hundred lines of PyTorch, with the network and Adam taken from PyTorch; RSL-RL comes in lesson 03, as a tool you then know from the inside.

The price, honestly stated: MuJoCo Warp is young (a beta, whose interface still changes between versions) and runs only on NVIDIA GPUs; on a model as small as this pendulum, MJX is faster (measured below); and making PyTorch and Warp work together asks for some care, shown in this lesson (one shared CUDA stream, a CUDA graph).

#### The helpers

Three more packages appear in the code of this lesson, for everything that is not physics or learning:

- **NumPy**, arrays on the CPU: the angles recorded by MuJoCo, the results saved to CSV files;
- **matplotlib**, curves: the plot of the angle over time;
- **Pillow**, images: it joins the images drawn by MuJoCo into a GIF.

First used in: lesson 00.

### The model: describing a robot in MJCF

MuJoCo reads robots from text files in **MJCF**, an XML format. Here is the heart of [`pendulum.xml`](pendulum.xml):

```xml
<option timestep="0.002" gravity="0 0 -9.81"/>

<body name="bar" pos="0 0 0.5">
  <joint name="pivot" type="hinge" axis="0 1 0" damping="0.02"/>
  <geom name="rod" type="capsule" fromto="0 0 0  0 0 -0.5" size="0.025" density="500"/>
  <body name="ball" pos="0 0 -0.5">
    <geom name="ball" type="sphere" size="0.07" density="1000"/>
  </body>
</body>
```

Read it from the outside in:

- a **body** is a rigid part of the robot. The `bar` body is placed 0.5 m above the origin; the `ball` body is attached to it, 0.5 m lower, so it moves with it;
- a **joint** says how a body can move relative to its parent. A `hinge` joint is a rotation around one axis, here the `y` axis: the pendulum swings in the `x`–`z` plane. `damping` adds a little friction, so the swings slowly get smaller;
- a **geom** is a shape: it gives the body its look, its collisions and, through `density` (in kg/m³), its mass;
- the **timestep** is the duration of one simulation step: 2 ms here.

The full file also has a light, a camera and a floor, used only to draw images.

[`01_model.py`](01_model.py) loads the file and prints what MuJoCo built from it:

```
Model loaded from pendulum.xml
  bodies:             3  (the world, the bar, the ball)
  joints:             1  (the pivot)
  degrees of freedom: 1  (one angle is enough to describe the pendulum)
  geoms:              3  (floor, rod, ball: the shapes that are drawn)
  timestep:           0.002 s
  mass of 'bar': 0.524 kg
  mass of 'ball': 1.437 kg
```

The **degrees of freedom** are the numbers needed to describe the position of the robot. A pendulum has one: its angle. The 2D biped of lesson 02 has 9. MuJoCo computed the masses itself, from the volume of each shape and its density.

### Simulating step by step, on the CPU

MuJoCo separates two things:

- the **model** (`MjModel`): everything that does not change during a simulation, such as masses, sizes and the timestep;
- the **data** (`MjData`): the state, which changes at every step, such as the time, the angle of the joint (`qpos`) and its speed (`qvel`).

A simulation is a loop that calls `mj_step`, which moves the data forward by one timestep. From [`pendulum.py`](pendulum.py):

```python
data = mujoco.MjData(model)
data.qpos[0] = start_angle          # start the pendulum away from the vertical
for i in range(steps):
    mujoco.mj_step(model, data)     # advance the physics by 2 ms
    times[i], angles[i] = data.time, data.qpos[0]
```

[`02_simulate_cpu.py`](02_simulate_cpu.py) starts the pendulum at 0.6 rad (about 34°) and simulates 5 s, that is 2 500 steps:

```
Simulating 5.0 s (2500 steps of 0.002 s), start at 0.6 rad
  t = 0.50 s   angle = -0.355 rad
  t = 1.00 s   angle = -0.168 rad
  t = 1.50 s   angle = +0.543 rad
  ...
  t = 5.00 s   angle = -0.522 rad
```

The angle goes from positive to negative and back: the pendulum swings. It never quite comes back to 0.6 rad, because of the damping.

### Does the simulator tell the truth?

MuJoCo computes exactly what the MJCF file describes, nothing more. The simulation can only be as true as that description: if the file gives the bar the wrong mass, forgets the friction of the pivot or simplifies the shape of a foot, the simulated robot moves differently from the real one, however precise the computation. The more carefully the file is written (measured sizes and masses, realistic friction, motors with their real limits), the closer the simulation comes to reality. For a robot that will one day be built, this is the main source of surprises when going from simulation to the real world.

Before trusting a model, it is worth checking it against something we already know. For a pendulum, we know its **period**, the time of one full swing there and back: physics gives it with a formula, without any simulation. If the simulated pendulum swings at the right pace, the file describes it correctly.

For small swings, physics gives the period of a rigid pendulum:

$$T_0 = 2\pi \sqrt{\frac{I}{m\,g\,d}}$$

- $I$ is how hard the pendulum is to turn around its pivot (its moment of inertia): $\frac{1}{3} m_{bar} L^2$ for the bar, plus $m_{ball} (L^2 + \frac{2}{5} r^2)$ for the ball, with $L = 0.5$ m and $r = 0.07$ m;
- $m$ is the total mass, $g = 9.81$ m/s² the gravity, and $d$ the distance from the pivot to the centre of mass.

Large swings are a little slower; a known correction multiplies $T_0$ by $1 + \frac{a^2}{16} + \frac{11 a^4}{3072}$, where $a$ is the starting angle. The function `theoretical_period` in [`pendulum.py`](pendulum.py) does this computation; `02_simulate_cpu.py` compares it with the period measured in the simulation (the mean time between two passes through the vertical in the same direction):

```
Period measured in the simulation: 1.417 s
Period computed by hand:           1.418 s
Difference: 0.1%
```

The two agree to 0.1 %. The small gap comes from what the computation leaves out: the bar is a capsule with a thickness, not a thin line, and the damping slows the swing slightly. An automatic test checks that the gap stays below 2 %, for a small and a large swing.

### PyTorch: tensors on the GPU

[`03_pytorch_tensors.py`](03_pytorch_tensors.py) computes the height of the ball above its lowest point, first for one angle, then for five, with the same function:

```python
def swing_height(angle, length=0.5):
    return length * (1 - torch.cos(angle))
```

```
PyTorch runs on: NVIDIA Thor
One angle: 0.0873 m
5 angles at once:
  angle 0.00 rad -> height 0.0000 m
  angle 0.25 rad -> height 0.0155 m
  angle 0.50 rad -> height 0.0612 m
  angle 0.75 rad -> height 0.1342 m
  angle 1.00 rad -> height 0.2298 m
10 million angles, first call (loads the GPU code): 2.7 ms
10 million angles, second call: 1.2 ms
```

The function was written for one angle; given a tensor of angles, every operation in it applies to all of them at once. On the GPU, 10 million angles take about a millisecond. Two details matter when timing GPU code. The GPU works in the background: Python sends it the work and moves on, so `torch.cuda.synchronize()` waits for the GPU to finish before reading the clock. And the first call is a little slower, because the GPU code is loaded then.

### MuJoCo Warp: the same pendulum on the GPU

[`04_warp_one_pendulum.py`](04_warp_one_pendulum.py) simulates the same 5 s with MuJoCo Warp, for one pendulum, and compares the two:

```
GPU: NVIDIA Thor
MuJoCo Warp simulation of 2500 steps: 10.0 s (loading the GPU code included)
Largest difference between MuJoCo (CPU) and MuJoCo Warp (GPU): 6.9e-07 rad
Curve written to results/angle_mujoco_vs_warp.png
```

![Angle of the pendulum over 5 seconds, between +0.6 and -0.6 rad: four swings whose size slowly decreases. The MuJoCo curve, on the CPU, and the MuJoCo Warp curve, on the GPU, lie exactly on top of each other.](results/angle_mujoco_vs_warp.png)

The largest difference over 2 500 steps is less than one millionth of a radian: the same physics, even in 32-bit numbers. Note the 10 s: for a single pendulum, MuJoCo Warp is far slower than MuJoCo on the CPU, which runs the whole script `02` in a fraction of a second. Each `mjw.step` launches many small kernels, one after the other, from Python; with a single pendulum, the GPU spends its time waiting for the next one. MuJoCo Warp is not made for one pendulum. It is made for this:

### Thousands of pendulums at once

[`05_warp_many_pendulums.py`](05_warp_many_pendulums.py) starts each pendulum at its own angle, between 0.2 and 1.0 rad, and simulates them all for 5 s, in two ways:

- a **Python loop** that calls `mjw.step` 2 500 times, as in script `04`;
- a **CUDA graph**: the kernels of one step are *recorded* once, then the recording is replayed 2 500 times, each replay being a single command to the GPU.

```python
graph = record_step(warp_model, data)   # wp.ScopedCapture around one mjw.step
replay(graph, 2500)                     # wp.capture_launch, 2 500 times
```

| Pendulums | Python loop | Recording the graph | CUDA graph | Steps per second, loop | Steps per second, graph |
|---:|---:|---:|---:|---:|---:|
| 1 | 8.30 s | 0.03 s | 0.48 s | 301 | 5 236 |
| 64 | 8.23 s | 0.01 s | 0.50 s | 19 444 | 323 163 |
| 1 024 | 8.36 s | 0.01 s | 0.73 s | 306 230 | 3 520 350 |
| 4 096 | 8.64 s | 0.01 s | 1.19 s | 1 185 630 | 8 619 350 |
| 16 384 | 9.22 s | 0.01 s | 3.48 s | 4 443 330 | 11 777 700 |

Three things to read in this table:

- **With the Python loop, the time barely depends on the number of pendulums**: 3.3 to 3.7 ms per step, whether there is 1 pendulum or 16 384. The cost is not the physics, it is Python sending the kernels one by one.
- **The CUDA graph removes most of that cost**: 17 times faster for 1 pendulum, 2.7 times for 16 384. Preparing it (one warm-up step, then the recording) takes one to three hundredths of a second.
- **With the graph, the GPU fills up**: from 1 to 1 024 pendulums the time barely grows, because one pendulum leaves almost all of the GPU's cores idle; at 16 384, the Jetson simulates nearly 12 million steps per second.

Using PyTorch and Warp together asks for one precaution. Each sends its work to the GPU through a **CUDA stream**, a queue whose work is done in order. They must share one stream, so that a step of MuJoCo Warp and a PyTorch computation queued after it run in that order. But the stream PyTorch uses by default is the GPU's *null stream*, on which a CUDA graph cannot be recorded. This is why `start_gpu()` in [`pendulum.py`](pendulum.py) creates one dedicated stream and gives it to both PyTorch and Warp: their work stays in order, and the graph can be recorded.

**And MJX?** The same measure with MJX, the JAX version of this lesson, on the same day, the same Jetson and the same pendulum (JAX 0.12.0.1, MJX 3.17.0), with its whole 2 500-step loop compiled by `jit`:

| Pendulums | MJX, compilation + run | MJX, run | MJX, steps per second | MuJoCo Warp with a CUDA graph, steps per second |
|---:|---:|---:|---:|---:|
| 1 | 1.97 s | 0.18 s | 14 169 | 5 236 |
| 1 024 | 1.91 s | 0.22 s | 11 431 932 | 3 520 350 |
| 16 384 | 2.78 s | 1.08 s | 37 879 216 | 11 777 700 |

On this pendulum, **MJX is about 3 times faster**. A pendulum is the most favourable case for it: one joint, no contact, so very little work per step, and a whole loop that the compiler can optimize at once. On the 2D biped of lesson 02, which touches the ground with its feet, it is the other way round: MuJoCo Warp computed 7 times more steps per second than MJX (1.27 million against 0.18 million, with 1 024 bipeds). This is what the MuJoCo documentation says too: MJX's JAX backend suits small scenes, MuJoCo Warp scenes with contacts. The robots of this tutorial walk, touch the ground and fall: they are of the second kind.

### PyTorch and MuJoCo Warp share memory

[`06_zero_copy.py`](06_zero_copy.py) creates 4 pendulums and gives PyTorch a view of their angles with `wp.to_torch(data.qpos)`:

```
GPU: NVIDIA Thor
PyTorch tensor and MuJoCo Warp array at the same GPU address: True
Angles at the start (rad):       [0.2, 0.4, 0.6, 0.8]
Angles after 0.5 s (rad):        [-0.125, -0.245, -0.355, -0.45]
Heights computed by PyTorch (m): [0.004, 0.015, 0.031, 0.05]
Speeds before the push (rad/s):  [-0.69, -1.388, -2.101, -2.833]
Speeds one step after the push:  [1.315, 0.622, -0.087, -0.815]
```

The PyTorch tensor and the MuJoCo Warp array are at the same address: they are the same numbers in the GPU's memory, seen by two libraries. When MuJoCo Warp moves the pendulums, the tensor shows the new angles without being asked; when PyTorch adds 2 rad/s to the speeds, MuJoCo Warp simulates the push. Nothing was copied, in either direction. This is called **zero copy**, and it is how the next lessons connect the two: MuJoCo Warp computes the state of thousands of robots, PyTorch reads it, chooses the motor commands with its network and writes them, all in the GPU's memory.

### Images without a screen

To see the pendulum, MuJoCo can draw the scene into an image, in memory, with `mujoco.Renderer`. On a Jetson used over SSH there is no screen; **EGL** lets the GPU draw anyway. It is chosen with the variable `MUJOCO_GL`, before `mujoco` is imported. From [`07_render_gif.py`](07_render_gif.py):

```python
os.environ.setdefault("MUJOCO_GL", "egl")
...
with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
    renderer.update_scene(data, camera="side")
    frame = renderer.render()           # an image: 240 x 320 pixels x 3 colours
```

The script draws one image every 20 steps (25 images per second of simulated time) and joins them into the GIF at the top of this page:

```
125 frames of 320x240 drawn with MUJOCO_GL=egl
GIF written to results/pendulum.gif (271 KB)
```

The images come from native MuJoCo: the simulation runs on the CPU, the drawing on the GPU through EGL. MuJoCo Warp itself does not draw. The lessons always work this way: learn with MuJoCo Warp, look with MuJoCo.

## The robot

The pendulum of [`pendulum.xml`](pendulum.xml):

| Part | Shape | Size | Mass |
|---|---|---|---|
| Bar | capsule (a cylinder with round ends) | 0.5 m long, 2.5 cm radius, density 500 kg/m³ | 0.524 kg |
| Ball | sphere | 7 cm radius, density 1000 kg/m³ | 1.437 kg |
| Pivot | hinge joint around `y`, 0.5 m above the origin | damping 0.02 | — |

Timestep 2 ms, gravity 9.81 m/s², no motor. The camera `side` looks at the pendulum from the side; the floor is only drawn (it touches nothing).

## Results

Every result of this lesson comes from one run on 2026-12-16, on an NVIDIA Jetson AGX Thor (JetPack 7.2.2, CUDA 13.2), with the versions of [`requirements-jetson.txt`](requirements-jetson.txt): PyTorch 2.15.0, Warp 1.18.0, MuJoCo and MuJoCo Warp 3.17.0. The MJX comparison was run the same day with JAX 0.12.0.1 and MJX 3.17.0. Nothing in this lesson is random, so there is no seed: running the scripts again gives the same angles and periods; the times can vary by a few percent.

| Result | Value |
|---|---|
| Period, simulation versus computation by hand (start at 0.6 rad) | 1.417 s versus 1.418 s: 0.1 % apart |
| Largest difference MuJoCo (CPU) versus MuJoCo Warp (GPU), 2 500 steps | 6.9 × 10⁻⁷ rad |
| 10 million angles with PyTorch on the GPU: first call, then second call | 2.7 ms, then 1.2 ms |
| MuJoCo Warp, 16 384 pendulums × 2 500 steps | 9.22 s with a Python loop, 3.48 s with a CUDA graph: about 12 million steps per second |
| MJX on the same pendulums | 1.08 s after compilation: about 38 million steps per second (MuJoCo Warp is 7 times faster on the biped of lesson 02) |
| PyTorch tensor and MuJoCo Warp array | the same GPU memory, no copy |
| GIF, 125 images of 320 × 240, without a screen | 271 KB |

In words: MuJoCo's simulation of the pendulum matches the theory; MuJoCo Warp gives the same result as MuJoCo; the GPU only pays off with many pendulums at once and with a CUDA graph; PyTorch works directly on the state of the simulation; and on a model this small, MJX is faster, while MuJoCo Warp wins on robots with contacts.

To get these results again, from the root of the repository, in the environment of *Setup*:

```bash
python lessons/00-mujoco-warp-pytorch-basics/01_model.py      # then 02_ ... 07_ in order
```

The seven scripts together take about a minute and a half on the Jetson, most of it in script `05`; the files of [`results/`](results/) are written again. Its tests:

```bash
cd lessons/00-mujoco-warp-pytorch-basics
python -m pytest              # quick tests: model, period versus theory, error messages
python -m pytest -m heavy     # MuJoCo Warp on the GPU versus MuJoCo, batch, zero copy
```

**Changes since the first version.** 2026-12-17, security: `requirements-jetson.txt` now asks for `setuptools` 84.2.1, because the older version that comes with PyTorch has known vulnerabilities. If you installed the lesson before, run its `pip install -r` command again (*Setup*). The code and the results are unchanged. Same day, two corrections in the text: the speed of one pendulum in the comparison with MJX (5 236 steps per second, as in `results/speed.csv`, not 5 245), and how long the compared biped policies had trained. 2026-12-30: a section *Setup*, after *Goal*, gives the commands to set up the environment of the lesson, the same as that of lessons 01 and 02; the `pip install -r` command moved there from this section. The code and the results are unchanged. 2026-12-31, missing information: the example of Stable-Baselines3 now gives the command that installs its two packages, which the lesson does not install, and says that its score changes from one run to the other. Same day, additional information: `requirements-jetson-lock.txt` made again in a new environment with the commands of *Setup*: only Pygments, a package of pytest, changed (2.21.1 instead of 2.21.0); the packages to install are unchanged.

## Going further

**Explore the pendulum yourself.** Everything in this lesson can be changed in a few lines. Starting the pendulum almost upside down (3 rad) in `02_simulate_cpu.py` shows the limit of the period formula, which is made for moderate swings. Setting `damping="0"` in `pendulum.xml` removes the friction: the swings no longer get smaller, and any slow drift that remains comes from the simulation itself, which advances in steps of 2 ms instead of continuously. Raising the number of pendulums in `05_warp_many_pendulums.py` shows where the GPU is full: beyond that point, the time grows with the batch.

**Build other models.** The MJCF format describes far more than a pendulum: several bodies chained together, motors, contacts with a floor. A double pendulum (a second bar hanging from the ball) is a good next exercise: its motion becomes chaotic, two starts a hair apart end up completely different. The [MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/overview.html) describes every element of the format, and *MuJoCo Menagerie* gathers models of real robots, from robot arms to humanoids.

**Make the pendulum act.** So far the pendulum only falls and swings; it decides nothing. In **lesson 01**, it gets a motor at its pivot, and the question becomes: what torque should the motor apply, at each instant, to reach a goal? Nobody writes that rule by hand: a small neural network learns it by trial and error, rewarded when it gets closer to the goal. This is **reinforcement learning**. Lesson 01 explains its ideas (agent, observation, action, reward, policy) and writes the PPO algorithm in PyTorch, using everything seen here: MuJoCo Warp to simulate thousands of pendulums at once, a CUDA graph to make it fast, zero copy to connect it to PyTorch, and autograd to make the network learn.
