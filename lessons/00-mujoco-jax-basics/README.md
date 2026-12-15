# Lesson 00 — MuJoCo and JAX basics, on a pendulum

![A blue bar with a red ball at its end swings from left to right above a grey floor, on a light blue sky, for 5 seconds; each swing is a little smaller than the previous one.](results/pendulum.gif)

## Goal

By the end of this lesson, you will know:

- how a robot is described for the MuJoCo physics engine, and how a simulation moves forward step by step;
- how to check that a simulation tells the truth, by comparing it with a computation done by hand;
- what the two key tools of JAX do: `jit` (compile once, run fast) and `vmap` (apply a function to a whole batch at once);
- how MJX runs the same physics on the GPU, for thousands of pendulums at the same time;
- how to make images and a GIF of a simulation, without a screen.

**Before you start**: basic Python (functions, loops, lists). No physics engine, no JAX and no machine learning knowledge is needed. You can read the whole lesson without running anything; to run it yourself, follow [`INSTALL.md`](../../INSTALL.md) first.

The example is a simple pendulum: a bar hanging from a pivot, with a ball at its end. It has no motor and learns nothing. It is small enough to understand completely, and it is the starting point of lesson 01, where a pendulum with a motor learns to swing up.

## Concepts

### How this tutorial works

Each lesson is a folder of its own, with its text (this file), its code, its model, its results and its tests. Every number, curve and GIF you see comes from a real run, and the lesson tells you exactly how to get it again. The rules are in [`lessons/README.md`](../README.md); technical terms are explained in the [glossary](../../GLOSSARY.md).

The code of this lesson is in six small scripts, numbered in reading order. Each one runs alone, from any folder:

```bash
python lessons/00-mujoco-jax-basics/01_model.py
```

The pieces of code they share are in [`pendulum.py`](pendulum.py).

### The tools

Learning to control a robot in simulation needs two kinds of tools:

- a **physics engine**, which computes how the robot moves: given its shape, its masses, its motors and the forces applied, where is it 2 ms later?
- a **numerical computing library**, which runs the learning: a neural network that decides the motor commands, and the algorithm that improves it from experience. These computations are made of huge numbers of multiplications, which a GPU does fast.

Here are the tools you will meet most often in robot learning, what each one does, and how it is used. The first three are the ones of this lesson.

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

First used in: lesson 00. [Documentation](https://mujoco.readthedocs.io/en/stable/overview.html)

#### MJX: MuJoCo on the GPU

MJX is MuJoCo rewritten with JAX, and installed as a separate package (`mujoco-mjx`). It computes the same physics, but as JAX functions: they run on the GPU, and they can simulate thousands of copies of the robot at the same time, each in a different situation. This is what makes training fast: a learning algorithm needs millions of attempts, and MJX runs thousands of them in parallel.

The same simulation as above, with MJX:

```python
from mujoco import mjx

mjx_model = mjx.put_model(model)       # copy the model to the GPU
mjx_data = mjx.make_data(model)        # a state on the GPU
mjx_data = mjx.step(mjx_model, mjx_data)  # one step, computed by the GPU
```

What changes for you: MJX states cannot be modified in place (JAX arrays never change; you build a new state instead, with `replace`), and the first call is slow because JAX compiles the code for the GPU. MJX is slower than MuJoCo for a single robot: its strength is the batch. It supports most features of MuJoCo, not all of them; the tutorial's models stay within what it supports. Its images are drawn with MuJoCo: MJX does not draw.

First used in: lesson 00. [Documentation](https://mujoco.readthedocs.io/en/stable/mjx.html)

#### JAX: computing on the GPU

JAX is a Python library made by Google for numerical computing. Its arrays look like NumPy's (`jnp.cos`, `jnp.sum`, `jnp.linspace`…), but JAX adds three transformations, functions that take your function and give back a new one:

- `jax.jit` compiles a function for the GPU: the first call is slow, the next ones are fast;
- `jax.vmap` turns a function written for one example into a function for a whole batch;
- `jax.grad` computes the derivative of a function automatically. This is what makes learning possible: to improve a neural network, you need to know in which direction to change each of its numbers.

```python
import jax
import jax.numpy as jnp

def height(angle):
    return 0.5 * (1 - jnp.cos(angle))     # height of the ball above its lowest point

fast_height = jax.jit(height)              # compiled for the GPU
heights = jax.vmap(height)(jnp.array([0.1, 0.5, 1.0]))  # three angles at once
slope = jax.grad(height)(0.6)              # derivative: 0.5 * sin(0.6), about 0.28
```

JAX asks for a particular style: functions without side effects (they only compute a result from their inputs), arrays that are never modified in place, and random numbers drawn from explicit keys. This style is what allows it to compile and to batch everything. This lesson uses `jit` and `vmap`; `grad` comes with learning, in the next lessons.

First used in: lesson 00. [Documentation](https://docs.jax.dev/en/latest/)

#### Neural networks and their optimizers: PyTorch, and Flax with Optax in JAX

To learn, a robot needs a **neural network**: a function made of many adjustable numbers (its *parameters*), which turns what the robot senses into motor commands. A robot does not see the way we do: it measures. Its *sensors* give numbers, such as the angle and speed of each joint, the forces under its feet, its tilt measured by an inertial unit, and sometimes images from a camera; together, these numbers are its *observation*. Learning means adjusting these numbers little by little. Two pieces of software are needed for that:

- a way to **build the network** from layers: a *linear* layer multiplies its inputs by a table of numbers, an *activation* such as `tanh` bends the result, and stacking a few of them gives a network able to represent complicated behaviours;
- an **optimizer**, which changes the parameters in the right direction. The derivative of the error tells, for each parameter, whether increasing it makes the error grow or shrink; the optimizer then moves each parameter a small step the other way. *Adam*, the most common optimizer, adapts the size of the step for each parameter.

**PyTorch**, made by Meta, is the most widely used library for this, in research and in industry. It provides both pieces: `torch.nn` for the layers, `torch.optim` for the optimizers. A network is an object whose parameters change in place.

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

In JAX, the same two pieces come from two libraries, both made by Google:

- **Flax** builds networks from layers, like `torch.nn`. Its module `flax.nnx` is written to feel close to PyTorch;
- **Optax** provides the optimizers, like `torch.optim`: Adam and many others, which can be combined (for example Adam plus a limit on the size of each step).

The same network and the same learning step, in JAX:

```python
import jax.numpy as jnp
import optax
from flax import nnx

network = nnx.Sequential(               # 3 inputs -> 64 -> 1 output
    nnx.Linear(3, 64, rngs=nnx.Rngs(0)), nnx.tanh, nnx.Linear(64, 1, rngs=nnx.Rngs(1))
)
optimizer = nnx.Optimizer(network, optax.adam(1e-3), wrt=nnx.Param)

observation = jnp.array([[0.6, 0.0, 1.0]])

def loss(network):                      # how far the output is from a target
    return ((network(observation) - 1.0) ** 2).mean()

value, derivatives = nnx.value_and_grad(loss)(network)   # compute the derivatives
optimizer.update(network, derivatives)                    # change the parameters a little
```

Both examples were run on the Jetson (PyTorch 2.15, Flax 0.12.12, Optax 0.2.8). Line for line, they do the same thing. The difference is underneath: in JAX, the derivatives come from `jax.grad`, so the learning step is an ordinary JAX function, which `jit` can compile and `vmap` can batch, together with the simulation.

Lessons 01 and 02 go one step further back: they write the small network and the Adam optimizer by hand, in a few lines of JAX, so that you see what these libraries do inside. Flax and Optax are what you would use afterwards, for larger networks.

[PyTorch documentation](https://pytorch.org/docs/stable/index.html) · [Flax documentation](https://flax.readthedocs.io/) · [Optax documentation](https://optax.readthedocs.io/)

#### Ready-made reinforcement learning: Stable-Baselines3, and Brax in JAX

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

This example was run on the Jetson (Stable-Baselines3 2.9.2, Gymnasium 1.4.0, PyTorch 2.15, seed 0). Over 10 evaluation episodes, the mean score went from −1 114.7 before training to **−234.5** after 100 000 steps, which took 99 s on the CPU: the pendulum learned to swing up and stay upright.

Trying it taught two things:

- **The settings matter as much as the algorithm.** With its default settings (`PPO("MlpPolicy", env)`, one pendulum), the same training ran for 171 s and ended worse than it started: −1 178.3 instead of −980.2. The settings above, close to the ones that RL Zoo (the collection of tuned settings of Stable-Baselines3) gives for this pendulum, made the difference. Brax showed the same thing below.
- **A small network learns faster on the CPU.** Stable-Baselines3 warns when PPO runs on the GPU with a small network: each step handles too little data to keep the GPU busy, and moving it there costs more than it saves. Here, the environments run on the CPU anyway, a few at a time; this is the opposite of MJX, where thousands of environments make the GPU worth it.

**Brax**, made by Google, is its equivalent on the JAX side: PPO, SAC and other algorithms written in JAX, which train directly on MJX environments, thousands at a time, with the whole learning loop on the GPU. **MuJoCo Playground**, from Google DeepMind, gathers ready-made MJX environments for it, from a pendulum to swing up to walking robots and robot hands.

```python
import jax
import jax.numpy as jnp
import numpy as np


# Brax 0.14.2 still calls jax.device_put_replicated, which JAX 0.12 removed.
# This stand-in rebuilds it from jax.device_put, as JAX's error message advises:
# one copy of the training state per GPU, stacked along a first axis.
def device_put_replicated(tree, devices):
    mesh = jax.sharding.Mesh(np.array(devices), ("devices",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("devices"))
    stacked = jax.tree.map(lambda leaf: jnp.stack([leaf] * len(devices)), tree)
    return jax.device_put(stacked, sharding)


jax.device_put_replicated = device_put_replicated   # must come before importing Brax

from brax.training.agents.ppo import train as ppo
from mujoco_playground import registry, wrapper
from mujoco_playground.config import dm_control_suite_params

env = registry.load("PendulumSwingup")                    # an MJX pendulum with a motor
settings = dict(dm_control_suite_params.brax_ppo_config("PendulumSwingup"))  # recommended
make_policy, parameters, metrics = ppo.train(
    environment=env,
    wrap_env_fn=wrapper.wrap_for_brax_training,
    seed=0,
    **settings,                                           # 2 048 pendulums learning at once
)
```

The first try of this example, without the first block, **failed**: Brax 0.14.2 calls a function that JAX 0.12.0.1, the version of this tutorial, no longer has (`jax.device_put_replicated`). JAX moves fast, and libraries built on it sometimes lag behind; it is one more reason why each lesson pins its exact versions. The stand-in function above repairs it without changing Brax.

With it, the example runs on the Jetson (Brax 0.14.2, MuJoCo Playground 0.2.0). In this task, the pendulum starts at a random angle and earns a reward of 1 for each step spent within 8° of upright, 0 otherwise: at most 1 000 over an episode of 1 000 steps. With the recommended settings, 2 048 pendulums learned together for 88 million steps in 414 s, about 7 minutes:

| Steps of training | Time | Mean reward per episode |
|---:|---:|---:|
| 0 | 11 s | 0.9 |
| 29 491 200 | 162 s | 54.6 |
| 58 982 400 | 287 s | 54.2 |
| 88 473 600 | 413 s | 108.9 |

The reward rises from 0.9 to 108.9, with a large spread between episodes (standard deviation 310.8): the network has started to find how to swing the pendulum up, but is far from holding it upright every time. A few lines were enough to get there, which is the strength of a ready-made library; why it works is what lesson 01 explains.

[Stable-Baselines3 documentation](https://stable-baselines3.readthedocs.io/en/master/) · [Brax](https://github.com/google/brax) · [MuJoCo Playground](https://playground.mujoco.org/)

#### The two families side by side

| Role | PyTorch family | JAX family |
|---|---|---|
| Arrays and derivatives on the GPU | PyTorch | JAX |
| Building a neural network | `torch.nn` | Flax |
| Optimizers (Adam…) | `torch.optim` | Optax |
| Ready-made reinforcement learning (PPO…) | Stable-Baselines3 | Brax |
| Environments | Gymnasium (MuJoCo on the CPU) | MuJoCo Playground (MJX on the GPU) |
| Physics engine | MuJoCo | MJX (MuJoCo in JAX) |

So JAX does not force you to write everything by hand: each tool of the PyTorch family has its JAX counterpart.

#### Can the two be mixed?

It is tempting to take the best of both: MJX for the fast simulation, PyTorch or Stable-Baselines3 for the network and the learning. Two things get in the way.

**The network and its learning must stay together.** Learning needs the derivatives of the network, and JAX and PyTorch each have their own way of computing them: JAX cannot differentiate a PyTorch network, and PyTorch cannot differentiate a JAX function. So "the network in PyTorch, trained with JAX" is not possible. What is possible is the simulation in MJX, and the network with its learning in PyTorch.

**That mix breaks the compiled loop.** Reinforcement learning repeats one loop millions of times: the simulation gives what the robot's sensors measure, the network chooses an action, the simulation moves one step, and so on. When everything is JAX, this whole loop is compiled by `jit` into one GPU program: Python starts it once, and the GPU runs thousands of steps for thousands of robots without coming back to Python. This is what the scripts 04 and 05 of this lesson do. With PyTorch in the middle, each step has to leave the compiled JAX program to call PyTorch, then come back: the GPU receives many small tasks from Python instead of one large one, and waits between them.

Moving the data itself is not the problem: JAX and PyTorch can share an array on the GPU without copying it, through a common format called DLPack (checked on the Jetson: an array created by JAX is read by PyTorch on `cuda:0`, and back). The cost is the loss of the single compiled loop. Some projects accept it and work this way; it is slower, by a factor that depends on the robot and on the number of environments.

Three realistic ways to train a robot with MuJoCo:

| Option | Simulation | Network and learning | Speed | Ease |
|---|---|---|---|---|
| All JAX | MJX, on the GPU | Brax, or Flax + Optax, or written by hand | Highest: one compiled loop | Medium: the JAX style must be learned |
| Mixed | MJX, on the GPU | PyTorch, data shared through DLPack | Good, but the loop is no longer compiled as a whole | Harder: two GPU libraries side by side |
| Classic | MuJoCo on the CPU, through Gymnasium | Stable-Baselines3 | Far fewer environments in parallel | Easiest, and the most documented online |

#### Why the rest of the tutorial uses JAX and MuJoCo

The tutorial follows the "all JAX" way, for four reasons:

1. **Speed on the GPU.** With MJX and JAX, physics and learning form one compiled loop. Lesson 02 trains a walking robot with thousands of copies in parallel; the "classic" way would take far longer, the "mixed" way would lose part of the gain.
2. **One library, one way of thinking.** The arrays, the derivatives, the simulation and the network all speak JAX. There is no conversion to learn, and the same tools, `jit`, `vmap` and `grad`, explain everything.
3. **Understanding before using.** Lessons 01 and 02 write PPO, the network and Adam by hand, in a few hundred lines of JAX. Stable-Baselines3 or Brax hide exactly what a first course should show. Once each piece is understood, a ready-made library becomes a tool you know from the inside.
4. **MJX is part of MuJoCo.** It comes from the same team, computes the same physics (checked above: one millionth of a radian apart) and draws with MuJoCo.

The price is honest to state: the JAX style (functions without side effects, arrays never modified) takes some getting used to, there are fewer tutorials online than for PyTorch, and the JAX ecosystem changes fast, as the Brax example above shows. PyTorch and Stable-Baselines3 remain excellent tools: for a robot simulated on the CPU, or to compare with a well-tested reference, they are often the simplest choice.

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

### JAX: `jit` and `vmap`

JAX looks like NumPy: `jnp.cos`, `jnp.linspace`, arrays. Its strength is in two functions that transform other functions. [`03_jax_basics.py`](03_jax_basics.py) shows them on a tiny example, the height of the ball above its lowest point:

```python
def swing_height(angle, length=0.5):
    return length * (1 - jnp.cos(angle))
```

**`jit`** (just-in-time compilation) turns the function into fast code for the GPU. The first call pays for the compilation; the next calls reuse it:

```
JAX runs on: cuda:0
jit, first call (compiles): 0.0873 m in 1030.9 ms
jit, second call (reuses): 0.0873 m in 0.6 ms
```

About 1 second the first time, then 0.6 ms. In a training loop that runs millions of times, only the second number matters.

**`vmap`** (vectorizing map) turns a function written for one value into a function for a whole batch, computed in parallel. You write the code for one pendulum; `vmap` runs it for all of them:

```
vmap on 5 angles at once:
  angle 0.00 rad -> height 0.0000 m
  angle 0.25 rad -> height 0.0155 m
  angle 0.50 rad -> height 0.0612 m
  angle 0.75 rad -> height 0.1342 m
  angle 1.00 rad -> height 0.2298 m
```

### MJX: the same pendulum on the GPU

MJX provides MuJoCo's functions written in JAX: `mjx.put_model` copies the model to the GPU, `mjx.make_data` creates the state there, and `mjx.step` advances it by one step. Because they are JAX functions, `jit` and `vmap` apply to them. [`04_mjx_one_pendulum.py`](04_mjx_one_pendulum.py) simulates the same 5 s with MJX and compares the two:

```
MJX simulation of 2500 steps: 3.6 s (compilation included)
Largest difference between MuJoCo (CPU) and MJX (GPU): 1.1e-06 rad
```

Depending on your installation, two lines `Failed to import warp: No module named 'warp'` and `Failed to import mujoco_warp: …` may appear first. They are harmless: MJX looks for an optional GPU backend, MuJoCo Warp, which this tutorial does not use.

![Angle of the pendulum over 5 seconds, between +0.6 and -0.6 rad: four swings whose size slowly decreases. The MuJoCo curve, on the CPU, and the MJX curve, on the GPU, lie exactly on top of each other.](results/angle_mujoco_vs_mjx.png)

The largest difference over 2 500 steps is about one millionth of a radian: the same physics. Note the 3.6 s: for a single pendulum, MJX is much slower than MuJoCo on the CPU, which runs the whole script `02` in a fraction of a second, because most of the time goes into compiling. MJX is not made for one pendulum. It is made for this:

### Thousands of pendulums at once

With `vmap`, the step of one pendulum becomes the step of a whole batch. [`05_mjx_many_pendulums.py`](05_mjx_many_pendulums.py) starts each pendulum at its own angle, between 0.2 and 1.0 rad, simulates them all for 5 s, and measures the time:

| Pendulums | First call (compile + run) | Next call (run only) | Steps per second |
|---:|---:|---:|---:|
| 1 | 1.69 s | 0.18 s | 14 170 |
| 64 | 1.58 s | 0.15 s | 1 077 360 |
| 1 024 | 1.96 s | 0.22 s | 11 448 401 |
| 4 096 | 2.12 s | 0.35 s | 29 079 020 |
| 16 384 | 2.72 s | 1.07 s | 38 273 642 |

Going from 1 to 1 024 pendulums barely changes the time: the GPU has thousands of small cores, and one pendulum leaves almost all of them idle. At 16 384 pendulums, the Jetson simulates about 38 million steps per second. This is why the next lessons train on thousands of robots in parallel: a learning algorithm needs a huge number of attempts.

### Images without a screen

To see the pendulum, MuJoCo can draw the scene into an image, in memory, with `mujoco.Renderer`. On a Jetson used over SSH there is no screen; **EGL** lets the GPU draw anyway. It is chosen with the variable `MUJOCO_GL`, before `mujoco` is imported. From [`06_render_gif.py`](06_render_gif.py):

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

The images come from native MuJoCo: the simulation runs on the CPU, the drawing on the GPU through EGL. MJX itself does not draw. The lessons always work this way: learn with MJX, look with MuJoCo.

## The robot

The pendulum of [`pendulum.xml`](pendulum.xml):

| Part | Shape | Size | Mass |
|---|---|---|---|
| Bar | capsule (a cylinder with round ends) | 0.5 m long, 2.5 cm radius, density 500 kg/m³ | 0.524 kg |
| Ball | sphere | 7 cm radius, density 1000 kg/m³ | 1.437 kg |
| Pivot | hinge joint around `y`, 0.5 m above the origin | damping 0.02 | — |

Timestep 2 ms, gravity 9.81 m/s², no motor. The camera `side` looks at the pendulum from the side; the floor is only drawn (it touches nothing).

## Results

Every result of this lesson comes from one run on 2026-12-15, on an NVIDIA Jetson AGX Thor (JetPack 7.2.2, CUDA 13.2), in a new virtual environment with exactly the versions of [`requirements-jetson.txt`](requirements-jetson.txt): JAX 0.12.0.1, MuJoCo and MJX 3.17.0. Nothing in this lesson is random, so there is no seed: running the scripts again gives the same angles and periods; the times can vary by a few percent.

| Result | Value |
|---|---|
| Period, simulation versus computation by hand (start at 0.6 rad) | 1.417 s versus 1.418 s: 0.1 % apart |
| Largest difference MuJoCo (CPU) versus MJX (GPU), 2 500 steps | 1.1 × 10⁻⁶ rad |
| `jit`: first call, then second call | 1 030.9 ms, then 0.6 ms |
| MJX, 16 384 pendulums × 2 500 steps | 1.07 s after compilation: about 38 million steps per second |
| GIF, 125 images of 320 × 240, without a screen | 271 KB |

In words: MuJoCo's simulation of the pendulum matches the theory; MJX gives the same result as MuJoCo; and the GPU only pays off with many pendulums at once, where it simulates tens of millions of steps per second.

To get these results again, from the root of the repository, with your virtual environment activated:

```bash
pip install -r lessons/00-mujoco-jax-basics/requirements-jetson.txt
python lessons/00-mujoco-jax-basics/01_model.py      # then 02_ ... 06_ in order
```

The six scripts together take less than a minute on the Jetson; the files of [`results/`](results/) are written again. Its tests:

```bash
cd lessons/00-mujoco-jax-basics
python -m pytest              # quick tests: model, period versus theory, error messages
python -m pytest -m heavy     # MJX on the GPU versus MuJoCo, batch of pendulums
```

## Going further

**Explore the pendulum yourself.** Everything in this lesson can be changed in a few lines. Starting the pendulum almost upside down (3 rad) in `02_simulate_cpu.py` shows the limit of the period formula, which is made for moderate swings. Setting `damping="0"` in `pendulum.xml` removes the friction: the swings no longer get smaller, and any slow drift that remains comes from the simulation itself, which advances in steps of 2 ms instead of continuously. Raising the number of pendulums in `05_mjx_many_pendulums.py` shows where the GPU is full: beyond that point, the time grows with the batch.

**Build other models.** The MJCF format describes far more than a pendulum: several bodies chained together, motors, contacts with a floor. A double pendulum (a second bar hanging from the ball) is a good next exercise: its motion becomes chaotic, two starts a hair apart end up completely different. The [MuJoCo documentation](https://mujoco.readthedocs.io/en/stable/overview.html) describes every element of the format, and *MuJoCo Menagerie* gathers models of real robots, from robot arms to humanoids.

**Make the pendulum act.** So far the pendulum only falls and swings; it decides nothing. In **lesson 01**, it gets a motor at its pivot, and the question becomes: what torque should the motor apply, at each instant, to reach a goal? Nobody writes that rule by hand: a small neural network learns it by trial and error, rewarded when it gets closer to the goal. This is **reinforcement learning**. Lesson 01 explains its ideas (agent, observation, action, reward, policy) and writes the PPO algorithm in JAX, using everything seen here: MJX to simulate thousands of pendulums at once, `jit` and `vmap` to make it fast, and `grad`, the third JAX tool, to make the network learn.
