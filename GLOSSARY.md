# Glossary

The technical terms of the tutorial, for a reader who is new to them. Each lesson defines a term where it first uses it, then adds it here. The tutorial is tested on an NVIDIA Jetson; terms specific to it are marked *(Jetson only)*. Terms are sorted alphabetically; link to a term with its anchor; from a lesson, for example: `[jit](../../GLOSSARY.md#jit)`.

Format of an entry (checked by `tests/test_lessons_structure.py`): a `### Term` heading, a definition of one or two sentences, then a line `First used in: …`.

### Adam

The most common optimizer: it changes each parameter of a neural network in the direction that reduces the error, with a step size adapted to each parameter.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Batch

A group of many inputs processed together, for example the start angles of 4 096 pendulums. On a GPU, up to a point, a batch takes barely longer than a single input: in lesson 00, 1 024 pendulums take about as long as one.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Body

In MuJoCo, a rigid part of a robot, such as the bar or the ball of the pendulum. Bodies are nested: a body attached to another one moves with it.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Brax

A JAX library of ready-made reinforcement learning algorithms (PPO, SAC…), made by Google, which trains on MJX environments on the GPU. The JAX counterpart of Stable-Baselines3.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### CUDA

NVIDIA's platform for running general computations on its GPUs. JAX uses it, through a plugin, to run its computations on the GPU. On a Jetson it comes with JetPack; on a PC, with the NVIDIA driver and the CUDA libraries installed by JAX.

First used in: [`INSTALL.md`](INSTALL.md)

### Degree of freedom

One number needed to describe the position of a robot. A pendulum has one (its angle); the 2D biped has nine.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### DLPack

A common format to share an array between libraries without copying it, for example between JAX and PyTorch on the GPU.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### EGL

An interface that lets a program draw with the GPU without any window or screen. MuJoCo uses it to render images of a simulation, also over SSH.

First used in: [`README.md`](README.md), step 2

### Flax

A JAX library, made by Google, to build neural networks from layers. The JAX counterpart of PyTorch's `torch.nn`.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Geom

In MuJoCo, a shape attached to a body (capsule, sphere, box…). It gives the body its look, its collisions and, through its density, its mass.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### GPU

Graphics Processing Unit: a processor with thousands of small cores that run the same operation on many values at once. It is what makes thousands of simulations in parallel possible.

First used in: [`README.md`](README.md)

### grad

In JAX, `jax.grad` turns a function into the function that computes its derivative. Learning uses it to know in which direction to change each number of a neural network.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Gymnasium

A Python library that defines a standard interface for reinforcement learning environments (an action in, an observation and a reward out), with classic examples such as a pendulum to swing up.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### JAX

A Python library for numerical computing, similar to NumPy, that can compile computations and run them on the GPU. MJX and the learning code of the tutorial are written with it.

First used in: [`README.md`](README.md)

### JetPack

*(Jetson only)* NVIDIA's software package for Jetson boards: the operating system, the GPU driver and CUDA. Its version decides which CUDA version is available. A PC has no JetPack: it uses the NVIDIA driver instead.

First used in: [`INSTALL.md`](INSTALL.md)

### jit

Short for "just-in-time compilation". In JAX, `jax.jit` turns a Python function into fast code for the GPU the first time it is called; later calls reuse that compiled code.

First used in: [`README.md`](README.md), step 2

### Joint

In MuJoCo, how a body can move relative to its parent. A hinge joint is a rotation around one axis, like the pivot of the pendulum.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### MJCF

The XML file format in which MuJoCo models are written: bodies, joints, geoms, motors and simulation options.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### MjData

The state of a MuJoCo simulation: everything that changes at each step, such as the time, the joint positions (`qpos`) and speeds (`qvel`).

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### MjModel

A MuJoCo model loaded in memory: everything that does not change during a simulation, such as masses, sizes and the timestep.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### MJX

MuJoCo rewritten in JAX. It runs the same physics as MuJoCo, but on the GPU and for many copies of a model at once.

First used in: [`README.md`](README.md)

### Moment of inertia

How hard a body is to turn around an axis: it grows with the mass and, even more, with its distance from the axis.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### MuJoCo

A physics engine, the program that computes how bodies, joints and motors of a robot move over time. "MuJoCo" stands for Multi-Joint dynamics with Contact.

First used in: [`README.md`](README.md)

### MuJoCo Playground

A collection of ready-made MJX environments from Google DeepMind (pendulums, walking robots, robot hands), made to be trained with Brax.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Neural network

A function made of many adjustable numbers, organized in layers, that turns inputs (what the robot's sensors measure) into outputs (motor commands). Learning means adjusting those numbers.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Observation

Everything a robot's sensors measure at a given instant, gathered into a list of numbers: it is the input of the neural network that controls the robot.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Offscreen rendering

Drawing an image of a simulation in memory instead of in a window on screen. The lessons use it to produce their images and GIFs.

First used in: [`README.md`](README.md), step 2

### Optax

A JAX library of optimizers (Adam and others), made by Google. The JAX counterpart of PyTorch's `torch.optim`.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Optimizer

The part of learning that changes the parameters of a neural network, a small step at a time, in the direction given by the derivatives of the error.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Period

The time a pendulum takes for one full swing, there and back. It can be computed by hand, which makes it a good check of a simulation.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### PPO

Proximal Policy Optimization, a widely used reinforcement learning algorithm. Lessons 01 and 02 write it by hand in JAX.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### PyTorch

The most widely used Python library for neural networks. The tutorial does not use it in lessons 00 to 02.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### qpos

In MuJoCo, the array of joint positions in `MjData`. For the pendulum, `qpos[0]` is its angle in radians.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Reinforcement learning

A way of learning by trial and error: an agent acts, receives a reward, and gradually learns which actions bring the most reward. Lessons 01 and 02 are about it.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Sensor

A device that measures something on a robot: the angle or speed of a joint, a force, the tilt of the body (inertial unit), or an image (camera). In simulation, MuJoCo computes what each sensor would measure.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Stable-Baselines3

A Python library of ready-made reinforcement learning algorithms, built on PyTorch. The tutorial does not use it in lessons 00 to 02.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Timestep

The duration of one simulation step: 2 ms for the pendulum. A smaller timestep is more accurate but slower.

First used in: [lesson 00](lessons/00-mujoco-jax-basics/README.md)

### Virtual environment

A private folder of Python packages for one project. It keeps the project's exact versions apart from the rest of the system, and can be deleted without breaking anything.

First used in: [`README.md`](README.md)

### vmap

Short for "vectorizing map". In JAX, `jax.vmap` turns a function written for one example into a function that handles a whole batch at once, in parallel.

First used in: [`README.md`](README.md), step 2
