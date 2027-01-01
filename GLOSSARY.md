# Glossary

The technical terms of the tutorial, for a reader who is new to them. Each lesson defines a term where it first uses it, then adds it here. The tutorial is tested on an NVIDIA Jetson; terms specific to it are marked *(Jetson only)*. Terms are sorted alphabetically; link to a term with its anchor; from a lesson, for example: `[jit](../../GLOSSARY.md#jit)`.

Format of an entry (checked by `tests/test_lessons_structure.py`): a `### Term` heading, a definition of one or two sentences, then a line `First used in: …`.

### Action

The answer of the agent at one moment, given to the environment: for the motorized pendulum of lesson 01, one number, the order given to the motor.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Actor

In an actor-critic algorithm such as PPO, the neural network that acts: from an observation, it gives the action to take, with some noise during the training. It is the policy.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Adam

The most common optimizer: it changes each parameter of a neural network in the direction that reduces the error, with a step size adapted to each parameter.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Advantage

How much better the result of an action was than what the critic expected. A positive advantage makes the action more likely, a negative one less likely.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Agent

In reinforcement learning, the one that learns and decides: the program that drives the robot.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Autograd

PyTorch's automatic computation of derivatives: it records the operations done on tensors, then computes how the result changes with each number. Learning uses it to know in which direction to change each parameter of a neural network.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Batch

A group of many inputs processed together, for example the start angles of 4 096 pendulums. On a GPU, up to a point, a batch takes barely longer than a single input: in lesson 00, 1 024 pendulums take about as long as one.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Biped

A robot with two legs. The biped of lesson 02 lives in a plane: a torso and two legs with six motors, which can fall forward or backward but not sideways.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### Body

In MuJoCo, a rigid part of a robot, such as the bar or the ball of the pendulum. Bodies are nested: a body attached to another one moves with it.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Brax

A JAX library of ready-made reinforcement learning algorithms (PPO, SAC…), made by Google, which trains on MJX environments on the GPU. The JAX counterpart of Stable-Baselines3.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Collection

In PPO, the first step of each round of learning: every robot plays a fixed number of actions with the current policy, with noise, and what happened (observations, actions, rewards) is kept to learn from. In lesson 01, 1 024 pendulums play 64 actions each, 65 536 actions in all.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Critic

In an actor-critic algorithm such as PPO, the neural network that judges: from an observation, it predicts the value, the points still to come. It does not act.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### CUDA

NVIDIA's platform for running general computations on its GPUs. PyTorch and Warp use it to run their computations on the GPU. On a Jetson it comes with JetPack; on a PC, with the NVIDIA driver and the CUDA libraries installed with PyTorch.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### CUDA graph

A recording of a sequence of GPU programs (kernels), replayed later with a single command. It removes the cost of sending the kernels one by one from Python: in lesson 00, it makes MuJoCo Warp up to 17 times faster.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### CUDA stream

A queue in which the GPU receives its work, done in order. PyTorch and Warp share one dedicated stream in this tutorial: sharing keeps their work in order, and a dedicated one is needed because PyTorch's default stream (the GPU's null stream) cannot record a CUDA graph.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Degree of freedom

One number needed to describe the position of a robot. A pendulum has one (its angle); the 2D biped has nine.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Discount factor

A number below 1, written γ (gamma), by which each later reward is multiplied once more in the return: a reward far in the future counts less than a reward now.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### EGL

An interface that lets a program draw with the GPU without any window or screen. MuJoCo uses it to render images of a simulation, also over SSH.

First used in: [`INSTALL.md`](INSTALL.md), section 6

### Entropy

A measure of how much randomness is left in the actions of a policy. Some algorithms give a bonus for it, to keep the agent exploring.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Environment

In reinforcement learning, everything but the agent: the simulated robot and the rules of the exercise, which give the observations and the rewards.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Episode

One attempt of the agent, from a start to its end: for the pendulum of lesson 01, 10 seconds, or 500 actions.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Flax

A JAX library, made by Google, to build neural networks from layers. The JAX counterpart of PyTorch's `torch.nn`.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### GAE

Generalized Advantage Estimation: a way of computing the advantage that adds the surprises of the following steps, each counting less, with a number λ (lambda) that chooses how far the real rewards are followed before trusting the critic.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Gait

A way of moving the legs: walking (one foot always on the ground), running (both feet leave the ground between steps), hopping, limping. Lesson 02 gets several gaits from the same robot.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### Gait clock

A rhythm given in advance to a reward, which says when each foot should be in the air and when on the ground; the robot is also told the time of the clock. Lesson 02 uses none: its robot chooses its own rhythm.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### Geom

In MuJoCo, a shape attached to a body (capsule, sphere, box…). It gives the body its look, its collisions and, through its density, its mass.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### GPU

Graphics Processing Unit: a processor with thousands of small cores that run the same operation on many values at once. It is what makes thousands of simulations in parallel possible.

First used in: [`README.md`](README.md)

### grad

In JAX, `jax.grad` turns a function into the function that computes its derivative. Learning uses it to know in which direction to change each number of a neural network.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Gradient

For each parameter of a neural network, how the loss changes when this parameter changes a little. Autograd computes the gradients; the optimizer uses them.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Gymnasium

A Python library that defines a standard interface for reinforcement learning environments (an action in, an observation and a reward out), with classic examples such as a pendulum to swing up.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Integrator

The method that computes each step of a simulation from the one before. MuJoCo offers several; `implicitfast` stays stable with the friction of the joints.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### JAX

A Python library for numerical computing, similar to NumPy, that can compile computations and run them on the GPU. MJX is written with it; lesson 00 presents it as the alternative to PyTorch.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### JetPack

*(Jetson only)* NVIDIA's software package for Jetson boards: the operating system, the GPU driver and CUDA. Its version decides which CUDA version is available. A PC has no JetPack: it uses the NVIDIA driver instead.

First used in: [`INSTALL.md`](INSTALL.md)

### jit

Short for "just-in-time compilation". In JAX, `jax.jit` turns a Python function into fast code for the GPU the first time it is called; later calls reuse that compiled code.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Joint

In MuJoCo, how a body can move relative to its parent. A hinge joint is a rotation around one axis, like the pivot of the pendulum.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Kernel

A program that runs on the GPU, on many values at once. One step of MuJoCo Warp launches many small kernels, one for each stage of the physics.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### KL divergence

Kullback-Leibler divergence: a measure of how different two ways of choosing at random are, 0 if they are the same. Lesson 01 uses it to stop the policy from moving too far in one update.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Learning rate

The size of each change of the parameters made by the optimizer: too small, learning is slow; too large, it becomes unstable. Lesson 01 uses 0.0003 with Adam.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Loss

One number, computed from the outputs of a neural network, that is lower when the network does better. Learning makes it smaller.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Mirror gap

In lesson 02, the gap between the answer of the actor to a situation and the mirror of its answer to the mirrored situation, in widths of the noise: 0 when the two legs act alike.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### Mirror loss

A loss added to PPO that makes the policy answer the mirror of a situation (the two legs swapped) with the mirror of its answer, so that the two legs act alike (Yu, Turk and Liu, 2018).

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### MJCF

The XML file format in which MuJoCo models are written: bodies, joints, geoms, motors and simulation options.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### MjData

The state of a MuJoCo simulation: everything that changes at each step, such as the time, the joint positions (`qpos`) and speeds (`qvel`).

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### mjlab

A framework that builds robot learning tasks on MuJoCo Warp, with RSL-RL for the learning. The tutorial may use it after lesson 03.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### MjModel

A MuJoCo model loaded in memory: everything that does not change during a simulation, such as masses, sizes and the timestep.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### MJX

MuJoCo rewritten in JAX, for many copies of a model at once on the GPU. Lesson 00 presents it as the alternative to MuJoCo Warp: faster on very small models, slower on robots with contacts.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Moment of inertia

How hard a body is to turn around an axis: it grows with the mass and, even more, with its distance from the axis.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### MuJoCo

A physics engine, the program that computes how bodies, joints and motors of a robot move over time. "MuJoCo" stands for Multi-Joint dynamics with Contact.

First used in: [`README.md`](README.md)

### MuJoCo Playground

A collection of ready-made training environments from Google DeepMind (pendulums, walking robots, robot hands). Up to version 0.2, written in JAX for MJX and trained with Brax; from version 1.0, written in PyTorch on MuJoCo Warp and trained with RSL-RL.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### MuJoCo Warp

MuJoCo rewritten for NVIDIA GPUs by Google DeepMind and NVIDIA, with Warp: the same physics, from the same model files, for thousands of copies of a robot at once. The tutorial's physics engine on the GPU.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Multilayer perceptron

MLP: a neural network made of layers where each neuron receives every number of the layer before, such as `nn.Linear` layers separated by `tanh`. The simplest kind of neural network.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Neural network

A function made of many adjustable numbers, organized in layers, that turns inputs (what the robot's sensors measure) into outputs (motor commands). Learning means adjusting those numbers.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Observation

Everything a robot's sensors measure at a given instant, gathered into a list of numbers: it is the input of the neural network that controls the robot.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Off-policy

Said of a reinforcement learning algorithm that keeps past actions in a memory, the replay buffer, and learns from them again even after its policy has changed. SAC is one.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Offscreen rendering

Drawing an image of a simulation in memory instead of in a window on screen. The lessons use it to produce their images and GIFs.

First used in: [`INSTALL.md`](INSTALL.md), section 5

### On-policy

Said of a reinforcement learning algorithm that learns only from the actions of its current policy, then throws them away. PPO is one.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Optax

A JAX library of optimizers (Adam and others), made by Google. The JAX counterpart of PyTorch's `torch.optim`.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Optimizer

The part of learning that changes the parameters of a neural network, a small step at a time, in the direction given by the derivatives of the error.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Period

The time a pendulum takes for one full swing, there and back. It can be computed by hand, which makes it a good check of a simulation.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Policy

The way an agent acts: for each observation, which action. In lessons 01 and 02, a neural network, the actor.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### PPO

Proximal Policy Optimization, a widely used reinforcement learning algorithm: an on-policy actor-critic, whose clipped loss keeps each update small. Lesson 01 writes it by hand in PyTorch and explains it; lesson 02 uses it on a biped.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Preset

A small file that keeps the settings of a training together, so that one name trains a behaviour: in lesson 02, `python biped.py train --preset walk`.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### PyTorch

The most widely used Python library for neural networks, made by Meta: tensors on the GPU, automatic derivatives, layers and optimizers. The tutorial computes and learns with it.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### qpos

In MuJoCo, the array of joint positions in `MjData`. For the pendulum, `qpos[0]` is its angle in radians.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Ratio

In PPO, for one action of a collection: how likely the policy is to choose it now, divided by how likely it was when it was taken. It is 1 if nothing changed, 1.2 if the action has become 20 % more likely; the clipped loss of PPO stops rewarding changes that take it too far from 1.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Reinforcement learning

A way of learning by trial and error: an agent acts, receives a reward, and gradually learns which actions bring the most reward. Lessons 01 and 02 are about it.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Replay buffer

The memory of an off-policy algorithm: it keeps past actions, with their observations and rewards, to learn from them again and again. SAC keeps up to a million of them.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Return

The sum of the rewards from a moment to the end of the episode, each one multiplied once more by the discount factor. The agent tries to make it as large as possible.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Reward

A number the environment gives after each action, to say how good the moment is: for the pendulum of lesson 01, the height of the ball.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Reward hacking

When a trained agent finds a way to get the points of its reward without doing what the person who wrote it meant, such as trotting on the spot when steps are paid.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### Reward term

One part of a reward made of several: each term gives points, or takes some away, for one thing, and has its own settings. The reward of the biped of lesson 02 is a sum of terms.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### RSL-RL

A compact PPO library in PyTorch, from ETH Zurich, made for thousands of environments on the GPU. It comes in lesson 03, after PPO has been written by hand.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### SAC

Soft Actor-Critic: an off-policy actor-critic algorithm, made for continuous actions, that asks its actor to stay as random as possible while it wins points (Haarnoja et al. 2018).

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Seed

The number that fixes the random draws of a program, such as the first weights, the starts and the noise of a training. On the GPU, two trainings of the biped of lesson 02 with the same seed still differ.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Sensor

A device that measures something on a robot: the angle or speed of a joint, a force, the tilt of the body (inertial unit), or an image (camera). In simulation, MuJoCo computes what each sensor would measure.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Slide joint

In MuJoCo, a joint that lets a body move along one axis, without turning. Two slide joints let the pelvis of the biped of lesson 02 move forward and back, up and down.

First used in: [lesson 02](lessons/02-biped-walking/README.md)

### Stable-Baselines3

A Python library of ready-made reinforcement learning algorithms, built on PyTorch. The tutorial does not use it in lessons 00 to 02.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Tensor

PyTorch's array of numbers, which can live in the GPU's memory; an operation on a tensor applies to all its elements at once.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Timestep

The duration of one simulation step: 2 ms for the pendulum. A smaller timestep is more accurate but slower.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Update

In PPO, the step that learns from a collection: the collection is used several times, cut into batches, and each batch gives one small change of the weights of the actor and of the critic. In lesson 01, one update uses 65 536 actions 5 times, in batches of 8 192.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Value

The return to expect on average from an observation, with the current policy. The critic learns to predict it.

First used in: [lesson 01](lessons/01-reinforcement-learning-pendulum/README.md)

### Virtual environment

A private folder of Python packages for one project. It keeps the project's exact versions apart from the rest of the system, and can be deleted without breaking anything.

First used in: [`INSTALL.md`](INSTALL.md), section 3

### vmap

Short for "vectorizing map". In JAX, `jax.vmap` turns a function written for one example into a function that handles a whole batch at once, in parallel.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Warp

An NVIDIA library to write GPU programs (kernels) in Python. MuJoCo Warp is written with it; its arrays can be shared with PyTorch without copy.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### World

In MuJoCo Warp, one copy of the simulated scene in a batch: 1 024 worlds are 1 024 pendulums simulated at once, each in its own state.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)

### Zero copy

Sharing the same data in memory between two libraries instead of copying it. In this tutorial, PyTorch reads and writes the state of MuJoCo Warp directly in the GPU's memory.

First used in: [lesson 00](lessons/00-mujoco-warp-pytorch-basics/README.md)
