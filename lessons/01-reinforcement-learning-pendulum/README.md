# Lesson 01 — Introduction to reinforcement learning, on a motorized pendulum

## Goal

Understand how a robot learns by trial and error. Here the robot is a pendulum with a motor. It hangs down at the start, and must swing up and stay upright. Nobody tells it how: it tries, receives a score, and improves.

By the end of this lesson, you will know:

- the words of reinforcement learning, on a real example: agent, environment, observation, action, reward, episode, policy;
- how a neural network learns with PyTorch: a loss, its gradients computed by autograd, an optimizer that changes the weights;
- how PPO, the learning algorithm of this lesson and of the next one, turns trials into a better policy: an actor and a critic, the return, the value, the advantage, the clipped loss;
- why PPO is the usual algorithm for walking robots, and how it differs from off-policy algorithms such as SAC;
- why the network is a simple multilayer perceptron, and when a robot needs another kind;
- how to train the pendulum yourself, in less than two minutes on the Jetson, and how to measure the result.

**Before you start**: [lesson 00](../00-mujoco-warp-pytorch-basics/README.md), for MuJoCo, MuJoCo Warp and PyTorch tensors. No knowledge of machine learning is needed. Each idea is first said in words, then written as one formula, then shown in the code of this folder.

## Setup

**The same environment as lessons 00 and 02**: the same packages, at the same versions, in `requirements-jetson.txt`. If you have already set it up for one of them, there is nothing to install: activate it and go on.

From the root of the repository, once you have cloned the repository (the `git clone` and `cd` of step 3 of [`INSTALL.md`](../../INSTALL.md)):

```bash
# The first time only: a virtual environment, then PyTorch from its own index (INSTALL.md, steps 3 and 4)
python3 -m venv ~/venvs/humanoid
source ~/venvs/humanoid/bin/activate
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0

# The packages this lesson asks for, at their exact versions, then the check
pip install -r lessons/01-reinforcement-learning-pendulum/requirements-jetson.txt
python check_setup.py           # ends with "OK: … Your setup is ready."
```

In every new terminal, activate the environment again: `source ~/venvs/humanoid/bin/activate`. These versions were tested on an NVIDIA Jetson AGX Thor (JetPack 7, CUDA 13). Why PyTorch comes from its own index, what each package is for, and what to do when the check fails: [`INSTALL.md`](../../INSTALL.md).

## Concepts

### Learning by trial and error

In lesson 00, the pendulum had no motor: it swung, then slowly stopped. Here, a motor turns the pivot, and a program decides 50 times per second how strongly it pushes. Nobody writes the rule of this program. It finds it by itself, by trying again and again, and by keeping what worked: this is **reinforcement learning**.

Its words, on the pendulum:

- the **agent** is the one that learns and decides: here, the program that drives the motor;
- the **environment** is everything else: the simulated pendulum and the rules of the exercise;
- an **observation** is what the agent knows of the environment at one moment: here, three numbers that give the angle and the speed of the pendulum;
- an **action** is the agent's answer: here, one number, the order given to the motor;
- a **reward** is a number the environment gives after each action, to say how good the moment is: here, the height of the ball, 0 at the bottom and 1 at the top;
- an **episode** is one attempt, from a start to its end: here, 10 seconds, or 500 actions.

They follow each other in a loop, 500 times per episode:

```text
observation ──> agent ──> action ──> environment: 20 ms of physics ──> reward and new observation ──> agent ──> …
```

The agent does not try to get the best reward right now, but the most reward over the whole episode. On this pendulum, the difference is everything. The motor gives at most 2 N·m, while holding the pendulum horizontal would take 8.33 N·m: pushing towards the top all the time never gets there. The pendulum must swing back and forth first, going away from the top to come back higher. An action that lowers the reward now can be the one that makes the success, seconds later. Learning which ones are is the difficulty of reinforcement learning.

### The policy: a neural network that chooses

The **policy** is the agent's way of acting: for each observation, which action. Here, it is a small neural network called the **actor**: three numbers in, one number out, and between them two layers of 64 neurons with `tanh`, as in lesson 00:

```python
# From ppo.py:
def network(inputs: int, outputs: int) -> nn.Sequential:
...
    return nn.Sequential(
        nn.Linear(inputs, HIDDEN), nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
        nn.Linear(HIDDEN, outputs),
    )
```

This network holds 4 481 numbers, its weights, chosen at random at the start. Learning means finding the values of these numbers that make the pendulum swing up.

To find better actions, the agent must also try actions it would not choose. During the training, some noise is added to each action of the actor. The noise follows the bell curve (the normal distribution), centred on the action of the actor; its spread is learned with the rest. It starts at 0.61, and gets smaller as the agent becomes sure of what to do:

```python
# From ppo.py:
class Policy(nn.Module):
    """The actor, the critic, and the amount of noise in the actions."""

    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.actor = network(obs_dim, action_dim)
        self.critic = network(obs_dim, 1)
...
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
...
    def noisy_action(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """An action to try during the training, and the logarithm of its probability."""
        mean = self.actor(obs)
        action = mean + self.log_std.exp() * torch.randn_like(mean)
        return action, log_probability(action, mean, self.log_std)
```

`log_std` is the logarithm of the spread, so that `exp(log_std)`, the spread itself, is always positive: `exp(-0.5)` is 0.61. `noisy_action` also gives how likely the action was, as a logarithm: PPO needs it below. The critic is a second network, explained below. Once the training is over, the noise is left out: `best_action` gives the action of the actor alone, and it is what the window and the measures use.

### Why this kind of network

Layers of `nn.Linear` separated by `tanh` make a **multilayer perceptron**, or MLP: each neuron of a layer receives every number of the layer before. It is the simplest kind of neural network. Other kinds exist, each made for a kind of input:

| Kind | What it does | Made for |
|---|---|---|
| Multilayer perceptron (MLP) | every input to every neuron, layer after layer | a few numbers that say everything about the moment |
| Convolutional network | slides the same small filter along its input | an image, or the last observations one after the other in time (a TCN, *temporal convolutional network*) |
| Recurrent network (such as an LSTM) | keeps a memory from one step to the next | an agent that must remember what it saw before |
| Transformer | reads a whole history at once, and weighs each part of it | the same, with a long history |

The last three are useful when one observation does not tell everything. A real robot does not measure the friction of the ground, the mass it carries or the delays of its motors, but its recent history shows them. Radosavovic et al. 2024 compared the four kinds on Digit, a real humanoid robot, with the 16 last observations and actions as input: the transformer did best, and a robot driven by it walked outdoors for a week without falling. Even there, the first policy of their training, which received the whole state of the simulation, was an MLP.

The pendulum is the opposite case: its angle and its speed are its whole state. What happens next depends only on them and on the action, so a memory would bring nothing, and would make the training slower and more delicate. The MLP is the simplest network that is enough. It is also the network of the PPO paper for its MuJoCo tasks: two layers of 64 neurons with `tanh`, as here.

### How a network learns, in PyTorch

Lesson 00 showed it on one example; here it is at work. Three things are needed:

- a **loss**: one number, computed from the outputs of the network, that is lower when the network does better;
- **autograd**: `loss.backward()` computes, for each weight, how the loss changes when this weight changes a little. These numbers are the **gradients**;
- an **optimizer**: `optimizer.step()` changes each weight a little in the direction that lowers the loss. This lesson uses Adam, with a learning rate of 0.0003, the size of these small changes.

In `ppo.py`, these are three lines:

```python
# From ppo.py:
optimizer.zero_grad()  # forget the gradients of the previous batch
loss.backward()  # compute how each weight changes the loss
optimizer.step()  # change each weight a little, to lower the loss
```

The whole question is what to put in the loss. To learn to recognize a cat, the loss compares the answer of the network with the right answer. Here, nobody knows the right torque at each moment: there are only rewards, often received long after the action that earned them. Building a loss from the rewards is the work of the learning algorithm. This lesson uses PPO.

### PPO at a glance: an actor and a critic

**PPO** (*Proximal Policy Optimization*) is written by hand in [`ppo.py`](ppo.py). It is an **actor-critic** algorithm: it trains two neural networks side by side.

- The **actor** is the policy: from an observation, it gives the action to take, with some noise during the training.
- The **critic** does not act. From an observation, it predicts how many points are still to come from there. It serves to judge the actions of the actor: did this action lead to more or fewer points than the critic expected?

Why two networks: the rewards alone do not say whether an action was good. A reward of 0.3 is a good moment for a pendulum that was hanging, and a bad one for a pendulum that was upright. The critic gives the point of comparison, for every observation. The actor then learns from the comparison, not from the raw rewards.

PPO repeats the same three stages, here 305 times:

```text
1. collect   the actor plays, with noise:
             observation ──> actor ──> action ──> environment ──> reward
2. judge     the critic gives what it expected from each observation:
             advantage = what was obtained − what was expected
3. update    actor:  the actions with a positive advantage become more likely,
                     the others less likely, never too far at once
             critic: its predictions move towards the points really obtained
             then again from 1
```

1. **collect**: the 1 024 pendulums play 64 actions each, with noise, 65 536 actions in all. Nothing is learned here;
2. **judge**: the critic gives its values, then the advantages are computed;
3. **update**: the collection is used 5 times. Each time, it is mixed and cut into 8 batches of 8 192 actions, and each batch gives one small change of the weights, unless the policy has already moved too far.

```python
# From ppo.py:
for number in range(1, updates + 1):
    data, obs = collect(env, policy, obs, settings.steps_per_collection)
    numbers = update(policy, optimizer, data, settings, extra_loss)
```

`ppo.py` knows nothing about pendulums: it only needs an environment with `reset()` and `step(action)`. Lesson 02 uses its own copy of the same code to teach a biped to walk. The next parts explain each piece: the return, the value, the advantage, the loss of the actor, the limit on its changes.

### Why PPO

There are many reinforcement learning algorithms. This tutorial uses PPO for two reasons.

**It is the usual algorithm for legged robots trained in simulation.** Seo et al. 2025 call it "the de-facto standard algorithm" for this kind of work, and note that it is often the only algorithm of the most used learning libraries, among them RSL-RL and MuJoCo Playground (lesson 00), because it is easy to use with thousands of simulations in parallel. Two papers show what it does on walking robots:

- Heess et al. 2017, at DeepMind, trained with a distributed PPO, in MuJoCo, a planar walker, a quadruped and a humanoid with 28 degrees of freedom. With a reward that asks almost only for moving forward, on varied terrains, the bodies learned to run, jump, crouch and turn;
- Rudin et al. 2021 ran the simulation and PPO together on one GPU, with thousands of robots: the quadruped ANYmal learned to walk on flat ground in less than 4 minutes, and on uneven ground in 20 minutes, then walked on the real robot. This is the method of this tutorial: many robots simulated together on the GPU, as MuJoCo Warp does here.

Radosavovic et al. 2024 also trained their humanoid with PPO.

**It had to be tried on a simple problem first.** Lesson 02 teaches a biped to walk with the same PPO. Written by hand, it can hide a mistake, and a mistake is easy to find on a pendulum, much less on a biped. The pendulum checks that the algorithm works before the biped relies on it.

### On-policy and off-policy

PPO is an **on-policy** algorithm: it learns only from the actions of its current policy. After an update, the collection is thrown away, since its actions were chosen by a policy that no longer exists. Here, each of the 65 536 actions of a collection is used 5 times, then forgotten.

An **off-policy** algorithm keeps the past actions in a memory, the *replay buffer*, and learns from them again and again, even long after the policy that chose them has changed. Its critic judges an action in an observation, not only the observation, so that it can judge actions the current policy would not take. The best-known one for continuous actions is **SAC** (*Soft Actor-Critic*, Haarnoja et al. 2018): it is also an actor-critic, keeps up to a million past actions, and asks its actor to stay as random as possible while it wins points. On the MuJoCo benchmarks of its paper, up to the humanoid, SAC learned faster than PPO, counted in actions.

| | On-policy (PPO) | Off-policy (SAC) |
|---|---|---|
| Learns from | the actions of the current policy only | every past action, kept in memory |
| Each action is used | a few times, then thrown away | many times |
| Actions needed | many | far fewer |
| Difficulty | simple and stable | learning from old actions is harder to make stable |

When a simulation is slow, throwing actions away is expensive, and off-policy wins. With thousands of robots on a GPU, actions cost little: Seo et al. give this ease of use with parallel simulations as the main reason of the lead of PPO. The question is open again: Seo et al. 2025 trained the Unitree G1 and Booster T1 humanoids to walk in 15 minutes on one GPU with FastSAC and FastTD3, two off-policy algorithms tuned for thousands of parallel simulations, faster than PPO, and the policies walked on the real robots. Writing PPO first remains the simplest way in.

[SAC paper](https://arxiv.org/abs/1801.01290) · [Seo et al. 2025](https://arxiv.org/abs/2512.01996)

### The return: what comes later counts too

To judge an action, its own reward is not enough: what matters is all that follows. The **return** is the sum of the rewards from now to the end of the episode, each one counting a little less than the one before. At each step, the next rewards are multiplied once more by a number below 1, the **discount factor**, written γ (gamma):

```text
return(t) = reward(t) + γ × reward(t+1) + γ² × reward(t+2) + γ³ × reward(t+3) + …
```

This lesson uses γ = 0.995. A reward 100 actions later (2 seconds) counts 0.61 times, a reward 200 actions later (4 seconds) counts 0.37 times, and it counts half after 138 actions. The agent looks a few seconds ahead: enough to see that swinging pays, since the swing-up takes about 4 seconds. With γ = 0.9, a reward would count half after only 7 actions, and the agent would never see why moving away from the top helps.

A reward is at most 1 per action. Over a very long time, the return can then reach 1 / (1 − 0.995) = 200 points. This number comes back in *What went wrong*.

### The value and the critic

The return of an action depends on what happens after it, and so on the luck of the noise. The **value** of an observation is the return to expect on average from there, with the current policy. Nobody knows it either: the critic learns to predict it. It has the same shape as the actor, with one number out. Its loss is the mean squared error between its predictions and the returns really obtained:

```python
# From ppo.py:
def critic_loss(values: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean squared error between the predictions of the critic and the scores obtained."""
    return ((values - targets) ** 2).mean()
```

The actor and the critic share no weight, as in the PPO paper for this kind of task (see *References*): each network can then change without disturbing the other.

### The advantage: better or worse than expected?

The **advantage** of an action is how much better its result was than what the critic expected. A positive advantage means the action did better than usual: it should become more likely. A negative one means worse: it should become less likely.

The simplest judgement looks at one step, the surprise:

```text
surprise(t) = reward(t) + γ × value(next observation) − value(observation)
```

It is the reward received, plus what the critic expects after the action, minus what it expected before. If the critic is right, this is a good judgement, with little noise. But the critic is often wrong, above all at the beginning. Adding the real rewards of more steps relies less on the critic, but brings in more of the luck of the noise. **GAE** (*Generalized Advantage Estimation*) chooses between the two: it adds the surprises of the following steps, each one multiplied once more by γλ:

```text
advantage(t) = surprise(t) + (γλ) × surprise(t+1) + (γλ)² × surprise(t+2) + …
```

With λ (lambda) = 0, only the first surprise is kept: everything relies on the critic. With λ = 1, the sum becomes the real return minus the value: the critic is almost not trusted. This lesson uses λ = 0.95, so γλ = 0.945: a surprise counts half 12 actions later, a quarter of a second. The GAE paper found the best values of λ between 0.9 and 0.99 on its tasks.

**An example, step by step**, computed with the weights of this folder and native MuJoCo. The critic learns rewards multiplied by 0.1 (see *What went wrong*); its numbers are multiplied back by 10 here, to count in points of reward, one point being the best reward of one action.

The pendulum is horizontal, at 90 degrees, and goes up at 4 rad/s. From there, the critic expects 176.6 points. Four different actions are tried, 20 ms each. After each one, the pendulum is at about 94 degrees, and the critic says what it expects from there:

| Action | Torque (N·m) | Reward | Speed after (rad/s) | Value after | Surprise: reward + 0.995 × value after − 176.6 |
|---|---|---|---|---|---|
| push hard, in the direction of the movement | 1.87 | 0.521 | 3.68 | 176.6 | −0.31 |
| push a little | 0.92 | 0.524 | 3.63 | 176.3 | −0.61 |
| brake | −1.52 | 0.523 | 3.51 | 175.5 | −1.40 |
| brake hard | −1.99 | 0.521 | 3.49 | 175.4 | −1.55 |

The surprises are computed with the values before rounding: redone with the rounded numbers of the table, they can differ by a few hundredths.

The reward is the same for the four actions, 0.52: in 20 ms, the ball has hardly moved. The reward alone cannot tell them apart. What differs is where they lead: pushing keeps more speed, and the critic has learned that a faster pendulum gets to the top more easily. The surprise therefore ranks the four actions, and pushing hard comes first.

The four surprises are negative: from this position, the critic expects a little too much, about 1.6 points (it is the λ = 1 number below). It does not matter. Before learning, `update` rescales all the advantages of a collection to a mean of 0 (below): what counts is the comparison between actions. After it, the actions that did better than the others are positive, and the others negative.

GAE then looks further than one step. Take "push a little": after it, the pendulum goes on, driven by the actor. Each following step has its own surprise, and counts 0.945 times less than the one before:

| Step | Angle (degrees) | Reward | Value before | Value after | Surprise | Weight (γλ)^step | Counts for |
|---|---|---|---|---|---|---|---|
| 0, the action judged | 94.4 | 0.524 | 176.6 | 176.3 | −0.61 | 1.000 | −0.61 |
| 1 | 98.3 | 0.558 | 176.3 | 175.5 | −1.10 | 0.945 | −1.04 |
| 2 | 101.9 | 0.591 | 175.5 | 174.7 | −1.17 | 0.893 | −1.05 |
| 3 | 105.1 | 0.620 | 174.7 | 174.0 | −0.86 | 0.845 | −0.73 |
| 4 | 108.0 | 0.646 | 174.0 | 173.9 | −0.40 | 0.798 | −0.32 |
| 5 | 110.6 | 0.668 | 173.9 | 174.2 | +0.10 | 0.755 | +0.08 |

The "value before" of each step is the "value after" of the step before: each line checks one guess of the critic against what really happened next. Added up over 300 steps, while the weights become tiny (the training stops sooner, see below), the column "counts for" gives the advantage of the action: −1.86. The first steps are worse than the critic expected, the later ones a little better, which brings the sum back up. With λ = 0, only the first line would count: −0.61. With λ = 1, every line would count fully, and the sum would be the real rewards of the 300 steps, plus what the critic expects after them, minus the 176.6 it expected at the start: −1.65.

The steps after the action are almost the same for the four actions, since 20 ms later the pendulum is almost at the same place. With GAE, the four advantages are −1.74 (push hard), −1.86 (push a little), −2.20 (brake) and −2.26 (brake hard), the same order as their first surprises: the first step makes the difference between them, and the following ones correct the critic where it was wrong.

`compute_advantages` adds these surprises from the last step to the first, since each step needs the sum of the steps after it:

```python
# From ppo.py:
    next_values = torch.where(failed, 0.0, next_values)
    surprises = rewards + gamma * next_values - values
    ended = failed | timed_out
...
    for t in reversed(range(len(rewards))):
        following = surprises[t] + gamma * gae_lambda * torch.where(ended[t], 0.0, following)
        advantages[t] = following
    return advantages
```

In the training, the sum also stops at the end of each collection: `compute_advantages` only sees the 64 actions of one collection, so it adds the surprises up to 64 steps after an action, fewer if the action comes late in the collection. The weight of a step 64 actions later is 0.945⁶⁴ ≈ 0.03: stopped after 64 steps, the advantages of the example above change by 0.01 at most.

The sum stops at the end of an episode too: the next step belongs to another one. The two kinds of end of *The environment* are treated differently. After a failure, nothing comes next, and the value of what follows is 0 (first line). When the time is over, the pendulum would have gone on winning points: the value of what follows is kept. The PPO and GAE papers do not make this distinction. Rudin et al. 2021 do, for the same reason: their critic cannot know when the time limit comes, since the time is not in its observation. On their quadruped, it raised the total reward by about 10 to 20 %.

From the advantages, `update` also computes what the critic must learn: the value it predicted plus the advantage. Since the advantage adds the surprises of the following steps, this is the best guess of the return really obtained, better than the value plus one surprise only. Then the advantages are rescaled to a mean of 0 and a spread of 1, so that each update learns with numbers of the same size.

### The clipped loss: the heart of PPO

The simplest loss makes the actions with a positive advantage more likely, and the others less likely. But the advantages were measured with the policy that collected the data. To learn as much as possible from each collection, PPO uses it several times: 5 times here. After a few changes of the weights, the policy is no longer the one that collected, and the advantages no longer tell the truth about it. With the simplest loss, nothing stops the policy from going too far: the PPO paper speaks of "destructively large policy updates".

**What changes, and by how much.** The actor does not give one action, but a bell curve of possible actions around its mean: for each observation, some actions are likely, others less. Learning changes these probabilities. PPO compares, for each action of the collection, how likely the actor is to choose it now, in the same observation, with how likely it was when it was taken. This **ratio** is 1 if nothing changed, 1.2 if the action has become 20 % more likely, 0.8 if it has become 20 % less likely. The 20 % are those of this probability: clipping limits how much the probability of each action collected may change, before the next collection.

**Why the ratio is multiplied by the advantage.** The actions were collected with the old actor. PPO wants to know whether the new actor would do better, without collecting again. The ratio weights each action again: if the new actor chooses an action 1.3 times as often, its advantage must count 1.3 times. The mean of the ratio times the advantage, over the batch, is therefore an estimate, made with the old data, of how much better than expected the new actor would do. The PPO paper calls it the "surrogate" objective, and the actor makes it larger:

- for a good action (positive advantage), the product grows when the ratio grows: making it larger makes the action more likely;
- for a bad action (negative advantage), the product grows when the ratio gets smaller: −1 × 0.8 = −0.8 is larger than −1 × 1.0 = −1. Making it larger makes the action less likely;
- the size of the advantage says how strongly: an action much better than usual (advantage +2) pulls twice as hard as one a little better (advantage +1).

The gradient of this mean tells each weight of the actor in which direction to move so that all these actions change together, each in its own direction and with its own strength. An action whose term no longer changes when the ratio changes has a gradient of 0: it no longer asks the weights for anything.

**Why a limit.** This estimate can only be trusted while the new actor stays close to the old one, with ratios near 1, since the advantages were measured with the old one. Further away, they are less and less true, and the estimate can promise gains that do not exist; the actor, which makes it as large as it can, goes after them. In the words of the PPO paper: "Without a constraint, maximization of [this objective] would lead to an excessively large policy update". PPO therefore trusts the estimate only in a zone around 1, from 1 − ε to 1 + ε (epsilon). With ε = 0.2, the zone goes from 0.8 to 1.2: 20 % either way. The paper compared several values of ε on 7 MuJoCo tasks: 0.2 did best.

**The formula.** For each action, with its advantage A and its ratio r, two terms are computed, and the smaller one is kept:

```text
r         = probability of the action now / probability when it was taken
term 1    = r × A                          the estimate, without limit
term 2    = clip(r, 1 − ε, 1 + ε) × A      the same, with r brought back between 0.8 and 1.2
kept      = the smaller of term 1 and term 2
objective = mean of the kept terms, over the batch
```

The kept term is what this action brings to the objective. Keeping the smaller one means choosing, each time, the less favourable of the two. The paper calls the result "a pessimistic bound", and sums it up: "we only ignore the change in probability ratio when it would make the objective improve, and we include it when it makes the objective worse".

**Two actions, line by line.** Before learning, the advantages are rescaled to a mean of 0 and a spread of 1 (end of *The advantage*). +1 and −1 are therefore typical values, not extremes: an action one spread better, or one spread worse, than the others. They make the tables easy to read, since multiplied by 1, term 1 is the ratio itself. Another advantage would change the size of the terms, not the lines where the action is pushed: only the sign of the advantage decides that. Each line is a moment of the update, when the probability of the action has already changed by this ratio. The numbers, and which lines still have a gradient, were checked with `actor_loss`.

A good action, advantage +1:

| r | Term 1: r × 1 | clip(r) | Term 2: clip(r) × 1 | Kept: the smaller | It is | Pushed? |
|---|---|---|---|---|---|---|
| 0.7 | 0.7 | 0.8 | 0.8 | 0.7 | term 1, which contains r | yes, to become more likely |
| 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | both, equal | yes, to become more likely |
| 1.1 | 1.1 | 1.1 | 1.1 | 1.1 | both, equal | yes, to become more likely |
| 1.3 | 1.3 | 1.2 | 1.2 | 1.2 | term 2, a constant | no |

A bad action, advantage −1:

| r | Term 1: r × (−1) | clip(r) | Term 2: clip(r) × (−1) | Kept: the smaller | It is | Pushed? |
|---|---|---|---|---|---|---|
| 0.7 | −0.7 | 0.8 | −0.8 | −0.8 | term 2, a constant | no |
| 1.0 | −1.0 | 1.0 | −1.0 | −1.0 | both, equal | yes, to become less likely |
| 1.1 | −1.1 | 1.1 | −1.1 | −1.1 | both, equal | yes, to become less likely |
| 1.3 | −1.3 | 1.2 | −1.2 | −1.3 | term 1, which contains r | yes, to become less likely |

Between 0.8 and 1.2, clipping changes nothing: the two terms are equal.

**What "pushed" means.** Learning makes the objective larger. To do so, it looks at how each kept term changes when r changes: its gradient.

- If the kept term contains r, it changes with r, and its gradient is A. For a good action, making the term larger means making r larger: the action becomes more likely. For a bad action, it means making r smaller: the action becomes less likely. The action is pushed.
- If the kept term is a clipped constant, 1.2 or −0.8, it no longer moves, whatever r does. Its gradient is 0: the action no longer asks the weights for anything. It is no longer pushed.

The constant is the edge of the zone on the side where the action was going, times A. The good action, going up, stops at 1.2 × (+1) = 1.2. The bad action, going down, stops at 0.8 × (−1) = −0.8. The other clipped numbers, 0.8 for the good action at r = 0.7 and −1.2 for the bad one at r = 1.3, exist too, but the smaller term wins: 0.7 and −1.3. Keeping 0.8 or −1.2 would freeze the term, and stop a correction.

**The rule.** An action stops being pushed only once it has already moved by more than 20 % in the direction its advantage asks for:

| Action | Direction asked | Where it is | Result |
|---|---|---|---|
| good, r = 1.3 | up | already 30 % more likely, beyond the zone | going further would be a gain the estimate cannot be trusted with: no longer pushed |
| good, r = 0.7 | up | it went the wrong way | going back up is going back towards 1, where the estimate can be trusted: pushed, with full strength |
| bad, r = 0.7 | down | already 30 % less likely, beyond the zone | no longer pushed |
| bad, r = 1.3 | down | it went the wrong way | pushed back, with full strength |

An action can go the wrong way while it is pushed the right way: the weights are shared, and learning from the other actions moves it too. Going back towards 1 is never dangerous, since it brings the actor back close to the one that collected the data: nothing has to slow it down. In one sentence: **clipping caps the progress, never the correction.** In the code:

```python
# From ppo.py:
def actor_loss(new_log_probs, old_log_probs, advantages, clip: float) -> torch.Tensor:
...
    ratio = (new_log_probs - old_log_probs).exp()  # difference of logarithms = ratio of probabilities
    limited = ratio.clamp(1 - clip, 1 + clip)
    return -torch.min(ratio * advantages, limited * advantages).mean()
```

The probabilities are kept as logarithms: the difference of two logarithms is the logarithm of their ratio, and `exp` gives the ratio back. The minus sign at the end turns the objective, to make larger, into a loss, to make smaller.

The loss of PPO puts the learning of the two networks into one number:

```python
# From ppo.py:
loss = loss_actor + settings.value_weight * loss_critic - settings.entropy_weight * entropy
```

Its three terms are separate things, added together:

- `loss_actor` is the clipped loss above, the loss of the actor;
- `loss_critic` is the loss of the critic, the mean squared error of its predictions (*The value and the critic*). It counts half (`value_weight` 0.5);
- `entropy`, the **entropy** of the actions, is not computed by the clipping: it measures how much noise is left in the actions, from `log_std`. With a weight above 0, it would give a bonus for keeping noise, and push the agent to keep exploring. This lesson does not need it: `entropy_weight` is 0, and this term changes nothing.

Adding them lets one `loss.backward()` compute every gradient at once. Each weight receives the gradient of the terms that depend on it only: the weights of the actor learn from `loss_actor`, those of the critic from `loss_critic`, since the two networks share no weight.

### Not too far: a limit on the KL divergence

Clipping removes the interest of going too far, but it does not forbid it. The weights are shared by all the observations: changing them for some actions also moves the others. While this lesson was written, this was a real failure, told in *What went wrong*: on an exercise even simpler than the pendulum, once the noise had become small, a policy that had solved it lost it in one update.

The fix of this lesson measures how far the policy has moved since the collection, before each small change of the weights. The measure is the **KL divergence** (from Kullback and Leibler), the usual distance between two ways of choosing actions: 0 if they are the same, larger as they differ. `policy_change` estimates it from the ratios of the actions of the batch. Beyond 0.02, the batch is skipped:

```python
# From ppo.py:
if policy_change(log_probs, old_log_probs[batch]) > settings.max_change:
    # Too far already: skip this batch, for the actor and for the critic.
    # The next one is tried: on other observations, the policy may
    # have moved less.
    continue
```

This limit is not in the PPO paper, which uses the KL divergence in another way, as a penalty added to the loss, and finds it does worse than clipping. The idea of stopping is older: the distributed PPO of Heess et al. 2017 stops an update early when the KL divergence goes too far beyond its target, and Rudin et al. 2021 use it to lower or raise their learning rate. Here, the batches are skipped one by one, at 0.02: in the training of this lesson, batches were skipped in 61 updates out of 305.

**Why the end of the training is the dangerous moment.** The KL divergence does not measure how far the mean of the actions moves, but how far it moves compared to the noise. When only the mean moves, by a distance d, with a noise of spread σ, it is d² / (2σ²). Two moves of the mean, with the noise of the start (0.61) and of the end (0.16) of the training, computed with `policy_change` on a million actions:

| Move of the mean | KL with the noise of the start, 0.61 | KL with the noise of the end, 0.16 |
|---|---|---|
| 0.032 | 0.0014 | 0.02 |
| 0.122 | 0.02 | 0.29 |

At the start, a move of 0.122 is a small change: the actions are spread widely anyway, and an action one spread above the mean becomes only 20 % more likely (ratio 1.20). At the end, the same move makes this action 60 % more likely (ratio 1.60), three times the 20 % of the clipping, and the advantages measured before no longer say anything about it. The limit of 0.02 therefore lets the mean move by 0.122 at the start, but by only 0.032 at the end: it adapts by itself to the noise. It does not change the noise, which keeps being learned; it changes how far the weights may go before the next collection.

### How the actor and the critic learn together

At the start, both networks are random. The critic predicts nothing useful, so the first advantages are mostly noise, and the actor changes little: over the first 50 updates (3.3 million actions), the mean reward per action only goes from 0.29 to 0.40. Meanwhile, the critic learns what the pendulum earns from each position, under the policy of the moment: its error (that of the last batch, in the log) rises at first, to 0.23 at update 7, then falls to 0.03 at update 50.

Once the critic judges well, the actions that swing higher than expected get positive advantages, and the actor follows them: the mean reward per action reaches 0.70 at update 100 and 0.88 at update 200. Each time the actor improves, the values it must predict change too: the critic chases a moving target, and the actor learns from a critic that is always a little behind. The two learn together, each from the other, update after update.

The noise is learned by the same loss. When the actions close to the mean of the actor do better than those far from it, making the spread smaller makes them more likely: it goes from 0.61 to 0.36 at update 100, and 0.16 at the end. The agent explores less as it knows more. The curves of this training are in *Results*.

## The robot

The pendulum of lesson 00, with a motor at its pivot, described in [`motorized_pendulum.xml`](motorized_pendulum.xml). Lesson 00 explains how MJCF describes a robot; here is the part of the file that matters, with what is new: the joint without end stop, and the motor.

```xml
<!-- From motorized_pendulum.xml: -->
<option timestep="0.002" gravity="0 0 -9.81"/>
...
<!-- The pivot point is fixed in the world, 0.5 m above the origin. -->
<body name="bar" pos="0 0 0.5">

  <!-- Hinge joint: rotation around the y axis, with a little friction.
       It has no "range": the pendulum can make full turns. With an end
       stop at the top, it could lean on it instead of balancing. -->
  <joint name="pivot" type="hinge" axis="0 1 0" damping="0.02"/>

  <!-- The bar, 0.5 m long; its mass comes from its volume and density. -->
  <geom name="rod" type="capsule" fromto="0 0 0  0 0 -0.5" size="0.025"
        density="500" rgba="0.2 0.6 0.9 1"/>

  <!-- The ball at the end of the bar. -->
  <body name="ball" pos="0 0 -0.5">
    <geom name="ball" type="sphere" size="0.07" density="1000" rgba="0.9 0.3 0.2 1"/>
  </body>
</body>
...
<actuator>
  <motor name="motor" joint="pivot" gear="1" ctrllimited="true" ctrlrange="-2 2"/>
</actuator>
```

| Element | What it says |
|---|---|
| `option` | the physics moves forward by steps of 2 ms, with gravity 9.81 m/s² downwards |
| `body name="bar"` | a body whose pivot is fixed 0.5 m above the origin of the world; what it contains moves with it |
| `joint type="hinge"` | the only way the bar can move: turning around the `y` axis, with a little friction (`damping`). No `range`: full turns are possible |
| `geom name="rod"` | the shape of the bar, a capsule 0.5 m long and 2.5 cm in radius; with its density, 0.524 kg |
| `body name="ball"`, `geom name="ball"` | a sphere of 7 cm radius at the end of the bar, fixed to it: 1.437 kg |
| `actuator`, `motor` | a motor on the joint `pivot`: its order, between −2 and 2 (`ctrlrange`), is the torque in N·m (`gear="1"`) |

The rest of the file only serves to draw images: the sky, the light, the camera `side` and a floor that nothing touches.

The motor is too weak to lift the ball in one go: holding the pendulum horizontal would take 8.33 N·m. The pendulum has to swing back and forth first, like a child on a swing.

## The environment

The rules of the exercise are in [`pendulum_env.py`](pendulum_env.py). Its class `PendulumEnv` simulates 1 024 pendulums together on the GPU, with MuJoCo Warp, a CUDA graph and the memory shared with PyTorch, as in lesson 00. In short:

| Question | For the pendulum |
|---|---|
| What the agent sees | where the pendulum is, and how fast it turns |
| What it does | it chooses how strongly the motor pushes, and in which direction |
| What it receives | a score after each action: the height of the ball |
| When it stops | after 10 seconds |

![Three pictures of the pendulum drawn by MuJoCo. Left, hanging, 0 degrees: sine 0, cosine 1. Middle, horizontal with the ball on the left, 90 degrees: sine 1, cosine 0. Right, upright, 180 degrees: sine 0, cosine −1. The speed divided by 8 is 0 in the three, at rest](results/angles.png)

The angle is 0 when the pendulum hangs down, 90 degrees (π/2 rad) when the ball is horizontal, on the left of the pictures, and 180 degrees (π rad) when it is upright. Since the pendulum can make full turns, the angle keeps growing as it turns: 360 degrees is hanging again. The picture is drawn by `python draw_angles.py`, into `checkpoints/angles.png` (the one of this page is `results/angles.png`).

**Observation**: three numbers, the sine and the cosine of the angle, and the speed divided by 8 rad/s. The angle is not given as it is: 3.13 and −3.13 rad are almost the same position, upright, but two very different numbers, while their sines and cosines are almost the same. Dividing the speed keeps it close to [−1, 1], like the sine and the cosine: a pendulum falling from the top reaches about 9 rad/s. Neural networks learn better from such numbers.

Why the sine and the cosine: think of the hand of a clock. Just before and just after midnight, the hand is at almost the same place, but the hours are 23:59 and 00:00, two numbers far apart. The angle of the pendulum has the same problem at the top, between 3.13 and −3.13 rad, and after each full turn, when 6.28 rad is the same position as 0. The network would have to learn by itself that these numbers mean the same thing. The sine and the cosine give the position of the hand instead, as two coordinates: they change smoothly, and are the same for the same position. Both are needed: the sine alone is 0 both hanging and upright, the cosine alone is the same on the left and on the right.

Why the speed is divided by 8: the first layer of the actor multiplies each input by weights that start small, all of the same size. An input ten times larger than the others would weigh ten times more in the first neurons from the start, and would push their `tanh` towards its flat ends, where the gradient is almost 0 and learning is slow. Divided by 8, the speed stays of the same size as the sine and the cosine, between about −1 and 1: the three inputs start on an equal footing.

**Action**: one number, the output of the actor, which can be any number. `tanh` squeezes it between −1 and 1, then it is multiplied by the strength of the motor: torque = 2 × tanh(action) N·m. Each action lasts 20 ms, 10 steps of the physics.

One step, with the weights of this folder: the pendulum hangs at rest, so the agent observes (0, 1, 0). The actor answers 0.38; the torque is 2 × tanh(0.38) = 0.72 N·m, a small push to start swinging; the reward is about −0.0005: a height of 0, minus the small cost of the torque. Upright at rest, the agent observes (0, −1, 0), answers 0.12, a torque of 0.24 N·m to stay balanced, and receives almost 1.

**Reward**: the height of the ball, 0 at the bottom and 1 at the top, minus two small costs that ask for calm:

```python
# From pendulum_env.py:
def reward(angle: torch.Tensor, speed: torch.Tensor, torque: torch.Tensor) -> torch.Tensor:
...
    height = (1 - torch.cos(angle)) / 2
    return height - SPEED_COST * speed**2 - TORQUE_COST * torque**2
```

`SPEED_COST` and `TORQUE_COST` are both 0.001. They are small on purpose, since the pendulum needs speed to reach the top. The best reward, 1, is upright and at rest.

**Episode**: 500 actions, 10 seconds. The starts are drawn at random, around three positions:

| Start | Angle | Speed | Used for |
|---|---|---|---|
| `hanging` | within 0.2 rad of the bottom | at rest | the real exercise, and every measure of *Results* |
| `upright` | within 0.1 rad of the top | at rest | the easy case: only stay up |
| `anywhere` | any angle | between −1 and 1 rad/s | the training |

The training starts from anywhere: some pendulums begin close to the top, so the agent meets every situation from the beginning, and learns to stay up while it learns to swing up. The first episodes also begin at different moments of their 10 seconds, so that all the pendulums do not restart at the same step.

**Two kinds of end**: when its 10 seconds are over, an episode stops because of the time limit. It could also stop because of a failure; a pendulum cannot fall, so a failure here would only be a simulation giving impossible numbers, which never happened. The difference matters for the advantage (above): after a failure there is nothing more to win, while at the time limit the pendulum would have kept winning points.

It is like an exam stopped by the bell: a student who is still writing has not failed, they would have gone on scoring points. The 10 seconds are a rule of the training, not something that happens to the pendulum, and the agent does not even see the time. If the critic believed that everything stops there, it would see the same upright pendulum sometimes worth up to 200 points, and sometimes, just before the bell, worth almost nothing, with no way to tell the two apart: its predictions would be wrong everywhere.

**Success**: `evaluate.py` counts an episode as a success if the pendulum is upright, less than 0.2 rad (11 degrees) from the vertical, 6 seconds after the start at the latest, and stays upright until the end. The policy then acts without noise. The goal, set before the first training: 10 episodes out of 10 (seeds 0 to 9), then at least 95 out of 100 others (seeds 100 to 199).

## Training

Once the environment of *Setup* is ready, from this folder:

```bash
python pendulum.py train
```

The training of this lesson was run with this command, with its default options: seed 1, 1 024 pendulums, 20 million actions in all, starts from anywhere. 20 million actions are 305 updates of 65 536 actions (19 988 480 in all). It took **101 seconds** (105 s when run again for this page) on an NVIDIA Jetson AGX Thor (JetPack 7.2.2, CUDA 13), with PyTorch 2.15.0, MuJoCo 3.17.0, MuJoCo Warp 3.17.0 and Warp 1.18.0, the versions of [`requirements-jetson.txt`](requirements-jetson.txt). It learned at about 197 000 actions per second, simulation and learning together (19 988 480 actions in 101.3 s, from its log).

The settings of PPO, all explained above:

| Setting | Value | Meaning |
|---|---|---|
| `steps_per_collection` | 64 | actions of each pendulum before each update |
| `epochs` | 5 | times each collection is used |
| `batches` | 8 | parts of a collection; one change of the weights per part |
| `learning_rate` | 0.0003 | size of each change of the weights (Adam) |
| `reward_scale` | 0.1 | the rewards are multiplied by this for the learning (see *What went wrong*) |
| `gamma` | 0.995 | discount factor |
| `gae_lambda` | 0.95 | λ of GAE |
| `clip` | 0.2 | ε of the clipped loss |
| `max_change` | 0.02 | limit on the KL divergence for a batch |
| `value_weight` | 0.5 | weight of the error of the critic |
| `entropy_weight` | 0 | no bonus for the noise |

Each one is also an option of the command line, such as `--learning-rate 0.001` or `--seed 2`: `python pendulum.py -h` lists them all, with examples. If the GPU lacks memory, `--num-envs 256` trains with 256 pendulums instead of 1 024; it takes longer.

During the training, a line every 10 updates shows the progress: the number of actions, the mean reward per action, the noise and the speed. At the end, the weights are written into `checkpoints/policy.npz`, and the log of every update into `checkpoints/policy.csv`, a table that any spreadsheet opens. A previous training is kept, renamed `policy.previous.npz`.

**Without training**: the weights of this training are given in this folder, [`policy.npz`](policy.npz). `python pendulum.py render` and `python evaluate.py` use your own weights if you have trained, or else these ones; `--weights policy.npz` chooses them in any case. Their log is [`results/training.csv`](results/training.csv).

Run again with the same seed, on this Jetson and with these versions, the training gave exactly the same weights. This is not promised on another GPU or with other versions: there, expect results close to those of the lesson, not identical.

## Results

Nobody showed this movement to the pendulum: it found it by itself. One thing helped: during the training, it starts from any position, sometimes already close to the top, so it meets every situation from the beginning. The results below are measured from the bottom only.

![Animation of the trained pendulum: hanging at first, it swings left and right, higher each time, then stops upright and stays there](results/swing_up.gif)

The animation is drawn by `python make_gif.py --weights policy.npz`, into `checkpoints/swing_up.gif` (the one of this page is `results/swing_up.gif`).

**The measure.** `python evaluate.py` runs the protocol of *The environment*, with the weights given in this folder and without noise:

| Episodes | Successes | Upright after, on average | Upright after, at most | Mean reward per action |
|---|---|---|---|---|
| seeds 0 to 9 | 10 out of 10 | 4.01 s | 4.58 s | 0.702 |
| seeds 100 to 199 | 100 out of 100 | 3.74 s | 5.00 s | 0.728 |

The goal set before the first training, 10 out of 10 then at least 95 out of 100, is reached ([all the figures](results/evaluation.txt)). With `--native`, the same episodes simulated by native MuJoCo on the processor give the same times, to the hundredth of a second: the window of `render` and the animation above, drawn by native MuJoCo, show what was measured.

**Compared with what.** Without learning, nothing works: with the motor at rest, or with the networks as they are before the training, the pendulum never gets upright (0 out of 10, 0 out of 100, `python evaluate.py --baseline rest` and `--baseline untrained`). A controller written by hand, which gives energy to the pendulum and then holds it, needs 3.8 s on average and 5.14 s at most on 100 starts of the same kind: the networks found by themselves a movement about as fast. Two other trainings, seeds 2 and 3, also reached 100 out of 100, upright after 3.83 and 3.76 s on average.

**The learning curve.** It is drawn from the log of the training by `python plot.py`, which reads your own log, `checkpoints/policy.csv`; the picture of the lesson is drawn from its log with `python plot.py --log results/training.csv --out checkpoints/training.png` (the one of this page is `results/training.png`):

![Two curves against the number of actions, from 0 to 20 million. Top, the mean reward per action: 0.29 at the start, it climbs slowly to 0.40 at 3.3 million, faster to about 0.63 at 5 million, then jumps above 0.85 near 7.8 million and stays close to 0.9 until the end. Bottom, the noise of the actions: it falls from 0.61 to 0.16, with a small rise near 3.5 million](results/training.png)

The mean reward per action starts at 0.29, and even falls to 0.25 at update 4. It reaches 0.40 at 3.3 million actions, then climbs faster: 0.63 at 5 million, 0.70 at 6.5 million. Near 7.8 million, it jumps above 0.85, and after 10 million it stays between 0.875 and 0.910: 0.897 at the end. The log does not say why the curve climbs in steps; it only shows when.

The noise of the actions falls from 0.61 to 0.16: the agent explores less and less. It even rises a little between 3.3 and 3.7 million actions, from 0.50 to 0.51: the same loss that makes it smaller can make it larger when wider actions pay off.

These rewards are higher than the 0.728 of the measure because the training starts from anywhere: many of its pendulums start close to the top, and earn almost 1 at once, while the measure starts hanging, and spends almost 4 seconds swinging up.

To try it all, once the environment of *Setup* is ready, from this folder:

```bash
python pendulum.py render    # watch the trained pendulum in a window
python pendulum.py train     # train it again yourself, in about 2 minutes
python evaluate.py           # measure the result
python plot.py               # draw the learning curve of your training
python pendulum.py -h        # all the options
```

## What went wrong

Two real failures were met while the code of this lesson was written. Both are told here because each explains a setting of the table of *Training*.

### The textbook PPO solved the exercise, then forgot it

Before the pendulum, PPO was tried on the simplest exercise possible, kept in [`tests/test_ppo.py`](tests/test_ppo.py) (`TargetEnv`): the agent observes one number, 1 or −1, and its action must be equal to it; the reward is minus the square of the error. 64 copies of the exercise, 16 actions each per collection, a learning rate of 0.001, 150 updates, 6 seeds.

Without the limit on the KL divergence (`max_change` very large), the exercise is solved in 20 to 25 updates: the mean reward goes from −1.94 to above −0.05. Then it is lost again. With seed 0, the mean reward is −0.011 at update 41, with a noise of 0.10; one update later, it is −0.91. It came back to −0.01 only at update 70. With seed 5, it fell to −1.92 at update 68, and at the end its answers were still 0.63 away from the right one. Each time, the noise had become small, between 0.01 and 0.10.

This is what *Not too far* explains: with a small noise, a small move of the weights is a huge change of the policy, and the clipping does not forbid it. Two other fixes were tried at the time, with an earlier version of the code: a bonus for the noise (`entropy_weight` 0.005 or 0.02) did no better, and a noise never below 0.1 gave good final answers, but the reward still fell to −0.54 on the way. Skipping the batches beyond a KL divergence of 0.02 was kept.

With it, on the same 6 seeds, the reward never fell back below −0.05 once the exercise was solved, and the final answers were at most 0.044 away from the right ones. There is a price: the exercise is solved later, in 34 to 38 updates. A shorter version of this run, seed 0 and 80 updates, is checked by the test `test_training_solves_a_simple_exercise_and_does_not_collapse` at each change of the code; to run it alone: `python -m pytest tests/test_ppo.py -k collapse`.

### Rewards too large for the critic

With γ = 0.995, the return reaches up to 200 points (*The return*). The critic starts with small random weights, and gives numbers close to 0. In the first short training, in the easy case, 20 updates and 1.3 million actions, the error of the critic only went from 94 to 49. The first complete training, in the easy case (`--start upright`), with the rewards as they are, reached the goal after 20 million actions, but its mean reward stayed around 0.65 until about 14 million.

Compared in the easy case, 12 million actions, seeds 1 to 3:

| Rewards for the learning | Successes, for each seed |
|---|---|
| as they are | 0 out of 100, three times |
| multiplied by 0.1 | 100 out of 100, three times |
| multiplied by 0.01 | 100 out of 100, three times |

Multiplied by 0.1 or by 0.01, the rewards reached a mean above 0.95 after 5.2 to 6.4 million actions. 0.1 was kept (`reward_scale`): the critic now predicts up to 20, not 200. The actor sees no difference, since its advantages are rescaled to a mean of 0 and a spread of 1 anyway.

The likely reason: Adam moves each weight by about the same small amount at each step, whatever the size of the error. To give numbers up to 200, the critic must change its weights far more than to give numbers up to 20, which takes many more updates. Meanwhile, its values are wrong, and so are the advantages it gives the actor.

## Going further

**Experiments.** Each one is a command; the results given are those of the runs of this lesson.

- **The easy case**: `python pendulum.py train --start upright --steps 12000000`, then `python evaluate.py --start upright`. Only stay up: 10 out of 10 and 100 out of 100, in about 70 seconds (66 and 69 s in two runs).
- **The second failure again**: the same two commands, with `--reward-scale 1` added to the training. Expect 0 out of 100, as with seeds 1 to 3 (run again for this page with seed 1: 0 out of 100).
- **Without the limit on the KL divergence**: `python pendulum.py train --max-change 1000`. On the simple exercise, PPO forgot what it knew; on the pendulum, with a learning rate of 0.0003, it has not been measured. Watch the mean reward in the progress lines.
- **A shorter view of the future**: `--gamma 0.9`, where a reward counts half after 7 actions instead of 138. Can the pendulum still learn to swing back and forth first, when the top is many actions away? Not measured either.
- **Any starting angle**: `python pendulum.py render --angle 90`, or any other angle. Started every 30 degrees between −180 and 180, the policy of this folder got upright every time, after 4.14 s at most, the longest being from hanging.

**To read further.** The papers of *References* go much further than this lesson. To see what an off-policy algorithm does, read the SAC paper (Haarnoja et al. 2018), then Seo et al. 2025, who train humanoids to walk in 15 minutes with FastSAC and FastTD3. To see a robot that needs memory, Radosavovic et al. 2024 drive a real humanoid with a transformer. Heess et al. 2017 show running, jumping and turning appearing from a reward that mainly asks to go forward.

**Lesson 02.** [Lesson 02](../02-biped-walking/README.md) uses the same PPO, in a copy of `ppo.py` whose networks are larger (128 neurons per layer instead of 64), on a biped in two dimensions: a torso and two legs, six motors. Its observation has 17 numbers instead of 3, its falls are real failures, so the two kinds of end both happen, and its reward must say what walking is.

## References

The methods of this lesson come from these papers, each read in full in the version given:

- Schulman, Wolski, Dhariwal, Radford, Klimov, 2017. *Proximal Policy Optimization Algorithms*. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347), v2. PPO: the ratio of probabilities, the clipped loss and ε = 0.2, several epochs on each collection.
- Schulman, Moritz, Levine, Jordan, Abbeel, 2016. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR 2016, [arXiv:1506.02438](https://arxiv.org/abs/1506.02438), v6. The advantage, the surprise (TD residual), GAE and its λ.
- Rudin, Hoeller, Reist, Hutter, 2021. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning*. CoRL 2021, [arXiv:2109.11978](https://arxiv.org/abs/2109.11978), v3. PPO with thousands of robots simulated on the GPU; the end by time limit told apart from the failure; a learning rate adapted to the KL divergence.
- Heess et al., 2017. *Emergence of Locomotion Behaviours in Rich Environments*. [arXiv:1707.02286](https://arxiv.org/abs/1707.02286), v2. PPO for walking bodies in MuJoCo; an update stopped early when the KL divergence goes too far, the idea behind the limit of this lesson.

Also cited in the text, read in full too:

- Haarnoja, Zhou, Abbeel, Levine, 2018. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. ICML 2018, [arXiv:1801.01290](https://arxiv.org/abs/1801.01290), v2. SAC, the off-policy algorithm of *On-policy and off-policy*.
- Radosavovic, Xiao, Zhang, Darrell, Malik, Sreenath, 2024. *Real-World Humanoid Locomotion with Reinforcement Learning*. Science Robotics, [arXiv:2303.03381](https://arxiv.org/abs/2303.03381), v2. A transformer for a real humanoid, compared with a perceptron, a convolutional and a recurrent network (*Why this kind of network*).
- Seo, Sferrazza, Chen, Shi, Duan, Abbeel, 2025. *Learning Sim-to-Real Humanoid Locomotion in 15 Minutes*. [arXiv:2512.01996](https://arxiv.org/abs/2512.01996), v1. PPO as "the de-facto standard algorithm" (*Why PPO*), and off-policy algorithms that train faster.
