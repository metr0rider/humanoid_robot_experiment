"""PPO, the learning algorithm, written by hand with PyTorch.

This file is the one of lesson 01, where each part is explained. Only the size
of the networks changes: a biped is harder to control than a pendulum.

PPO means "Proximal Policy Optimization": improve the policy (the way to act)
by small steps, always staying close to what has just been tried.

The learner is made of two neural networks:
- the actor, or policy: from an observation, it chooses the action;
- the critic: from an observation, it predicts the score still to come, called
  the "value". It does not act. It serves to judge the actions: was the result
  better or worse than expected?

Training repeats the same three stages, a few hundred times:
1. collect: the actor plays for a short while in all the simulations at once,
   with some noise added to its actions, in order to try new things;
2. judge: for each action taken, compute the "advantage": how much better the
   result was than what the critic expected (compute_advantages);
3. update: make the good actions more likely and the bad ones less likely, and
   teach the critic the scores really obtained (update).

This file knows nothing about bipeds. It works with any environment that
has num_envs, obs_dim, action_dim, reset() and step(action), as described in
biped_env.py.

"By hand" means that all of PPO is here. PyTorch brings the layers of the
networks, the automatic computation of gradients, and Adam, which changes the
weights of the networks a little in the direction the gradients show.
"""

from __future__ import annotations

import math
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

HIDDEN = 128  # neurons in each of the two hidden layers
# Beyond 2, tanh(action) is above 0.96: the motor is almost at full strength,
# and a larger action changes almost nothing.
SATURATED = 2.0


@dataclass
class Settings:
    """The settings of PPO. A dataclass is a class that only holds named values."""

    steps_per_collection: int = 64  # actions per simulation before each update
    epochs: int = 5  # how many times each collection is used to learn
    batches: int = 8  # in how many parts a collection is cut: one small change of the weights per part
    learning_rate: float = 3e-4  # size of each change of the weights
    reward_scale: float = 0.1  # the rewards are multiplied by this, for the learning only (see update)
    gamma: float = 0.995  # what a reward is worth one step later: the future counts, a little less each step
    gae_lambda: float = 0.95  # how far an advantage looks at the real rewards before trusting the critic
    clip: float = 0.2  # beyond 20 % of change in the probability of an action, the actor gains nothing more
    max_change: float = 0.02  # a batch is skipped while the policy is further than this from the one that collected
    value_weight: float = 0.5  # weight of the error of the critic in the total loss
    entropy_weight: float = 0.0  # bonus for keeping some noise in the actions; 0 = no bonus

    def check(self, num_envs: int) -> None:
        """Refuse impossible settings before the training starts."""
        for name in ("steps_per_collection", "epochs", "batches", "learning_rate", "clip", "max_change",
                     "reward_scale"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be above 0, not {getattr(self, name)}.")
        for name in ("gamma", "gae_lambda"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1, not {getattr(self, name)}.")
        for name in ("value_weight", "entropy_weight"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} cannot be negative ({getattr(self, name)}).")
        transitions = num_envs * self.steps_per_collection
        if transitions < 2:  # a spread cannot be computed from a single advantage
            raise ValueError("At least 2 actions per collection are needed: more robots, or more steps.")
        if transitions < self.batches:
            raise ValueError(f"{transitions} actions per collection cannot be cut into {self.batches} batches.")


class TrainingDiverged(Exception):
    """The weights of the networks are no longer numbers: the training cannot go on."""


# --- The two networks --------------------------------------------------------


def network(inputs: int, outputs: int) -> nn.Sequential:
    """A small neural network: two hidden layers of 128 neurons.

    Linear multiplies its input by a matrix of weights and adds a bias. tanh,
    between two Linear, bends the result: without it, the whole network could
    only draw straight lines.
    """
    return nn.Sequential(
        nn.Linear(inputs, HIDDEN), nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
        nn.Linear(HIDDEN, outputs),
    )


class Policy(nn.Module):
    """The actor, the critic, and the amount of noise in the actions."""

    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.actor = network(obs_dim, action_dim)
        self.critic = network(obs_dim, 1)
        # The noise is learned too. Its logarithm is stored: whatever its value,
        # exp(log_std) is a positive number. exp(-0.5) = 0.6 to start with.
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def best_action(self, obs: torch.Tensor) -> torch.Tensor:
        """The action without noise: used once the training is over."""
        return self.actor(obs)

    def noisy_action(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """An action to try during the training, and the logarithm of its probability."""
        mean = self.actor(obs)
        action = mean + self.log_std.exp() * torch.randn_like(mean)
        return action, log_probability(action, mean, self.log_std)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        """The score still to come, as predicted by the critic: one number per observation."""
        return self.critic(obs)[..., 0]


def log_probability(action: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """How likely each action was, as a logarithm.

    The noise follows the bell curve (normal distribution) centred on `mean`:
    an action close to the mean is likely, an action far from it is not. This
    is the formula of that curve. With several motors, the probabilities are
    multiplied together, so their logarithms are added: sum(-1).

    It is the probability of the action before the environment applies tanh. PPO
    only compares two probabilities of the same action, and tanh would change
    both in the same way.
    """
    distance = (action - mean) / log_std.exp()
    return (-0.5 * distance**2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


# --- Stage 1: collect --------------------------------------------------------


@dataclass
class Collection:
    """What happened during a collection: shape (steps, simulations), and one more
    dimension for the observations and the actions."""

    obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    failed: torch.Tensor
    timed_out: torch.Tensor
    final_obs: torch.Tensor


@torch.no_grad()  # nothing is learned here: PyTorch does not need to prepare the gradients
def collect(env, policy: Policy, obs: torch.Tensor, steps: int) -> tuple[Collection, torch.Tensor]:
    """Play `steps` actions in every simulation; also return the observation to go on from."""
    rows = []
    for _ in range(steps):
        action, log_prob = policy.noisy_action(obs)
        next_obs, reward, failed, timed_out, final_obs = env.step(action)
        rows.append((obs, action, log_prob, reward, failed, timed_out, final_obs))
        obs = next_obs
    # rows has one tuple per step. zip(*rows) regroups it by kind: all the
    # observations, then all the actions... stack then makes one tensor of each.
    return Collection(*(torch.stack(column) for column in zip(*rows))), obs


# --- Stage 2: judge ----------------------------------------------------------


def compute_advantages(rewards, values, next_values, failed, timed_out, gamma: float, gae_lambda: float):
    """How much better than expected each action turned out to be (GAE).

    GAE means "Generalized Advantage Estimation". All the tensors have the shape
    (steps, simulations). `values` is what the critic predicted before each
    action, `next_values` what it predicts just after it, before any new start.

    For one step, the surprise is:
        (reward received + value of what comes next) - value expected
    An action also has effects later, so the surprises of the following steps
    are added, each one counting less than the one before.

    The two kinds of end are treated differently:
    - after a failure, nothing comes next: the value of what follows is 0;
    - when the time is over, the robot would have continued: the value of
      what follows is kept.
    In both cases, the next step belongs to another episode: its surprises say
    nothing about this action, and are not added.
    """
    # where rather than a multiplication by 0: after a failure the value may be
    # "nan" (not a number), and 0 x nan is still nan.
    next_values = torch.where(failed, 0.0, next_values)
    surprises = rewards + gamma * next_values - values
    ended = failed | timed_out

    advantages = torch.empty_like(rewards)
    following = torch.zeros_like(rewards[0])  # nothing is known after the last step
    # Backwards, from the last step to the first: each step needs the next one.
    for t in reversed(range(len(rewards))):
        following = surprises[t] + gamma * gae_lambda * torch.where(ended[t], 0.0, following)
        advantages[t] = following
    return advantages


# --- Stage 3: update ---------------------------------------------------------


def actor_loss(new_log_probs, old_log_probs, advantages, clip: float) -> torch.Tensor:
    """What the actor must make as small as possible: the heart of PPO.

    ratio says how much more likely an action has become since it was taken: 1
    means unchanged, 1.2 means 20 % more likely. Multiplied by the advantage, it
    grows when good actions become more likely, and bad ones less likely.

    But the advantages were measured with the old policy. Far from it, they are
    worth nothing. So beyond 20 % of change in the right direction, the actor
    gains nothing more: clamp stops the ratio, and min keeps the lower of the two.

    The minus sign is there because the optimizer makes a loss smaller, and we
    want this quantity to be larger.
    """
    ratio = (new_log_probs - old_log_probs).exp()  # difference of logarithms = ratio of probabilities
    limited = ratio.clamp(1 - clip, 1 + clip)
    return -torch.min(ratio * advantages, limited * advantages).mean()


def policy_change(new_log_probs, old_log_probs) -> torch.Tensor:
    """How far the policy has moved since the collection: 0 if it has not changed.

    It is an estimate of the "KL divergence", the usual distance between two
    ways of choosing actions. actor_loss alone does not prevent large moves: it
    removes the interest of going too far, but the weights are shared by all
    the observations, and changing them for some moves the actions of others.

    It matters most late in the training. The noise is then small, and a tiny
    change of the mean makes the old actions very unlikely. Without this limit,
    a policy that had solved the exercise could lose everything in a few updates.
    """
    log_ratio = new_log_probs - old_log_probs
    return (log_ratio.exp() - 1 - log_ratio).mean()


def critic_loss(values: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean squared error between the predictions of the critic and the scores obtained."""
    return ((values - targets) ** 2).mean()


def update(policy: Policy, optimizer: torch.optim.Optimizer, data: Collection, settings: Settings,
           extra_loss: Callable[[Policy, torch.Tensor], torch.Tensor] | None = None) -> dict:
    """Learn from one collection; return what is worth showing in the log.

    extra_loss, if given, is added to the loss of each batch that is used: a
    lesson can ask the policy for more than PPO does (see train).
    """
    with torch.no_grad():
        values = policy.value(data.obs)
        # final_obs, and not the observation of the next step: when an episode
        # has just ended, the next observation belongs to another episode.
        next_values = policy.value(data.final_obs)
        # With gamma = 0.99 and up to 2.75 points per step, the critic has to predict
        # scores of up to 275 points. Its weights start small and change a little
        # at a time: reaching such numbers takes very long, and the actor learns
        # from wrong judgements meanwhile. Ten times smaller rewards ask for
        # ten times smaller predictions, and do not change which action is best.
        # This is what lesson 01 needed; on the biped it brought no clear gain,
        # and biped.SETTINGS turns it off (reward_scale = 1).
        rewards = settings.reward_scale * data.rewards
        advantages = compute_advantages(rewards, values, next_values, data.failed, data.timed_out,
                                        settings.gamma, settings.gae_lambda)
        # The score really obtained = what was expected + the surprise. The critic learns it.
        targets = advantages + values
        # Same scale at each update: mean 0, spread 1. 1e-8 avoids a division by zero.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # The order of the steps no longer matters: (steps, simulations) becomes one
    # long list. flatten(0, 1) merges the first two dimensions.
    obs, actions, old_log_probs, advantages, targets = (
        x.flatten(0, 1) for x in (data.obs, data.actions, data.log_probs, advantages, targets)
    )
    batches_used = 0
    for _ in range(settings.epochs):
        # A new random order each time: each batch mixes moments and simulations.
        order = torch.randperm(len(obs), device=obs.device)
        for batch in order.tensor_split(settings.batches):
            log_probs = log_probability(actions[batch], policy.actor(obs[batch]), policy.log_std)
            # The first batch always passes: the policy has not changed yet.
            if policy_change(log_probs, old_log_probs[batch]) > settings.max_change:
                # Too far already: skip this batch, for the actor and for the critic.
                # The next one is tried: on other observations, the policy may
                # have moved less.
                continue
            batches_used += 1
            loss_actor = actor_loss(log_probs, old_log_probs[batch], advantages[batch], settings.clip)
            loss_critic = critic_loss(policy.value(obs[batch]), targets[batch])
            # The entropy measures the amount of noise: for a bell curve, it is
            # log_std plus a constant, which changes nothing in the learning.
            entropy = policy.log_std.sum()
            loss = loss_actor + settings.value_weight * loss_critic - settings.entropy_weight * entropy
            if extra_loss is not None:
                loss = loss + extra_loss(policy, obs[batch])

            optimizer.zero_grad()  # forget the gradients of the previous batch
            loss.backward()  # compute how each weight changes the loss
            optimizer.step()  # change each weight a little, to lower the loss

    # Once per update: asking more often would make the CPU wait for the GPU.
    if not all(torch.isfinite(weights).all() for weights in policy.parameters()):
        raise TrainingDiverged("The weights of the networks are no longer numbers (nan).")
    return {
        "mean_reward": data.rewards.mean().item(),
        "failed": int(data.failed.sum()),
        "noise": policy.log_std.exp().mean().item(),
        "saturated": (data.actions.abs() > SATURATED).float().mean().item(),
        "batches_used": batches_used / (settings.epochs * settings.batches),
        "actor_loss": loss_actor.item(),  # of the last batch
        "critic_loss": loss_critic.item(),
    }


# --- The training loop -------------------------------------------------------


def train(env, settings: Settings, total_steps: int, seed: int, report: Callable[[dict], None],
          after_update: Callable[[int, Policy], None] | None = None,
          extra_loss: Callable[[Policy, torch.Tensor], torch.Tensor] | None = None) -> Policy:
    """Train a new policy for about `total_steps` actions, all simulations together.

    `report` is a function, called after each update with the numbers of the log.
    `after_update`, if given, is called after each update with its number and
    the policy as it is then: to keep the policy of an early stage.
    `extra_loss`, if given, is a function of the policy and of the observations
    of a batch, whose result is added to the loss of PPO: lesson 02 uses it to
    ask the two legs of the biped to act alike.
    """
    settings.check(env.num_envs)
    if total_steps < 1:
        raise ValueError(f"total_steps must be at least 1, not {total_steps}.")
    torch.manual_seed(seed)  # the starting weights, the noise and the order of the batches
    obs = env.reset()
    policy = Policy(env.obs_dim, env.action_dim).to(obs.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=settings.learning_rate)

    steps_per_update = env.num_envs * settings.steps_per_collection
    updates = max(1, total_steps // steps_per_update)
    for number in range(1, updates + 1):
        data, obs = collect(env, policy, obs, settings.steps_per_collection)
        numbers = update(policy, optimizer, data, settings, extra_loss)
        report({"update": number, "updates": updates, "steps": number * steps_per_update, **numbers})
        if after_update is not None:
            after_update(number, policy)
    return policy


# --- Saving and loading the weights ------------------------------------------
#
# The file is a NumPy archive (.npz): a set of named arrays. The names are
# actor_w_0 (weights of the first layer), actor_b_0 (its bias)... critic_b_2,
# and log_std. A matrix of weights is stored as (inputs, outputs), so that a
# layer is written x @ w + b. PyTorch stores the transpose: hence the .T below.


def layers(policy: Policy) -> dict[str, nn.Linear]:
    """The layers that hold weights, by name: actor_0, actor_1... critic_2."""
    return {
        f"{name}_{i}": layer
        for name, net in (("actor", policy.actor), ("critic", policy.critic))
        for i, layer in enumerate(part for part in net if isinstance(part, nn.Linear))
    }


def to_arrays(policy: Policy) -> dict[str, np.ndarray]:
    """Every weight of the policy as NumPy arrays, with the names of the file."""
    arrays = {}
    for name, layer in layers(policy).items():
        net, number = name.split("_")
        # detach: the number alone, without its gradient; cpu: NumPy cannot read the GPU.
        arrays[f"{net}_w_{number}"] = layer.weight.detach().cpu().numpy().T
        arrays[f"{net}_b_{number}"] = layer.bias.detach().cpu().numpy()
    arrays["log_std"] = policy.log_std.detach().cpu().numpy()
    return arrays


def save_policy(policy: Policy, path: Path) -> None:
    """Write the weights into a .npz file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:  # an open file: np.savez would add ".npz" to a bare name
        np.savez(file, **to_arrays(policy))


def sizes_in(file) -> dict[str, tuple[int, ...]]:
    """The name and the size of each array of an open .npz file, without reading the arrays.

    A .npz file is a zip archive of .npy files, and each one begins with a
    short header that gives its size. Reading the headers only protects from a
    file made to fill the memory: a huge array of zeros takes little room once
    compressed.
    """
    sizes = {}
    for name in file.files:
        with file.zip.open(f"{name}.npy") as array_file:
            version = np.lib.format.read_magic(array_file)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(array_file)
            elif version == (2, 0):
                shape, _, _ = np.lib.format.read_array_header_2_0(array_file)
            else:
                raise ValueError(f"unknown version {version} of the .npy format")
        sizes[name] = shape
    return sizes


def load_policy(path: Path, obs_dim: int, action_dim: int) -> Policy:
    """Read the weights of a .npz file, on the CPU, or stop with a clear message."""
    if not path.is_file():
        sys.exit(f"Weights file not found: {path}")
    policy = Policy(obs_dim, action_dim)
    expected = {name: array.shape for name, array in to_arrays(policy).items()}  # the right names and sizes
    try:
        # allow_pickle=False: the file can only hold numbers, never code to run.
        with np.load(path, allow_pickle=False) as file:
            sizes = sizes_in(file)
            # The arrays are read only once their names and sizes are known to be right.
            arrays = {name: file[name] for name in file.files} if sizes == expected else {}
    except (ValueError, OSError, EOFError, AttributeError, TypeError, KeyError, zipfile.BadZipFile) as error:
        sys.exit(f"Could not read the weights file {path}: {error}")
    if sizes != expected:
        sys.exit(f"The weights file {path} was made for another robot or another network: "
                 f"{obs_dim} observations and {action_dim} action(s) are expected.")
    if not all(np.issubdtype(array.dtype, np.floating) and np.isfinite(array).all() for array in arrays.values()):
        sys.exit(f"The weights file {path} holds values that are not numbers.")

    with torch.no_grad():  # writing weights is not learning
        for name, layer in layers(policy).items():
            net, number = name.split("_")
            layer.weight.copy_(torch.tensor(arrays[f"{net}_w_{number}"].T))
            layer.bias.copy_(torch.tensor(arrays[f"{net}_b_{number}"]))
        policy.log_std.copy_(torch.tensor(arrays["log_std"]))
    return policy
