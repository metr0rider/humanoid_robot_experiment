#!/usr/bin/env python3
"""
Entraînement PPO d'un bipède plan (MuJoCo + JAX).

Important :
- La dynamique physique est simulée par MuJoCo natif (CPU).
- Le réseau de politique et PPO utilisent JAX ; JAX peut utiliser le GPU CUDA.
- Ce premier exemple est volontairement autonome et n'utilise pas encore MJWarp.

Installation dans l'environnement jax_thor_test ou mujoco_play :
  uv pip install --python ~/venvs/jax_thor_test/bin/python mujoco numpy
  # JAX doit déjà être installé avec le plugin CUDA 13.

Exemples :
  ~/venvs/jax_thor_test/bin/python train_biped.py --steps 500000
  ~/venvs/jax_thor_test/bin/python train_biped.py --steps 2000000 --render

Le rendu ouvre une fenêtre MuJoCo. Sur une machine distante en SSH, il faut
un affichage graphique disponible (X11 forwarding ou bureau distant).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import jax
import jax.numpy as jnp


HERE = Path(__file__).resolve().parent
XML_PATH = HERE / "../models/bipede.xml"
MODEL_PATH = HERE / "biped_policy.npz"

DT = 0.005
FRAME_SKIP = 4
ACTION_DIM = 6
OBS_DIM = 17

class BipedEnv:
    """Petit environnement Gym-like, sans dépendance à Gymnasium."""

    def __init__(self, model: mujoco.MjModel, seed: int = 0):
        self.model = model
        self.data = mujoco.MjData(model)
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.max_steps = 800
        self.actuator_ids = np.arange(model.nu)

        self.joint_qpos = [
            model.joint(name).qposadr[0]
            for name in (
                "left_hip", "left_knee", "left_ankle",
                "right_hip", "right_knee", "right_ankle",
            )
        ]
        self.joint_qvel = [
            model.joint(name).dofadr[0]
            for name in (
                "left_hip", "left_knee", "left_ankle",
                "right_hip", "right_knee", "right_ankle",
            )
        ]
        self.root_x_qpos = model.joint("root_x").qposadr[0]
        self.root_z_qpos = model.joint("root_z").qposadr[0]
        self.root_pitch_qpos = model.joint("root_pitch").qposadr[0]
        self.root_x_qvel = model.joint("root_x").dofadr[0]
        self.root_z_qvel = model.joint("root_z").dofadr[0]
        self.root_pitch_qvel = model.joint("root_pitch").dofadr[0]
        self.pelvis_id = model.body("pelvis").id

        self.fall_counter = 0
        self.fall_grace_steps = 3

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.root_x_qpos] = 0.0
        self.data.qpos[self.root_z_qpos] = 0.0
        self.data.qpos[self.root_pitch_qpos] = self.rng.normal(0.0, 0.015)
        # Petite flexion initiale des genoux pour éviter une posture parfaitement rigide.
        for name, value in (
            ("left_hip", 0.03), ("left_knee", 0.12), ("left_ankle", -0.08),
            ("right_hip", -0.03), ("right_knee", 0.12), ("right_ankle", -0.08),
        ):
            self.data.qpos[self.model.joint(name).qposadr[0]] = value + self.rng.normal(0, 0.01)
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.fall_counter = 0
        return self.observe()

    def observe(self):
        q = self.data.qpos
        v = self.data.qvel
        obs = np.concatenate((
            np.array([
                self.data.xpos[self.pelvis_id][2],
                q[self.root_pitch_qpos],
                v[self.root_x_qvel],
                v[self.root_z_qvel],
                v[self.root_pitch_qvel],
            ], dtype=np.float32),
            q[self.joint_qpos].astype(np.float32),
            v[self.joint_qvel].astype(np.float32),
        ))
        return np.clip(obs, -10.0, 10.0)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        self.data.ctrl[:] = np.clip(action, -1.0, 1.0)
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs = self.observe()

        root_z = float(self.data.xpos[self.pelvis_id][2])   # hauteur absolue (≈ 0.745 au départ)
        pitch = float(self.data.qpos[self.root_pitch_qpos])
        forward_velocity = float(self.data.qvel[self.root_x_qvel])

        # Récompense : avancer, rester debout et limiter les commandes brutales.
        upright = np.exp(-3.0 * pitch * pitch)
        height = np.exp(-12.0 * (root_z - 0.745) ** 2)
        control_cost = 0.015 * float(np.sum(np.square(action)))
        reward = (upright * height * (0.5 + 1.5 * np.clip(forward_velocity, -0.5, 1.5)) - control_cost)
        pitch_rate = float(self.data.qvel[self.root_pitch_qvel])
        reward -= 0.05 * pitch_rate ** 2

        fall_condition = root_z < 0.5 or abs(pitch) > 0.7

        if fall_condition:
            self.fall_counter += 1
        else:
            self.fall_counter = 0

        fallen = self.fall_counter >= self.fall_grace_steps
        timeout = self.step_count >= self.max_steps
        done = bool(fallen or timeout)
        if fallen:
            reward -= 10.0

        info = {
            "forward_velocity": forward_velocity,
            "root_height": root_z,
            "fallen": fallen,
        }
        return obs, float(reward), done, info


def init_network(key, obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden=128):
    keys = jax.random.split(key, 6)
    dims = [obs_dim, hidden, hidden, action_dim]
    actor = []
    for i in range(3):
        scale = jnp.sqrt(2.0 / dims[i])
        w = jax.random.normal(keys[i], (dims[i], dims[i + 1])) * scale
        b = jnp.zeros((dims[i + 1],))
        actor.append((w, b))
    critic = []
    dims_v = [obs_dim, hidden, hidden, 1]
    for i in range(3):
        scale = jnp.sqrt(2.0 / dims_v[i])
        w = jax.random.normal(keys[i + 3], (dims_v[i], dims_v[i + 1])) * scale
        b = jnp.zeros((dims_v[i + 1],))
        critic.append((w, b))
    log_std = jnp.full((action_dim,), -0.5)
    return {"actor": actor, "critic": critic, "log_std": log_std}

def mlp(params, x):
    for w, b in params[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def policy_value(params, obs):
    mean = mlp(params["actor"], obs)
    value = mlp(params["critic"], obs)[..., 0]
    return mean, value


def gaussian_log_prob(mean, log_std, action):
    inv = (action - mean) / jnp.exp(log_std)
    return -0.5 * jnp.sum(inv * inv + 2.0 * log_std + jnp.log(2.0 * jnp.pi), axis=-1)


def sample_action(params, obs, key):
    mean, value = policy_value(params, obs)
    noise = jax.random.normal(key, mean.shape)
    raw_action = mean + jnp.exp(params["log_std"]) * noise
    action = jnp.tanh(raw_action)
    # PPO log-probabilité de l'action non bornée. La correction tanh est
    # omise ici et reste une approximation courante pour ce prototype.
    logp = gaussian_log_prob(mean, params["log_std"], raw_action)
    return action, raw_action, logp, value


def tree_zeros_like(tree):
    return jax.tree_util.tree_map(jnp.zeros_like, tree)

def adam_init(params):
    return (jnp.array(0, dtype=jnp.int32), tree_zeros_like(params), tree_zeros_like(params))


def adam_update(params, grads, state, lr):
    t, m, v = state
    t = t + 1
    beta1, beta2 = 0.9, 0.999
    m = jax.tree_util.tree_map(lambda a, g: beta1 * a + (1 - beta1) * g, m, grads)
    v = jax.tree_util.tree_map(lambda a, g: beta2 * a + (1 - beta2) * (g * g), v, grads)
    mhat = jax.tree_util.tree_map(lambda a: a / (1 - beta1 ** t), m)
    vhat = jax.tree_util.tree_map(lambda a: a / (1 - beta2 ** t), v)
    params = jax.tree_util.tree_map(
        lambda p, a, b: p - lr * a / (jnp.sqrt(b) + 1e-8), params, mhat, vhat
    )
    return params, (t, m, v)


def ppo_loss(params, batch, clip_eps=0.2, vf_coef=0.5, ent_coef=0.005):
    obs, raw_actions, old_logp, advantages, returns = batch
    mean, values = policy_value(params, obs)
    logp = gaussian_log_prob(mean, params["log_std"], raw_actions)
    ratio = jnp.exp(logp - old_logp)
    unclipped = ratio * advantages
    clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -jnp.mean(jnp.minimum(unclipped, clipped))
    value_loss = 0.5 * jnp.mean(jnp.square(values - returns))
    entropy = jnp.sum(params["log_std"] + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e))
    return policy_loss + vf_coef * value_loss - ent_coef * entropy


@jax.jit
def update_minibatch(params, opt_state, batch, learning_rate):
    loss, grads = jax.value_and_grad(ppo_loss)(params, batch)
    params, opt_state = adam_update(params, grads, opt_state, learning_rate)
    return params, opt_state, loss


def save_policy(params, path):
    flat = {}
    for group in ("actor", "critic"):
        for i, (w, b) in enumerate(params[group]):
            flat[f"{group}_w_{i}"] = np.asarray(w)
            flat[f"{group}_b_{i}"] = np.asarray(b)
    flat["log_std"] = np.asarray(params["log_std"])
    np.savez(path, **flat)


def load_policy(path):
    data = np.load(path)
    params = {"actor": [], "critic": [], "log_std": jnp.asarray(data["log_std"])}
    for group in ("actor", "critic"):
        for i in range(3):
            params[group].append((
                jnp.asarray(data[f"{group}_w_{i}"]),
                jnp.asarray(data[f"{group}_b_{i}"]),
            ))
    return params

def train(args):
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    envs = [BipedEnv(model, seed=args.seed + i) for i in range(args.num_envs)]

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    params = init_network(init_key)
    opt_state = adam_init(params)

    obs = np.stack([env.reset() for env in envs])
    steps_per_env = args.rollout
    batch_size = args.num_envs * steps_per_env
    updates = max(1, args.steps // batch_size)
    minibatch_size = min(args.minibatch, batch_size)

    print(f"JAX backend: {jax.default_backend()} | devices: {jax.devices()}")
    print(f"MuJoCo: {mujoco.__version__} | envs: {args.num_envs}")
    print(f"Entraînement: {updates} mises à jour, {batch_size} transitions par mise à jour")

    start = time.time()
    total_steps = 0

    for update in range(updates):
        obs_buf = np.zeros((steps_per_env, args.num_envs, OBS_DIM), np.float32)
        raw_buf = np.zeros((steps_per_env, args.num_envs, ACTION_DIM), np.float32)
        logp_buf = np.zeros((steps_per_env, args.num_envs), np.float32)
        rew_buf = np.zeros((steps_per_env, args.num_envs), np.float32)
        done_buf = np.zeros((steps_per_env, args.num_envs), np.float32)
        val_buf = np.zeros((steps_per_env, args.num_envs), np.float32)

        for t in range(steps_per_env):
            key, action_key = jax.random.split(key)
            obs_j = jnp.asarray(obs)
            actions, raw_actions, logps, values = sample_action(params, obs_j, action_key)
            actions_np = np.asarray(actions)
            obs_buf[t] = obs
            raw_buf[t] = np.asarray(raw_actions)
            logp_buf[t] = np.asarray(logps)
            val_buf[t] = np.asarray(values)

            next_obs = []
            for i, env in enumerate(envs):
                o, r, d, _ = env.step(actions_np[i])
                rew_buf[t, i] = r
                done_buf[t, i] = float(d)
                if d:
                    o = env.reset()
                next_obs.append(o)
            obs = np.stack(next_obs)
        _, last_values = policy_value(params, jnp.asarray(obs))
        last_values = np.asarray(last_values)

        advantages = np.zeros_like(rew_buf)
        last_gae = np.zeros(args.num_envs, np.float32)
        for t in reversed(range(steps_per_env)):
            if t == steps_per_env - 1:
                next_values = last_values
            else:
                next_values = val_buf[t + 1]
            nonterminal = 1.0 - done_buf[t]
            delta = rew_buf[t] + args.gamma * next_values * nonterminal - val_buf[t]
            last_gae = delta + args.gamma * args.gae_lambda * nonterminal * last_gae
            advantages[t] = last_gae
        returns = advantages + val_buf

        flat_obs = obs_buf.reshape((-1, OBS_DIM))
        flat_raw = raw_buf.reshape((-1, ACTION_DIM))
        flat_logp = logp_buf.reshape((-1,))
        flat_adv = advantages.reshape((-1,))
        flat_ret = returns.reshape((-1,))
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        key, shuffle_key = jax.random.split(key)
        indices = np.asarray(jax.random.permutation(shuffle_key, batch_size))
        losses = []
        for _ in range(args.epochs):
            for start_idx in range(0, batch_size, minibatch_size):
                idx = indices[start_idx:start_idx + minibatch_size]
                batch = (
                    jnp.asarray(flat_obs[idx]),
                    jnp.asarray(flat_raw[idx]),
                    jnp.asarray(flat_logp[idx]),
                    jnp.asarray(flat_adv[idx]),
                    jnp.asarray(flat_ret[idx]),
                )
                params, opt_state, loss = update_minibatch(
                    params, opt_state, batch, args.learning_rate
                )
                losses.append(float(loss))
        total_steps += batch_size
        if (update + 1) % args.log_interval == 0 or update == 0:
            mean_reward = float(np.mean(rew_buf))
            elapsed = time.time() - start
            print(
                f"Update {update + 1}/{updates} | steps={total_steps} "
                f"| reward moyen={mean_reward:.3f} "
                f"| loss={np.mean(losses):.3f} | temps={elapsed:.1f}s"
            )
            save_policy(params, MODEL_PATH)

    save_policy(params, MODEL_PATH)
    print(f"Politique sauvegardée : {MODEL_PATH}")
    print(f"Temps total : {time.time() - start:.1f}s")


def play(args):
    from mujoco import viewer

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} introuvable. Lance d'abord le script avec --train."
        )

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    env = BipedEnv(model, seed=args.seed)
    params = load_policy(MODEL_PATH)
    obs = env.reset()
    
    print("Ouverture du visualiseur MuJoCo. Ferme la fenêtre pour quitter.")
    with viewer.launch_passive(model, env.data) as view:
        while view.is_running():
            mean, _ = policy_value(params, jnp.asarray(obs[None, :]))
            action = np.asarray(jnp.tanh(mean[0]))
            obs, reward, done, info = env.step(action)
            if done:
                obs = env.reset()
            view.sync()
            time.sleep(FRAME_SKIP * DT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="entraîner le bipède")
    parser.add_argument("--render", action="store_true", help="afficher la marche après entraînement")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if not XML_PATH.exists():
        raise FileNotFoundError(f"Fichier XML absent : {XML_PATH}")

    if args.train or not MODEL_PATH.exists():
        train(args)
    if args.render:
        play(args)

if __name__ == "__main__":
    main()