#!/usr/bin/env python3
# Option A of documentation/features/choix-pile.md: a copy of scripts/train_biped.py (French comments kept from
# the original). Changes: model found from this file, policy written to $POLICY_OUT (refused if it exists),
# JAX peak memory printed, TORCH_INIT=1 for PyTorch's default initialization, MJX_IMPL=warp for MJX's Warp
# implementation (fails with UnexpectedTracerError, see results/a_mjx_warp_error.txt).
"""
Entraînement PPO d'un bipède plan (MuJoCo MJX + JAX).
 
Différences avec la version MuJoCo native :
- La physique tourne avec MJX, donc sur le GPU, avec des milliers
  d'environnements en parallèle (jax.vmap).
- L'environnement (reset / step / récompense / chute) est écrit en fonctions
  JAX pures. La remise à zéro des épisodes terminés est faite dans le step.
- La collecte (lax.scan), le GAE et la mise à jour PPO sont compilés (jit) :
  plus aucun aller-retour CPU <-> GPU pendant l'entraînement.
- MuJoCo natif n'est utilisé que pour l'affichage (--render).
 
Installation :
  uv pip install --python ~/venvs/jax_thor_test/bin/python mujoco mujoco-mjx numpy
  # JAX doit déjà être installé avec le plugin CUDA.
 
Exemples :
  ~/venvs/jax_thor_test/bin/python train_biped.py --train --steps 20000000
  ~/venvs/jax_thor_test/bin/python train_biped.py --render
"""
 
from __future__ import annotations
 
import argparse
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple
 
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx
 
 
HERE = Path(__file__).resolve().parent
XML_PATH = next(p for p in Path(__file__).resolve().parents if (p / "models" / "bipede.xml").exists()) / "models" / "bipede.xml"
import os
MODEL_PATH = Path(os.environ["POLICY_OUT"])
if MODEL_PATH.exists() and "--train" in __import__("sys").argv:
    raise SystemExit(f"Refusing to overwrite {MODEL_PATH}")
 
DT = 0.005
FRAME_SKIP = 4
ACTION_DIM = 6
OBS_DIM = 17
 
MAX_STEPS = 800
FALL_GRACE_STEPS = 3
TARGET_HEIGHT = 0.745
 
JOINT_NAMES = (
    "left_hip", "left_knee", "left_ankle",
    "right_hip", "right_knee", "right_ankle",
)
# Posture initiale (même valeurs que la version native).
RESET_JOINTS = np.array([0.03, 0.12, -0.08, -0.03, 0.12, -0.08], np.float32)
 
 
# --------------------------------------------------------------------------
# Modèle et indices
# --------------------------------------------------------------------------
 
def load_model() -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    # RK4 coûte 4 évaluations de dynamique par sous-pas, ce qui est cher sur GPU.
    # implicitfast est stable avec l'amortissement de tes articulations.
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # MJX utilise des boucles de longueur fixe pour le solveur de contact :
    # quelques itérations suffisent pour un bipède et accélèrent beaucoup.
    model.opt.iterations = 10
    model.opt.ls_iterations = 10
    return model
 
 
class Ids(NamedTuple):
    joint_qpos: np.ndarray
    joint_qvel: np.ndarray
    x_qvel: int
    z_qpos: int
    z_qvel: int
    pitch_qpos: int
    pitch_qvel: int
    pelvis_z0: float
 
 
def get_ids(model: mujoco.MjModel) -> Ids:
    return Ids(
        joint_qpos=np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES]),
        joint_qvel=np.array([model.joint(n).dofadr[0] for n in JOINT_NAMES]),
        x_qvel=int(model.joint("root_x").dofadr[0]),
        z_qpos=int(model.joint("root_z").qposadr[0]),
        z_qvel=int(model.joint("root_z").dofadr[0]),
        pitch_qpos=int(model.joint("root_pitch").qposadr[0]),
        pitch_qvel=int(model.joint("root_pitch").dofadr[0]),
        # Le bassin est enfant direct du monde : sa hauteur absolue vaut
        # pos_z + déplacement de l'articulation slide root_z.
        pelvis_z0=float(model.body("pelvis").pos[2]),
    )
 
 
# --------------------------------------------------------------------------
# Environnement MJX (fonctions pures, vectorisées avec vmap)
# --------------------------------------------------------------------------
 
class EnvState(NamedTuple):
    data: mjx.Data
    step_count: jax.Array
    fall_counter: jax.Array
    key: jax.Array
 
 
class MjxBiped:
    def __init__(self, mj_model: mujoco.MjModel):
        impl = os.environ.get("MJX_IMPL", "jax")
        self.mj_model = mj_model
        self.mjx_model = mjx.put_model(mj_model, impl=impl)
        self.template = mjx.make_data(mj_model, impl=impl) if impl == "jax" else mjx.make_data(mj_model, impl=impl, naconmax=int(os.environ.get("NACONMAX", "16")), njmax=64)
        self.qpos0 = jnp.asarray(mj_model.qpos0, dtype=jnp.float32)
        self.ids = get_ids(mj_model)
 
    def _obs(self, data: mjx.Data) -> jax.Array:
        i = self.ids
        q, v = data.qpos, data.qvel
        root = jnp.stack([
            i.pelvis_z0 + q[i.z_qpos],
            q[i.pitch_qpos],
            v[i.x_qvel],
            v[i.z_qvel],
            v[i.pitch_qvel],
        ])
        obs = jnp.concatenate([root, q[i.joint_qpos], v[i.joint_qvel]])
        return jnp.clip(obs, -10.0, 10.0).astype(jnp.float32)
 
    def reset(self, key, data=None):
        i = self.ids
        key, k_pitch, k_joints = jax.random.split(key, 3)
        qpos = self.qpos0
        qpos = qpos.at[i.pitch_qpos].set(0.015 * jax.random.normal(k_pitch))
        qpos = qpos.at[i.joint_qpos].set(
            RESET_JOINTS + 0.01 * jax.random.normal(k_joints, (ACTION_DIM,))
        )
        # Pas de mjx.forward ici : mjx.step recalcule tout, et l'observation
        # ne lit que qpos / qvel.
        if self.mjx_model.impl.value == "jax":
            data = self.template.replace(qpos=qpos, qvel=jnp.zeros_like(self.template.qvel))
        elif data is None:  # Warp implementation, first reset: template made outside any transformation
            data = self.template.replace(qpos=qpos, qvel=jnp.zeros_like(self.template.qvel))
        else:  # Warp implementation, reset inside step: reuse the current data (creating data there fails)
            data = data.replace(qpos=qpos, qvel=jnp.zeros_like(data.qvel))
        state = EnvState(data, jnp.int32(0), jnp.int32(0), key)
        return state, self._obs(data)
 
    def step(self, state: EnvState, action):
        i = self.ids
        action = jnp.clip(action, -1.0, 1.0)
        data = state.data.replace(ctrl=action)
        if self.mjx_model.impl.value == "jax":
            data = jax.lax.fori_loop(
                0, FRAME_SKIP, lambda _, d: mjx.step(self.mjx_model, d), data
            )
        else:  # Warp implementation: unrolled loop (a fori_loop under vmap leaks a tracer)
            for _ in range(FRAME_SKIP):
                data = mjx.step(self.mjx_model, data)
 
        q, v = data.qpos, data.qvel
        root_z = i.pelvis_z0 + q[i.z_qpos]
        pitch = q[i.pitch_qpos]
        forward_velocity = v[i.x_qvel]
        pitch_rate = v[i.pitch_qvel]
 
        upright = jnp.exp(-3.0 * pitch * pitch)
        height = jnp.exp(-12.0 * (root_z - TARGET_HEIGHT) ** 2)
        control_cost = 0.015 * jnp.sum(jnp.square(action))
        reward = (
            upright * height * (0.5 + 1.5 * jnp.clip(forward_velocity, -0.5, 1.5))
            - control_cost
            - 0.05 * pitch_rate ** 2
        )
 
        fall_condition = (root_z < 0.5) | (jnp.abs(pitch) > 0.7)
        fall_counter = jnp.where(fall_condition, state.fall_counter + 1, 0)
        fallen = fall_counter >= FALL_GRACE_STEPS
        # Sécurité : une simulation qui diverge (NaN) termine l'épisode.
        diverged = ~(jnp.all(jnp.isfinite(q)) & jnp.all(jnp.isfinite(v)))
        step_count = state.step_count + 1
        done = fallen | diverged | (step_count >= MAX_STEPS)
        reward = jnp.where(fallen | diverged, reward - 10.0, reward)
        reward = jnp.nan_to_num(reward, nan=-10.0)
 
        obs = jnp.nan_to_num(self._obs(data))
        new_state = EnvState(data, step_count, fall_counter, state.key)
 
        # Auto-reset : si l'épisode est fini, on repart d'un état initial.
        reset_state, reset_obs = self.reset(state.key, None if self.mjx_model.impl.value == "jax" else data)
        state = jax.tree_util.tree_map(
            lambda a, b: jnp.where(done, b, a), new_state, reset_state
        )
        obs = jnp.where(done, reset_obs, obs)
        return state, obs, reward.astype(jnp.float32), done
 
 
# --------------------------------------------------------------------------
# Réseau, PPO (identique à la version précédente)
# --------------------------------------------------------------------------
 
def init_network(key, obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden=128):
    if os.environ.get("TORCH_INIT"):
        return init_network_torch_like(key, obs_dim, action_dim, hidden)
    return init_network_he(key, obs_dim, action_dim, hidden)


def init_network_torch_like(key, obs_dim, action_dim, hidden):
    """Test of the review: PyTorch's default Linear initialization, U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for W and b."""
    keys = jax.random.split(key, 12)
    params = {"log_std": jnp.full((action_dim,), -0.5)}
    for g, (dims, k0) in {"actor": ([obs_dim, hidden, hidden, action_dim], 0), "critic": ([obs_dim, hidden, hidden, 1], 6)}.items():
        layers = []
        for i in range(3):
            bound = 1.0 / jnp.sqrt(dims[i])
            w = jax.random.uniform(keys[k0 + 2 * i], (dims[i], dims[i + 1]), minval=-bound, maxval=bound)
            b = jax.random.uniform(keys[k0 + 2 * i + 1], (dims[i + 1],), minval=-bound, maxval=bound)
            layers.append((w, b))
        params[g] = layers
    return params


def init_network_he(key, obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden=128):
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
    # Log-probabilité de l'action non bornée (correction tanh omise, comme avant).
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
 
 
# --------------------------------------------------------------------------
# Collecte, GAE et mise à jour : tout est compilé
# --------------------------------------------------------------------------
 
def make_rollout(env: MjxBiped, steps_per_env: int):
    v_step = jax.vmap(env.step)
 
    @jax.jit
    def rollout(params, env_state, obs, key):
        def one_step(carry, _):
            env_state, obs, key = carry
            key, action_key = jax.random.split(key)
            action, raw, logp, value = sample_action(params, obs, action_key)
            env_state, next_obs, reward, done = v_step(env_state, action)
            out = (obs, raw, logp, reward, done.astype(jnp.float32), value)
            return (env_state, next_obs, key), out
 
        (env_state, obs, key), traj = jax.lax.scan(
            one_step, (env_state, obs, key), None, length=steps_per_env
        )
        _, last_value = policy_value(params, obs)
        return env_state, obs, key, traj, last_value
 
    return rollout
 
 
@jax.jit
def prepare_batch(traj, last_value, gamma, gae_lambda):
    obs, raw, logp, rew, done, val = traj  # (T, N, ...)
    next_values = jnp.concatenate([val[1:], last_value[None]], axis=0)
    nonterminal = 1.0 - done
    delta = rew + gamma * next_values * nonterminal - val
 
    def gae_step(last_gae, x):
        d, nt = x
        last_gae = d + gamma * gae_lambda * nt * last_gae
        return last_gae, last_gae
 
    _, adv = jax.lax.scan(
        gae_step, jnp.zeros_like(last_value), (delta, nonterminal), reverse=True
    )
    ret = adv + val
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    flat = lambda x: x.reshape((-1,) + x.shape[2:])
    return (flat(obs), flat(raw), flat(logp), flat(adv), flat(ret))
 
 
@partial(jax.jit, static_argnames=("epochs", "minibatch_size"))
def ppo_update(params, opt_state, batch, key, learning_rate, epochs, minibatch_size):
    batch_size = batch[0].shape[0]
    n_mb = batch_size // minibatch_size
 
    def epoch_fn(carry, _):
        params, opt_state, key = carry
        key, perm_key = jax.random.split(key)
        perm = jax.random.permutation(perm_key, batch_size)
        perm = perm[: n_mb * minibatch_size].reshape(n_mb, minibatch_size)
 
        def mb_fn(carry, idx):
            params, opt_state = carry
            mb = tuple(x[idx] for x in batch)
            loss, grads = jax.value_and_grad(ppo_loss)(params, mb)
            params, opt_state = adam_update(params, grads, opt_state, learning_rate)
            return (params, opt_state), loss
 
        (params, opt_state), losses = jax.lax.scan(mb_fn, (params, opt_state), perm)
        return (params, opt_state, key), losses.mean()
 
    (params, opt_state, key), losses = jax.lax.scan(
        epoch_fn, (params, opt_state, key), None, length=epochs
    )
    return params, opt_state, key, losses.mean()
 
 
# --------------------------------------------------------------------------
# Sauvegarde / chargement (même format que la version native)
# --------------------------------------------------------------------------
 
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
 
 
# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------
 
def train(args):
    mj_model = load_model()
    env = MjxBiped(mj_model)
    rollout = make_rollout(env, args.rollout)
 
    key = jax.random.PRNGKey(args.seed)
    key, init_key, env_key = jax.random.split(key, 3)
    params = init_network(init_key)
    opt_state = adam_init(params)
 
    env_state, obs = jax.jit(jax.vmap(env.reset))(jax.random.split(env_key, args.num_envs))
 
    batch_size = args.num_envs * args.rollout
    updates = max(1, args.steps // batch_size)
    minibatch_size = min(args.minibatch, batch_size)
 
    print(f"JAX backend: {jax.default_backend()} | devices: {jax.devices()}")
    print(f"MuJoCo: {mujoco.__version__} | envs MJX: {args.num_envs}")
    print(f"Entraînement: {updates} mises à jour, {batch_size} transitions par mise à jour")
    print("La première mise à jour inclut la compilation XLA (peut prendre une minute).")
 
    start = time.time()
    t_log = start
    steps_since_log = 0
    total_steps = 0
 
    for update in range(updates):
        env_state, obs, key, traj, last_value = rollout(params, env_state, obs, key)
        batch = prepare_batch(traj, last_value, args.gamma, args.gae_lambda)
        params, opt_state, key, loss = ppo_update(
            params, opt_state, batch, key, args.learning_rate,
            epochs=args.epochs, minibatch_size=minibatch_size,
        )
        total_steps += batch_size
        steps_since_log += batch_size
 
        if (update + 1) % args.log_interval == 0 or update == 0:
            _, _, _, rew, done, _ = traj
            mean_reward = float(rew.mean())
            done_rate = float(done.mean())
            ep_len = 1.0 / done_rate if done_rate > 0 else float("inf")
            now = time.time()
            sps = steps_since_log / max(now - t_log, 1e-9)
            print(
                f"Update {update + 1}/{updates} | steps={total_steps} "
                f"| reward moyen={mean_reward:.3f} | longueur ép.≈{ep_len:.0f} "
                f"| loss={float(loss):.3f} | {sps:,.0f} pas/s | temps={now - start:.1f}s"
            )
            t_log, steps_since_log = now, 0
            save_policy(params, MODEL_PATH)
 
    save_policy(params, MODEL_PATH)
    print(f"Politique sauvegardée : {MODEL_PATH}")
    print(f"Temps total : {time.time() - start:.1f}s")
    stats = jax.devices()[0].memory_stats() or {}
    print(f"GPU peak memory (JAX): {stats.get('peak_bytes_in_use', 0) / 2**20:.0f} MiB")
 
 
# --------------------------------------------------------------------------
# Lecture : MuJoCo natif + viewer (MJX ne sait pas afficher)
# --------------------------------------------------------------------------
 
class NativeBiped:
    """Même reset / observation / condition de chute que l'env MJX, en natif."""
 
    def __init__(self, model, seed=0):
        self.model = model
        self.data = mujoco.MjData(model)
        self.rng = np.random.default_rng(seed)
        self.ids = get_ids(model)
        self.step_count = 0
        self.fall_counter = 0
 
    def observe(self):
        i = self.ids
        q, v = self.data.qpos, self.data.qvel
        root = np.array([
            i.pelvis_z0 + q[i.z_qpos], q[i.pitch_qpos],
            v[i.x_qvel], v[i.z_qvel], v[i.pitch_qvel],
        ], dtype=np.float32)
        obs = np.concatenate((root, q[i.joint_qpos].astype(np.float32),
                              v[i.joint_qvel].astype(np.float32)))
        return np.clip(obs, -10.0, 10.0)
 
    def reset(self):
        i = self.ids
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[i.pitch_qpos] = self.rng.normal(0.0, 0.015)
        self.data.qpos[i.joint_qpos] = RESET_JOINTS + self.rng.normal(0, 0.01, ACTION_DIM)
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.fall_counter = 0
        return self.observe()
 
    def step(self, action):
        i = self.ids
        self.data.ctrl[:] = np.clip(action, -1.0, 1.0)
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        root_z = i.pelvis_z0 + self.data.qpos[i.z_qpos]
        pitch = self.data.qpos[i.pitch_qpos]
        if root_z < 0.5 or abs(pitch) > 0.7:
            self.fall_counter += 1
        else:
            self.fall_counter = 0
        done = self.fall_counter >= FALL_GRACE_STEPS or self.step_count >= MAX_STEPS
        return self.observe(), bool(done)
 
 
def play(args):
    from mujoco import viewer
 
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} introuvable. Lance d'abord le script avec --train."
        )
 
    model = load_model()
    env = NativeBiped(model, seed=args.seed)
    params = load_policy(MODEL_PATH)
    act = jax.jit(lambda p, o: jnp.tanh(mlp(p["actor"], o)))
    obs = env.reset()
 
    print("Ouverture du visualiseur MuJoCo. Ferme la fenêtre pour quitter.")
    with viewer.launch_passive(model, env.data) as view:
        while view.is_running():
            action = np.asarray(act(params, jnp.asarray(obs)))
            obs, done = env.step(action)
            if done:
                obs = env.reset()
            view.sync()
            time.sleep(FRAME_SKIP * DT)
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="entraîner le bipède")
    parser.add_argument("--render", action="store_true", help="afficher la marche après entraînement")
    parser.add_argument("--steps", type=int, default=20_000_000)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout", type=int, default=64)
    parser.add_argument("--minibatch", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=5)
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
 