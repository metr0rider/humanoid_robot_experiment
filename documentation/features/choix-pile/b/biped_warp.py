"""Option B: the biped of scripts/train_biped.py, simulated with MuJoCo Warp, seen by PyTorch, trained with RSL-RL.

Same model and solver settings (D-003), observation, reward, fall rule, episode length and action squashing (tanh)
as option A. Differences, on purpose or forced, are listed in documentation/features/choix-pile.md.
"""
from __future__ import annotations

import argparse
import os
import time

import mujoco
import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw
from tensordict import TensorDict

from pathlib import Path
XML = str(next(p for p in Path(__file__).resolve().parents if (p / "models" / "bipede.xml").exists()) / "models" / "bipede.xml")
FRAME_SKIP = 4
ACTION_DIM = 6
MAX_STEPS = 800
FALL_GRACE_STEPS = 3
TARGET_HEIGHT = 0.745
JOINT_NAMES = ("left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle")
RESET_JOINTS = [0.03, 0.12, -0.08, -0.03, 0.12, -0.08]


def load_model() -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(XML)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = 10
    model.opt.ls_iterations = 10
    return model


class WarpBiped:
    """Vectorized biped for RSL-RL: every array lives on the GPU, shared between Warp and PyTorch."""

    def __init__(self, num_envs: int, seed: int, device: str = "cuda:0", graph: bool = True):
        self.num_envs, self.num_actions, self.device = num_envs, ACTION_DIM, device
        self.max_episode_length = MAX_STEPS
        self.cfg = {"num_envs": num_envs}
        self.gen = torch.Generator(device=device).manual_seed(seed)

        mjm = load_model()
        names = [mjm.joint(n).name for n in JOINT_NAMES]  # fails loudly if a joint is missing
        assert len(names) == ACTION_DIM
        self.jq = torch.tensor([mjm.joint(n).qposadr[0] for n in JOINT_NAMES], device=device)
        self.jv = torch.tensor([mjm.joint(n).dofadr[0] for n in JOINT_NAMES], device=device)
        self.x_v = int(mjm.joint("root_x").dofadr[0])
        self.x_q = int(mjm.joint("root_x").qposadr[0])
        self.z_q, self.z_v = int(mjm.joint("root_z").qposadr[0]), int(mjm.joint("root_z").dofadr[0])
        self.p_q, self.p_v = int(mjm.joint("root_pitch").qposadr[0]), int(mjm.joint("root_pitch").dofadr[0])
        self.pelvis_z0 = float(mjm.body("pelvis").pos[2])
        self.reset_joints = torch.tensor(RESET_JOINTS, device=device)

        wp.init()
        # CUDA graphs cannot be captured on the default stream: PyTorch and Warp both use one new stream.
        torch.cuda.set_stream(torch.cuda.Stream(device=device))
        self.stream = wp.stream_from_torch(torch.cuda.current_stream())
        self.m = mjw.put_model(mjm)
        # The D-003 line search saturates on the biped (MJX too, silently): keep the setting, silence the print.
        self.m.opt.warn_overflow &= ~mjw.OverflowType.LS_ITERATIONS
        self.d = mjw.make_data(mjm, nworld=num_envs)
        self.qpos, self.qvel = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.qpos0 = torch.tensor(mjm.qpos0, dtype=torch.float32, device=device)

        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.fall_counter = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.reset_mask = wp.zeros(num_envs, dtype=bool, device=device)
        self.reset_mask_t = wp.to_torch(self.reset_mask)

        self.graph = None
        if graph:  # record the FRAME_SKIP physics steps once, replay them as one CUDA graph
            with wp.ScopedStream(self.stream):
                self._physics()  # compile the kernels before capture
                with wp.ScopedCapture() as capture:
                    self._physics()
            self.graph = capture.graph
        self._reset(torch.ones(num_envs, dtype=torch.bool, device=device))
        self.obs = self._obs()

    def _physics(self):
        for _ in range(FRAME_SKIP):
            mjw.step(self.m, self.d)

    def _obs(self) -> TensorDict:
        q, v = self.qpos, self.qvel
        root = torch.stack([self.pelvis_z0 + q[:, self.z_q], q[:, self.p_q], v[:, self.x_v], v[:, self.z_v], v[:, self.p_v]], 1)
        obs = torch.cat([root, q[:, self.jq], v[:, self.jv]], 1).clamp(-10.0, 10.0)
        return TensorDict({"policy": torch.nan_to_num(obs)}, batch_size=[self.num_envs])

    def _reset(self, mask: torch.Tensor):
        self.reset_mask_t.copy_(mask)
        with wp.ScopedStream(self.stream):
            mjw.reset_data(self.m, self.d, reset=self.reset_mask)
        n = self.num_envs
        qpos = self.qpos0.expand(n, -1).clone()
        qpos[:, self.p_q] = 0.015 * torch.randn(n, device=self.device, generator=self.gen)
        qpos[:, self.jq] = self.reset_joints + 0.01 * torch.randn(n, ACTION_DIM, device=self.device, generator=self.gen)
        m = mask[:, None]
        self.qpos.copy_(torch.where(m, qpos, self.qpos))
        self.qvel.copy_(torch.where(m, torch.zeros_like(self.qvel), self.qvel))
        self.episode_length_buf[mask] = 0
        self.fall_counter[mask] = 0

    def get_observations(self) -> TensorDict:
        return self.obs

    def step(self, raw_actions: torch.Tensor):
        action = torch.tanh(raw_actions)  # same squashing as option A (log-probability taken before tanh)
        self.ctrl.copy_(action.clamp(-1.0, 1.0))
        if self.graph is not None:
            wp.capture_launch(self.graph, stream=self.stream)
        else:
            with wp.ScopedStream(self.stream):
                self._physics()

        q, v = self.qpos, self.qvel
        root_z = self.pelvis_z0 + q[:, self.z_q]
        pitch = q[:, self.p_q]
        upright = torch.exp(-3.0 * pitch * pitch)
        height = torch.exp(-12.0 * (root_z - TARGET_HEIGHT) ** 2)
        reward = (upright * height * (0.5 + 1.5 * v[:, self.x_v].clamp(-0.5, 1.5))
                  - 0.015 * action.square().sum(1) - 0.05 * v[:, self.p_v] ** 2)

        fall = (root_z < 0.5) | (pitch.abs() > 0.7)
        self.fall_counter = torch.where(fall, self.fall_counter + 1, torch.zeros_like(self.fall_counter))
        fallen = self.fall_counter >= FALL_GRACE_STEPS
        diverged = ~(torch.isfinite(q).all(1) & torch.isfinite(v).all(1))
        self.episode_length_buf += 1
        done = fallen | diverged | (self.episode_length_buf >= MAX_STEPS)
        reward = torch.where(fallen | diverged, reward - 10.0, reward)
        reward = torch.nan_to_num(reward, nan=-10.0)

        if done.any():
            self._reset(done)
        self.obs = self._obs()
        # No "time_outs" in extras: like option A, the end by time limit is treated as a terminal state.
        return self.obs, reward, done.long(), {}


def train_cfg(args) -> dict:
    """RSL-RL settings set as close as possible to the defaults of scripts/train_biped.py."""
    mlp = {"class_name": "MLPModel", "hidden_dims": [128, 128], "activation": "tanh", "obs_normalization": False}
    return {
        "num_steps_per_env": args.rollout,
        "save_interval": 10**9,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "actor": {**mlp, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": float(np.exp(-0.5)), "std_type": "log"}},
        "critic": dict(mlp),
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": args.epochs,
            "num_mini_batches": args.num_envs * args.rollout // args.minibatch,
            "clip_param": 0.2, "gamma": args.gamma, "lam": args.gae_lambda, "value_loss_coef": 0.5,
            "entropy_coef": 0.005, "learning_rate": args.learning_rate, "max_grad_norm": 1e9,
            "use_clipped_value_loss": False, "schedule": "fixed",
        },
    }


def export_npz(runner, path):
    """Save the actor only, with the actor key names of option A's .npz (D-005): enough for evaluate.py.

    No critic and no log_std: scripts/train_biped.py's load_policy cannot read this file (full export: port task).
    """
    linears = [mod for mod in runner.alg.get_policy().mlp if isinstance(mod, torch.nn.Linear)]
    flat = {}
    for i, lin in enumerate(linears):
        flat[f"actor_w_{i}"] = lin.weight.detach().cpu().numpy().T
        flat[f"actor_b_{i}"] = lin.bias.detach().cpu().numpy()
    np.savez(path, **flat)


def main():
    from rsl_rl.runners import OnPolicyRunner

    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20_000_000)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--log-interval", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not args.out.endswith(".npz"):  # np.savez adds ".npz": check the file that will really be written
        args.out += ".npz"
    if os.path.exists(args.out):
        raise SystemExit(f"Refusing to overwrite {args.out}")

    torch.manual_seed(args.seed)
    start = time.time()
    env = WarpBiped(args.num_envs, args.seed)
    runner = OnPolicyRunner(env, train_cfg(args), log_dir=None, device="cuda:0")
    batch = args.num_envs * args.rollout
    updates = max(1, args.steps // batch)
    print(f"torch {torch.__version__} | warp {wp.__version__} | mujoco {mujoco.__version__} | envs {args.num_envs}", flush=True)
    print(f"Training: {updates} updates, {batch} transitions per update (setup {time.time() - start:.1f} s)", flush=True)

    # Same progress line as option A: mean reward per step and episode length over the last rollout.
    step = env.step
    total, t_log, steps_since = 0, time.time(), 0
    rew_sum = torch.zeros((), device="cuda:0")
    done_sum = torch.zeros((), device="cuda:0")

    def tracked_step(a):
        nonlocal rew_sum, done_sum
        obs, r, d, extras = step(a)
        rew_sum += r.mean()
        done_sum += d.float().mean()
        return obs, r, d, extras

    env.step = tracked_step
    start = time.time()
    for update in range(updates):
        rew_sum.zero_(); done_sum.zero_()
        runner.learn(num_learning_iterations=1)
        total += batch; steps_since += batch
        if (update + 1) % args.log_interval == 0 or update == 0:
            mean_reward = float(rew_sum) / args.rollout
            done_rate = float(done_sum) / args.rollout
            ep_len = 1.0 / done_rate if done_rate > 0 else float("inf")
            now = time.time()
            print(f"Update {update + 1}/{updates} | steps={total} | mean reward={mean_reward:.3f} | episode length≈{ep_len:.0f} "
                  f"| {steps_since / max(now - t_log, 1e-9):,.0f} steps/s | time={now - start:.1f}s", flush=True)
            t_log, steps_since = now, 0
    export_npz(runner, args.out)
    print(f"Policy saved: {args.out}")
    print(f"Total time: {time.time() - start:.1f}s")
    print(f"GPU peak memory (PyTorch allocator only): {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print(f"Warp memory pool high: {wp.get_mempool_used_mem_high('cuda:0') / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
