"""Common evaluator for options A and B: native MuJoCo (CPU, float64), 10 episodes, seeds 0 to 9, deterministic policy.

Reads the actor of a .npz policy (format of option A, D-005); the action is tanh(mean), as both trainings use.
Reset, fall rule and episode length are those of scripts/train_biped.py (NativeBiped), up to 800 steps = 16 s.
"""
import sys

import mujoco
import numpy as np

from pathlib import Path
XML = str(next(p for p in Path(__file__).resolve().parents if (p / "models" / "bipede.xml").exists()) / "models" / "bipede.xml")
FRAME_SKIP, MAX_STEPS, FALL_GRACE_STEPS = 4, 800, 3
JOINTS = ("left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle")
RESET_JOINTS = np.array([0.03, 0.12, -0.08, -0.03, 0.12, -0.08])


def load_model():
    m = mujoco.MjModel.from_xml_path(XML)
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.iterations = 10
    m.opt.ls_iterations = 10
    return m


def actor(path):
    p = np.load(path)
    layers = [(p[f"actor_w_{i}"], p[f"actor_b_{i}"]) for i in range(3)]

    def act(obs):
        x = obs
        for w, b in layers[:-1]:
            x = np.tanh(x @ w + b)
        w, b = layers[-1]
        return np.tanh(x @ w + b)
    return act


def episode(m, act, seed):
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    jq = [m.joint(n).qposadr[0] for n in JOINTS]
    jv = [m.joint(n).dofadr[0] for n in JOINTS]
    xq, xv = m.joint("root_x").qposadr[0], m.joint("root_x").dofadr[0]
    zq, zv = m.joint("root_z").qposadr[0], m.joint("root_z").dofadr[0]
    pq, pv = m.joint("root_pitch").qposadr[0], m.joint("root_pitch").dofadr[0]
    z0 = m.body("pelvis").pos[2]
    d.qpos[pq] = rng.normal(0.0, 0.015)
    d.qpos[jq] = RESET_JOINTS + rng.normal(0, 0.01, 6)
    mujoco.mj_forward(m, d)
    x_start, fall_counter, ret = d.qpos[xq], 0, 0.0
    for t in range(1, MAX_STEPS + 1):
        q, v = d.qpos, d.qvel
        obs = np.clip(np.concatenate([[z0 + q[zq], q[pq], v[xv], v[zv], v[pv]], q[jq], v[jv]]), -10, 10)
        action = np.clip(act(obs.astype(np.float32)), -1, 1)
        d.ctrl[:] = action
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(m, d)
        z, pitch = z0 + d.qpos[zq], d.qpos[pq]
        # Same reward as the training (scripts/train_biped.py), to report the return of each episode.
        ret += (np.exp(-3 * pitch**2) * np.exp(-12 * (z - 0.745) ** 2) * (0.5 + 1.5 * np.clip(d.qvel[xv], -0.5, 1.5))
                - 0.015 * np.sum(action**2) - 0.05 * d.qvel[pv] ** 2)
        fall = (z < 0.5) or abs(pitch) > 0.7
        fall_counter = fall_counter + 1 if fall else 0
        if fall_counter >= FALL_GRACE_STEPS:
            ret -= 10.0
            break
    duration = t * FRAME_SKIP * m.opt.timestep
    return fall_counter >= FALL_GRACE_STEPS, t, (d.qpos[xq] - x_start) / duration, ret


def main():
    m = load_model()
    for path in sys.argv[1:]:
        act = actor(path)
        res = [episode(m, act, s) for s in range(10)]
        falls = sum(r[0] for r in res)
        lengths = [r[1] for r in res]
        speeds = [r[2] for r in res]
        returns = [r[3] for r in res]
        print(f"{path}: falls {falls}/10 | mean length {np.mean(lengths):.0f} steps ({np.mean(lengths) * 0.02:.1f} s) "
              f"| mean forward speed {np.mean(speeds):.3f} m/s (min {min(speeds):.3f}, max {max(speeds):.3f}) "
              f"| mean return {np.mean(returns):.1f} (min {min(returns):.1f}, max {max(returns):.1f})")


if __name__ == "__main__":
    main()
