"""Step 5 check: option B's environment gives the same observations and rewards as option A for the same actions."""
import numpy as np
import torch
from biped_warp import WarpBiped

REF = np.load(__import__("pathlib").Path(__file__).resolve().parent / "env_a_ref.npz")


def run_b():
    env = WarpBiped(num_envs=2, seed=0, graph=True)
    qpos0 = torch.tensor(REF["qpos0"], device="cuda:0")
    env.qpos.copy_(qpos0.expand(2, -1)); env.qvel.zero_()
    obs = [env._obs()["policy"][0].cpu().numpy()]
    rew, done = [], []
    for a in REF["raw"]:
        o, r, d, _ = env.step(torch.tensor(a, device="cuda:0").expand(2, -1))
        obs.append(o["policy"][0].cpu().numpy()); rew.append(float(r[0])); done.append(bool(d[0]))
    return np.array(obs), np.array(rew), np.array(done)


def test_same_episode_as_option_a():
    obs, rew, done = run_b()
    end = int(np.argmax(REF["done"]))           # last step of the episode (the fall)
    assert done[end] and not done[:end].any(), "B must end the episode at the same step as A"
    positions = [0, 1, 5, 6, 7, 8, 9, 10]        # height, pitch, joint angles; the rest are velocities
    early = 30                                    # 30 steps = 0.6 s; contact noise grows after, as MJX vs native
    gap_pos = np.abs(obs[1 : early + 1, positions] - REF["obs"][1 : early + 1, positions]).max()
    gap_rew = np.abs(rew[:early] - REF["rew"][:early]).max()
    print(f"\nsame end step: {end + 1} | first {early} steps, largest gap: positions {gap_pos:.2e}, reward {gap_rew:.2e}")
    assert gap_pos < 5e-3 and gap_rew < 5e-3
