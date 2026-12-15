"""Record option A's environment on a fixed action sequence (run in jax_thor_test)."""
import sys
import jax, jax.numpy as jnp, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a"))
import os; os.environ.setdefault("POLICY_OUT", "/dev/null")
import train_biped_a as A
env = A.MjxBiped(A.load_model())
state, obs0 = env.reset(jax.random.PRNGKey(3))
raw = np.random.default_rng(0).normal(0, 0.6, (60, A.ACTION_DIM)).astype(np.float32)
step = jax.jit(env.step)
obs, rew, done = [np.asarray(obs0)], [], []
for a in raw:
    state, o, r, d = step(state, jnp.tanh(a))
    obs.append(np.asarray(o)); rew.append(float(r)); done.append(bool(d))
np.savez(Path(__file__).resolve().parent / "env_a_ref.npz", qpos0=np.asarray(env.reset(jax.random.PRNGKey(3))[0].data.qpos), raw=raw, obs=np.array(obs), rew=np.array(rew), done=np.array(done))
print("A: steps until done:", (done.index(True) + 1) if True in done else "none", "| reward sum", sum(rew))
