"""Reference for step 2: the same gap, MJX (JAX implementation) versus native MuJoCo."""
import os
import jax, jax.numpy as jnp, mujoco, numpy as np
from mujoco import mjx
from pathlib import Path
XML = str(next(p for p in Path(__file__).resolve().parents if (p / "models" / "bipede.xml").exists()) / "models" / "bipede.xml")
STEPS = int(os.environ.get("STEPS", 200))
mjm = mujoco.MjModel.from_xml_path(XML)
mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
mjm.opt.iterations = 10
mjm.opt.ls_iterations = 10
mjd = mujoco.MjData(mjm); mujoco.mj_forward(mjm, mjd)
m = mjx.put_model(mjm); d = mjx.put_data(mjm, mjd)
print("MJX impl:", m.impl)
commands = np.linspace(-0.5, 0.5, 4)
@jax.jit
def run(c):
    dd = d.replace(ctrl=jnp.full(mjm.nu, c))
    return jax.lax.fori_loop(0, STEPS, lambda _, x: mjx.step(m, x), dd).qpos
gaps = []
for c in commands:
    q = np.asarray(run(c))
    ref = mujoco.MjData(mjm); mujoco.mj_forward(mjm, ref)
    for _ in range(STEPS):
        ref.ctrl[:] = c; mujoco.mj_step(mjm, ref)
    gaps.append(np.abs(q - ref.qpos).max())
print(f"after {STEPS} steps: largest qpos gap MJX vs native per command:", ", ".join(f"{g:.2e}" for g in gaps))
