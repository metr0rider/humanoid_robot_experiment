"""Step 3: physics speed of the biped with MJX (JAX implementation, and Warp implementation if it loads)."""
import os, sys, time
import jax, jax.numpy as jnp, mujoco, numpy as np
from mujoco import mjx
from pathlib import Path
XML = str(next(p for p in Path(__file__).resolve().parents if (p / "models" / "bipede.xml").exists()) / "models" / "bipede.xml")
PHYSICS_STEPS = 800   # 200 actions x 4 physics steps = 4 s of simulated time
mjm = mujoco.MjModel.from_xml_path(XML)
mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
mjm.opt.iterations = 10
mjm.opt.ls_iterations = int(os.environ.get("LS", 10))
impl = sys.argv[1]
m = mjx.put_model(mjm, impl=impl)
print(f"MJX impl={impl} jax {jax.__version__} mujoco {mujoco.__version__}", flush=True)
import os
for n in [int(x) for x in os.environ.get("SIZES", "1,64,1024,4096,8192").split(",")]:
    d0 = mjx.make_data(mjm, impl=impl) if impl == "jax" else mjx.make_data(mjm, impl=impl, naconmax=n * 16, njmax=64)
    ctrl = jnp.asarray(np.random.default_rng(0).uniform(-0.3, 0.3, (n, mjm.nu)), jnp.float32)
    @jax.jit
    def run(ctrl):
        d = jax.vmap(lambda c: d0.replace(ctrl=c))(ctrl)
        d = jax.lax.fori_loop(0, PHYSICS_STEPS, lambda _, x: jax.vmap(lambda y: mjx.step(m, y))(x), d)
        return d.qpos
    t = time.time(); run(ctrl).block_until_ready(); first = time.time() - t
    t = time.time(); run(ctrl).block_until_ready(); second = time.time() - t
    stats = jax.devices()[0].memory_stats() or {}
    print(f"{n:>5} envs | compile+run {first:6.2f} s | run {second:6.3f} s | {n * PHYSICS_STEPS / second:>12,.0f} physics steps/s "
          f"| JAX peak {stats.get('peak_bytes_in_use', 0) / 2**20:.0f} MiB", flush=True)
