"""Step 3: physics speed of the biped with MuJoCo Warp (CUDA graph), arrays seen by PyTorch."""
import time
import mujoco, numpy as np, torch, warp as wp, mujoco_warp as mjw
from pathlib import Path
XML = str(next(p for p in Path(__file__).resolve().parents if (p / "models" / "bipede.xml").exists()) / "models" / "bipede.xml")
PHYSICS_STEPS = 800
mjm = mujoco.MjModel.from_xml_path(XML)
mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
mjm.opt.iterations = 10
mjm.opt.ls_iterations = int(__import__("os").environ.get("LS", 10))
wp.init()
torch.cuda.set_stream(torch.cuda.Stream())
stream = wp.stream_from_torch(torch.cuda.current_stream())
print(f"MuJoCo Warp {mjw.__version__ if hasattr(mjw, '__version__') else ''} warp {wp.__version__} mujoco {mujoco.__version__}", flush=True)
import os
for n in [int(x) for x in os.environ.get("SIZES", "1,64,1024,4096,8192").split(",")]:
    m = mjw.put_model(mjm); m.opt.warn_overflow &= ~mjw.OverflowType.LS_ITERATIONS
    d = mjw.make_data(mjm, nworld=n)
    wp.to_torch(d.ctrl).copy_(torch.tensor(np.random.default_rng(0).uniform(-0.3, 0.3, (n, mjm.nu)), device="cuda"))
    t = time.time()
    with wp.ScopedStream(stream):
        mjw.step(m, d)                      # compile kernels
        with wp.ScopedCapture() as cap:
            mjw.step(m, d)
    torch.cuda.synchronize(); setup = time.time() - t
    t = time.time()
    for _ in range(PHYSICS_STEPS):
        wp.capture_launch(cap.graph, stream=stream)
    torch.cuda.synchronize(); run = time.time() - t
    free, total = torch.cuda.mem_get_info()
    print(f"{n:>5} envs | setup {setup:6.2f} s | run {run:6.3f} s | {n * PHYSICS_STEPS / run:>12,.0f} physics steps/s "
          f"| Warp pool high {wp.get_mempool_used_mem_high('cuda:0') / 2**20:.0f} MiB", flush=True)
