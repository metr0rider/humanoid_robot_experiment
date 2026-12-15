"""Step 2: MuJoCo Warp arrays shared with PyTorch without copy, checked against native MuJoCo."""
import mujoco
import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw

from pathlib import Path
XML = str(next(p for p in Path(__file__).resolve().parents if (p / "models" / "bipede.xml").exists()) / "models" / "bipede.xml")
import os
NWORLD, STEPS = 4, int(os.environ.get("STEPS", 200))

mjm = mujoco.MjModel.from_xml_path(XML)
mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST   # same settings as D-003
mjm.opt.iterations = 10
mjm.opt.ls_iterations = int(os.environ.get("LS", 10))
mjd = mujoco.MjData(mjm)
mujoco.mj_forward(mjm, mjd)

wp.init()
m = mjw.put_model(mjm)
d = mjw.put_data(mjm, mjd, nworld=NWORLD)

# Views: PyTorch tensors on the same GPU memory as the Warp arrays.
qpos = wp.to_torch(d.qpos)
ctrl = wp.to_torch(d.ctrl)
print("same buffer qpos:", qpos.data_ptr() == d.qpos.ptr, "| ctrl:", ctrl.data_ptr() == d.ctrl.ptr)
print("shapes:", tuple(qpos.shape), tuple(ctrl.shape), qpos.device, qpos.dtype)

# Each world gets a different constant command, written by PyTorch.
commands = torch.linspace(-0.5, 0.5, NWORLD, device="cuda")[:, None] * torch.ones(mjm.nu, device="cuda")
torch_stream = wp.stream_from_torch(torch.cuda.current_stream())
with wp.ScopedStream(torch_stream):          # Warp kernels on PyTorch's stream: no race
    for _ in range(STEPS):
        ctrl.copy_(commands)                 # PyTorch writes into Warp's array
        mjw.step(m, d)                       # Warp steps all worlds
final = qpos.clone()                         # PyTorch reads Warp's result

# Same thing with native MuJoCo (CPU, float64), world by world.
gaps = []
for w in range(NWORLD):
    ref = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, ref)
    for _ in range(STEPS):
        ref.ctrl[:] = commands[w].cpu().numpy()
        mujoco.mj_step(mjm, ref)
    gaps.append(np.abs(final[w].cpu().numpy() - ref.qpos).max())
print(f"after {STEPS} steps ({STEPS * mjm.opt.timestep:.2f} s): largest qpos gap with native MuJoCo per world:",
      ", ".join(f"{g:.2e}" for g in gaps))
print("worlds differ from each other:", bool((final[0] - final[-1]).abs().max() > 1e-3))
