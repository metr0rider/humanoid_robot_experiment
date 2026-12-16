"""Step 6: PyTorch reads and writes the state of MuJoCo Warp without any copy.

A learning algorithm written in PyTorch must read the state of the robots
(to choose actions) and write into it (to apply them, or to reset a robot).
Copying the state between MuJoCo Warp and PyTorch at every step would waste
time. Here, PyTorch tensors and MuJoCo Warp arrays share the same GPU memory:
the script proves it by the memory address, then reads and writes through it.

Run: python 06_zero_copy.py
"""

import mujoco_warp as mjw
import torch
import warp as wp

from pendulum import load_model, record_step, replay, start_gpu, warp_batch

print(f"GPU: {start_gpu()}")
model = load_model()
# Four pendulums, started at four different angles. `angles` is a PyTorch
# view of their angles inside MuJoCo Warp's memory (see warp_batch).
warp_model, data, angles = warp_batch(model, torch.tensor([0.2, 0.4, 0.6, 0.8], device="cuda"))

# wp.to_torch does not copy: the PyTorch tensor points to MuJoCo Warp's memory.
# data_ptr() and .ptr give the GPU memory address where each one starts:
# if they are equal, both are two views of the same numbers.
same_memory = wp.to_torch(data.qpos).data_ptr() == data.qpos.ptr
print(f"PyTorch tensor and MuJoCo Warp array at the same GPU address: {same_memory}")

# 1. Reading: MuJoCo Warp moves the pendulums, the PyTorch view sees it at once.
# round(a, 3) keeps 3 decimals, to print short lists.
print("Angles at the start (rad):      ", [round(a, 3) for a in angles.tolist()])
graph = record_step(warp_model, data)  # takes one step (see record_step)
replay(graph, 249)  # with the step taken by record_step: 250 steps, 0.5 s
# `angles` was never updated by our code: it changed because MuJoCo Warp
# wrote new angles into the memory it looks at.
print("Angles after 0.5 s (rad):       ", [round(a, 3) for a in angles.tolist()])

# PyTorch computes on the state directly, on the GPU: the height of each ball.
# Same formula as swing_height in step 3, on the 4 angles at once.
heights = 0.5 * (1 - torch.cos(angles))
print("Heights computed by PyTorch (m):", [round(h, 3) for h in heights.tolist()])

# 2. Writing: PyTorch gives every pendulum a push, MuJoCo Warp simulates it.
# qvel holds the joint velocities, as qpos holds the positions.
velocities = wp.to_torch(data.qvel)[:, 0]
print("Speeds before the push (rad/s): ", [round(v, 3) for v in velocities.tolist()])
# += changes the tensor in place, so it writes into the shared memory.
# (velocities = velocities + 2.0 would instead build a new tensor, a copy,
# and MuJoCo Warp would never see the push.)
velocities += 2.0  # rad/s, written straight into MuJoCo Warp's memory
mjw.step(warp_model, data)
# Each speed is now about 2 rad/s higher than before: MuJoCo Warp started
# the step from the speeds PyTorch wrote.
print("Speeds one step after the push: ", [round(v, 3) for v in velocities.tolist()])
