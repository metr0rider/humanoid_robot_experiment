"""Step 4: the same pendulum with MuJoCo Warp on the GPU, compared with MuJoCo on the CPU.

The pendulum of step 2 is simulated twice, from the same start angle: once
with native MuJoCo on the CPU, once with MuJoCo Warp on the GPU. If MuJoCo
Warp computes the same physics, the two curves of angles must lie on top of
each other. The script prints the largest difference between them.

Writes results/angle_mujoco_vs_warp.csv and results/angle_mujoco_vs_warp.png.

Run: python 04_warp_one_pendulum.py
"""

import time

import matplotlib

# matplotlib normally opens a window to show a figure. The "Agg" backend
# draws into an image file instead, which also works over SSH or without a
# screen. It must be chosen before pyplot is imported.
matplotlib.use("Agg")  # draw into a file, no window needed
import matplotlib.pyplot as plt  # noqa: E402 (imported after matplotlib.use on purpose)
import numpy as np  # noqa: E402

from pendulum import MODEL_PATH, load_model, simulate_cpu, start_gpu, warp_trajectory  # noqa: E402

START_ANGLE = 0.6  # rad, as in step 2
SECONDS = 5.0
RESULTS = MODEL_PATH.parent / "results"  # the results folder of this lesson, wherever we run from

print(f"GPU: {start_gpu()}")
model = load_model()

# The reference: native MuJoCo on the CPU (as in step 2).
times, native = simulate_cpu(model, START_ANGLE, SECONDS)

# The same number of steps with MuJoCo Warp on the GPU.
start = time.perf_counter()
warp_angles = warp_trajectory(model, START_ANGLE, len(times))
# This time includes loading the GPU code of MuJoCo Warp, which happens at the
# first step. One pendulum is not what the GPU is made for: speed comes in
# step 5, with thousands of pendulums at once.
print(f"MuJoCo Warp simulation of {len(times)} steps: {time.perf_counter() - start:.1f} s (loading the GPU code included)")

# Compare step by step: the largest gap over the 2 500 steps. Native MuJoCo
# computes with 64-bit numbers, MuJoCo Warp with 32-bit ones (faster on a GPU,
# about 7 significant digits), so a tiny gap, around a millionth of a radian,
# is expected; a large one would mean different physics.
gap = np.abs(native - warp_angles).max()
print(f"Largest difference between MuJoCo (CPU) and MuJoCo Warp (GPU): {gap:.1e} rad")

RESULTS.mkdir(exist_ok=True)  # create the folder if needed; no error if it exists

# A CSV file: one line per step, three columns, readable by any spreadsheet.
# column_stack puts the three arrays side by side as columns.
np.savetxt(
    RESULTS / "angle_mujoco_vs_warp.csv",
    np.column_stack([times, native, warp_angles]),
    # comments="" writes the header line as is, without the "# " NumPy adds by default.
    delimiter=",", header="time_s,angle_mujoco_rad,angle_mujoco_warp_rad", comments="", fmt="%.6f",
)

# The figure: the CPU curve thick and solid, the GPU curve thin and dashed on
# top of it, so that both stay visible where they overlap.
figure, axis = plt.subplots(figsize=(7, 3.8), layout="constrained")  # size in inches
axis.plot(times, native, label="MuJoCo (CPU)", linewidth=3, color="tab:blue")
axis.plot(times, warp_angles, label="MuJoCo Warp (GPU)", linestyle="--", color="tab:orange")
axis.set(xlabel="time (s)", ylabel="angle (rad)", title="Pendulum angle, starting at 0.6 rad")
figure.legend(loc="outside lower center", ncols=2)  # below the plot, not over the curves
figure.savefig(RESULTS / "angle_mujoco_vs_warp.png", dpi=120)  # dpi: pixels per inch
print(f"Curve written to {RESULTS.name}/angle_mujoco_vs_warp.png")
