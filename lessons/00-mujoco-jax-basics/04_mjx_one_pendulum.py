"""Step 4: the same pendulum with MJX on the GPU, compared with MuJoCo on the CPU.

Writes results/angle_mujoco_vs_mjx.csv and results/angle_mujoco_vs_mjx.png.
"""

import time

import matplotlib

matplotlib.use("Agg")  # draw into a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from pendulum import MODEL_PATH, load_model, mjx_trajectory, simulate_cpu

START_ANGLE = 0.6
SECONDS = 5.0
RESULTS = MODEL_PATH.parent / "results"

model = load_model()
times, native = simulate_cpu(model, START_ANGLE, SECONDS)

start = time.perf_counter()
mjx_angles = mjx_trajectory(model, START_ANGLE, len(times))
print(f"MJX simulation of {len(times)} steps: {time.perf_counter() - start:.1f} s (compilation included)")

gap = np.abs(native - mjx_angles).max()
print(f"Largest difference between MuJoCo (CPU) and MJX (GPU): {gap:.1e} rad")

RESULTS.mkdir(exist_ok=True)
np.savetxt(
    RESULTS / "angle_mujoco_vs_mjx.csv",
    np.column_stack([times, native, mjx_angles]),
    delimiter=",", header="time_s,angle_mujoco_rad,angle_mjx_rad", comments="", fmt="%.6f",
)
figure, axis = plt.subplots(figsize=(7, 3.8), layout="constrained")
axis.plot(times, native, label="MuJoCo (CPU)", linewidth=3, color="tab:blue")
axis.plot(times, mjx_angles, label="MJX (GPU)", linestyle="--", color="tab:orange")
axis.set(xlabel="time (s)", ylabel="angle (rad)", title="Pendulum angle, starting at 0.6 rad")
figure.legend(loc="outside lower center", ncols=2)  # below the plot, not over the curves
figure.savefig(RESULTS / "angle_mujoco_vs_mjx.png", dpi=120)
print(f"Curve written to {RESULTS.name}/angle_mujoco_vs_mjx.png")
