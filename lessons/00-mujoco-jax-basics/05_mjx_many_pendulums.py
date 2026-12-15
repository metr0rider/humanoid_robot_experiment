"""Step 5: thousands of pendulums at once with MJX, and how long it takes.

Writes results/speed.csv.
"""

import time

import jax.numpy as jnp
import numpy as np

from pendulum import MODEL_PATH, load_model, make_batch_rollout

STEPS = 2500  # 5 s of simulated time for each pendulum
SIZES = [1, 64, 1024, 4096, 16384]
RESULTS = MODEL_PATH.parent / "results"

model = load_model()
rows = []
print(f"Each pendulum is simulated for {STEPS} steps ({STEPS * model.opt.timestep:.0f} s)")
print(f"{'pendulums':>10} {'compile + run':>14} {'run':>8} {'steps per second':>17}")
for size in SIZES:
    rollout = make_batch_rollout(model, STEPS)
    start_angles = jnp.linspace(0.2, 1.0, size)  # each pendulum starts at its own angle

    start = time.perf_counter()
    rollout(start_angles).block_until_ready()  # first call: compiles, then runs
    first = time.perf_counter() - start

    start = time.perf_counter()
    final = rollout(start_angles).block_until_ready()  # second call: runs only
    run = time.perf_counter() - start

    rate = size * STEPS / run
    rows.append((size, first, run, rate))
    print(f"{size:>10} {first:>12.2f} s {run:>6.2f} s {rate:>17,.0f}")

print(f"Final angle of the first pendulum: {float(final[0]):+.3f} rad, of the last one: {float(final[-1]):+.3f} rad")
RESULTS.mkdir(exist_ok=True)
np.savetxt(RESULTS / "speed.csv", np.array(rows), delimiter=",",
           header="pendulums,compile_and_run_s,run_s,steps_per_s", comments="", fmt="%.6g")
print(f"Table written to {RESULTS.name}/speed.csv")
