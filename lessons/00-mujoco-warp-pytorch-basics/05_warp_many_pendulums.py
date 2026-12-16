"""Step 5: thousands of pendulums at once with MuJoCo Warp, with and without a CUDA graph.

For each batch size (1, 64, ... 16 384 pendulums), every pendulum starts at
its own angle and is simulated for 2 500 steps, in two ways:
1. a Python loop that calls mjw.step 2 500 times;
2. the step recorded once as a CUDA graph, then replayed 2 500 times.
The script prints how long each way takes and how many pendulum steps per
second it reaches. The GPU is efficient only with many pendulums: in the
Python loop, one step of 16 384 pendulums takes about as long as one step of
a single one.

Writes results/speed.csv.

Run: python 05_warp_many_pendulums.py   (about a minute)
"""

import time

import mujoco_warp as mjw
import numpy as np
import torch

from pendulum import MODEL_PATH, load_model, record_step, replay, start_gpu, warp_batch

STEPS = 2500  # 5 s of simulated time for each pendulum
SIZES = [1, 64, 1024, 4096, 16384]  # numbers of pendulums simulated together
RESULTS = MODEL_PATH.parent / "results"


def seconds(work):
    """Run work() and return how long the GPU took to finish it.

    The GPU works in the background (see step 3): synchronize() before
    starting the clock makes sure no earlier work is counted, and after it
    makes sure all of work() is done before reading the clock.
    """
    torch.cuda.synchronize()
    start = time.perf_counter()
    work()
    torch.cuda.synchronize()
    return time.perf_counter() - start


print(f"GPU: {start_gpu()}")
model = load_model()
rows = []  # one row of the CSV file per batch size
print(f"Each pendulum is simulated for {STEPS} steps ({STEPS * model.opt.timestep:.0f} s)")
# The header of the printed table. {'text':>10} right-aligns the text in 10 characters.
print(f"{'pendulums':>10} {'Python loop':>12} {'record':>8} {'CUDA graph':>11} {'steps/s, loop':>15} {'steps/s, graph':>15}")
for size in SIZES:
    # A batch of `size` pendulums with start angles spread from 0.2 to 1.0 rad,
    # so that they do not all move the same way.
    warp_model, data, angles = warp_batch(model, torch.linspace(0.2, 1.0, size, device="cuda"))
    mjw.step(warp_model, data)  # the first step loads the GPU code; not timed

    # 1. A Python loop: Python sends the many small GPU programs of a step, one by one.
    # The time per step hardly depends on the number of pendulums: it is
    # mostly the time Python takes to send this list of programs.
    # (lambda: ... wraps the loop into a small function that seconds() can call.)
    loop = seconds(lambda: [mjw.step(warp_model, data) for _ in range(STEPS)])

    # 2. A CUDA graph: the step is recorded once, then replayed with one command.
    # Preparing the graph happens once, so it is timed apart from the replay
    # (record_step takes one warm-up step, then records: both are counted).
    torch.cuda.synchronize()
    start = time.perf_counter()
    graph = record_step(warp_model, data)
    record = time.perf_counter() - start
    graph_time = seconds(lambda: replay(graph, STEPS))

    # Speed = pendulum steps per second: pendulums x steps / time.
    rows.append((size, loop, record, graph_time, size * STEPS / loop, size * STEPS / graph_time))
    # :,.0f prints a whole number with commas between thousands (12,345,678).
    print(f"{size:>10} {loop:>10.2f} s {record:>6.2f} s {graph_time:>9.2f} s {rows[-1][4]:>15,.0f} {rows[-1][5]:>15,.0f}")

# A last look at the state, through the PyTorch view of the last batch:
# pendulums that started at different angles end at different angles.
print(f"Final angle of the first pendulum: {angles[0].item():+.3f} rad, of the last one: {angles[-1].item():+.3f} rad")
RESULTS.mkdir(exist_ok=True)
# fmt="%.6g": 6 significant digits, in the shortest form (1024, not 1024.000000).
np.savetxt(RESULTS / "speed.csv", np.array(rows), delimiter=",",
           header="pendulums,python_loop_s,record_s,cuda_graph_s,steps_per_s_loop,steps_per_s_graph",
           comments="", fmt="%.6g")
print(f"Table written to {RESULTS.name}/speed.csv")
