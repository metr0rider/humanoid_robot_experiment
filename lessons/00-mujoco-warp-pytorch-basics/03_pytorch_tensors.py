"""Step 3: PyTorch tensors on the GPU, and one computation for a whole batch.

No physics yet: this script shows the three ideas of PyTorch that the next
steps use.
1. A tensor is an array of numbers, which can live in the GPU's memory.
2. A function written for one number works unchanged on a whole tensor:
   PyTorch applies it to every element at once, in parallel on the GPU.
3. The GPU works in the background, and its first call is slower.

Run: python 03_pytorch_tensors.py
"""

import time

import torch

from pendulum import start_gpu

# start_gpu checks that PyTorch sees a CUDA GPU (or stops with a clear
# message) and returns its name.
print(f"PyTorch runs on: {start_gpu()}")


def swing_height(angle, length=0.5):
    """How high the ball is above its lowest point, for a given angle.

    The ball is at `length` from the pivot; at an angle a, it sits
    length * cos(a) below the pivot, so length * (1 - cos(a)) above its
    lowest point. torch.cos works on a single angle as well as on a tensor of
    millions of them.
    """
    return length * (1 - torch.cos(angle))


# --- 1. One number on the GPU ----------------------------------------------
# A tensor is an array of numbers; device="cuda" puts it in the GPU's memory.
angle = torch.tensor(0.6, device="cuda")
# The result is also a tensor on the GPU. .item() copies one number back to
# the CPU, as a plain Python float, so that print can show it.
print(f"One angle: {swing_height(angle).item():.4f} m")

# --- 2. The same function on a batch ---------------------------------------
# The same function, written for one angle, works on a whole tensor of angles:
# PyTorch applies each operation to every element at once.
# linspace(0, 1, 5): 5 numbers evenly spaced from 0 to 1 (0, 0.25, ... 1).
angles = torch.linspace(0.0, 1.0, 5, device="cuda")
print("5 angles at once:")
# .tolist() copies a whole tensor back to the CPU as a Python list;
# zip pairs each angle with its height.
for a, h in zip(angles.tolist(), swing_height(angles).tolist()):
    print(f"  angle {a:.2f} rad -> height {h:.4f} m")

# --- 3. Timing work on the GPU ---------------------------------------------
# The GPU works in the background: synchronize() waits for it before reading the clock.
# Without it, the clock would only measure the time to *send* the work, and
# the result would look far too fast.
many = torch.rand(10_000_000, device="cuda")  # 10 million random angles between 0 and 1
# The same computation twice: the first call also prepares the GPU code,
# the second one shows the real speed.
for call in ("first call (loads the GPU code)", "second call"):
    start = time.perf_counter()  # a precise clock, in seconds
    swing_height(many)
    torch.cuda.synchronize()
    print(f"10 million angles, {call}: {(time.perf_counter() - start) * 1000:.1f} ms")
