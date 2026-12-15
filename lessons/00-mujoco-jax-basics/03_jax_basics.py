"""Step 3: the two tools of JAX used everywhere in this tutorial, jit and vmap."""

import time

import jax
import jax.numpy as jnp

from pendulum import require_gpu

gpu = require_gpu()
print(f"JAX runs on: {gpu}")


def swing_height(angle, length=0.5):
    """How high the ball is above its lowest point, for a given angle."""
    return length * (1 - jnp.cos(angle))


# jit: JAX compiles the function the first time it is called, for the GPU.
fast_swing_height = jax.jit(swing_height)
for call in ("first call (compiles)", "second call (reuses)"):
    start = time.perf_counter()
    height = fast_swing_height(0.6).block_until_ready()  # wait for the GPU to finish
    print(f"jit, {call}: {height:.4f} m in {(time.perf_counter() - start) * 1000:.1f} ms")

# vmap: the same function, applied to a whole batch of angles at once.
angles = jnp.linspace(0.0, 1.0, 5)
heights = jax.vmap(swing_height)(angles)
print("vmap on 5 angles at once:")
for angle, height in zip(angles, heights):
    print(f"  angle {angle:.2f} rad -> height {height:.4f} m")
