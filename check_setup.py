#!/usr/bin/env python3
"""Check that your installation is ready for the tutorial.

Run it from anywhere, with the Python of your virtual environment:

    python check_setup.py

It checks, in order:
  1. the platform and the versions of the main packages;
  2. that JAX sees a GPU;
  3. that a small compiled JAX computation runs on that GPU;
  4. that MJX (MuJoCo written in JAX) simulates a small model on that GPU,
     many copies at once.

It ends with a line starting with "OK" (exit code 0) or "FAILED" (exit
code 1). Nothing is written to disk and no window is opened.
"""

from __future__ import annotations

import platform
import sys
import traceback
from importlib import metadata

INSTALL_HINT = (
    "See INSTALL.md, or install a JAX build with CUDA support that matches your"
    " CUDA version (for example: pip install \"jax[cuda13]\")."
)

# A tiny pendulum, written here so that this script does not depend on any
# lesson file. One hinge joint, one motor: enough to exercise the simulator.
PENDULUM_XML = """
<mujoco model="check_pendulum">
  <option timestep="0.002"/>
  <worldbody>
    <body name="pole" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hinge" gear="1" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

NUM_WORLDS = 64  # how many pendulums are simulated in parallel
NUM_STEPS = 100  # how many physics steps each one takes


class CheckFailed(Exception):
    """Raised by a check, with a message that tells the reader what to do."""


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def print_platform() -> None:
    print("Platform")
    print(f"  system:       {platform.system()} {platform.release()}")
    print(f"  architecture: {platform.machine()}")
    print(f"  python:       {platform.python_version()}")
    print("Packages")
    # The CUDA plugin is what lets JAX use an NVIDIA GPU: a missing plugin, or
    # one built for another CUDA version, is the most common install problem.
    packages = (
        "jax", "jaxlib", "jax-cuda13-plugin", "jax-cuda13-pjrt", "jax-cuda12-plugin",
        "mujoco", "mujoco-mjx", "numpy",
    )
    for name in packages:
        print(f"  {name + ':':19} {package_version(name)}")


def check_gpu():
    """Return the first GPU seen by JAX, or fail with a clear message."""
    try:
        import jax
    except ImportError as error:
        raise CheckFailed(f"JAX is not installed ({error}). {INSTALL_HINT}") from error

    # A broken or mismatched CUDA plugin makes jax.devices() raise an error.
    try:
        devices = jax.devices()
    except RuntimeError as error:
        message = f"JAX could not start its GPU backend ({error}). {INSTALL_HINT}"
        raise CheckFailed(message) from error

    print("JAX devices")
    for device in devices:
        print(f"  {device} (platform: {device.platform})")

    # Without the CUDA plugin, JAX silently falls back to the CPU: check it.
    gpus = [device for device in devices if device.platform == "gpu"]
    if not gpus:
        raise CheckFailed(f"JAX does not see any GPU, only: {devices}. {INSTALL_HINT}")
    return gpus[0]


def check_jax_computation(gpu) -> None:
    """Compile a small batched computation and check its result."""
    import jax
    import jax.numpy as jnp

    print("JAX computation (jit + vmap) ...", flush=True)

    @jax.jit
    def sum_of_squares(batch):
        # vmap applies the function to every row of the batch in parallel.
        return jax.vmap(lambda row: jnp.sum(row * row))(batch)

    batch = jax.device_put(jnp.arange(12.0).reshape(3, 4), gpu)
    result = sum_of_squares(batch)
    expected = jnp.array([14.0, 126.0, 366.0])

    if not jnp.allclose(result, expected):
        raise CheckFailed(f"Wrong JAX result on the GPU: {result} instead of {expected}.")
    if gpu not in result.devices():
        raise CheckFailed(f"The JAX computation did not run on the GPU but on {result.devices()}.")
    print(f"  ok, result computed on {gpu}")


def check_mjx_simulation(gpu) -> None:
    """Simulate NUM_WORLDS pendulums with MJX on the GPU."""
    try:
        import mujoco
        from mujoco import mjx
    except ImportError as error:
        raise CheckFailed(
            f"MuJoCo or MJX is not installed ({error}). Install the packages 'mujoco' and 'mujoco-mjx'."
        ) from error
    import jax
    import jax.numpy as jnp

    print(
        f"MJX simulation ({NUM_WORLDS} worlds x {NUM_STEPS} steps;"
        " the first compilation can take a few seconds) ...",
        flush=True,
    )

    model = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    mjx_model = mjx.put_model(model, device=gpu)
    template = mjx.make_data(model, device=gpu)

    # Every world starts at a different angle, so the worlds are not all identical.
    start_angles = jnp.linspace(0.1, 1.0, NUM_WORLDS)

    def world_starting_at(angle):
        return template.replace(qpos=template.qpos.at[0].set(angle))

    worlds = jax.vmap(world_starting_at)(start_angles)

    @jax.jit
    def simulate(worlds):
        step_all = jax.vmap(lambda data: mjx.step(mjx_model, data))
        return jax.lax.fori_loop(0, NUM_STEPS, lambda _, data: step_all(data), worlds)

    worlds = simulate(worlds)
    angles = worlds.qpos[:, 0]

    if not bool(jnp.all(jnp.isfinite(angles))):
        raise CheckFailed("The MJX simulation produced NaN or infinite values.")
    if gpu not in angles.devices():
        raise CheckFailed(f"The MJX simulation did not run on the GPU but on {angles.devices()}.")
    print(
        f"  ok, final angle of world 0: {float(angles[0]):.3f} rad,"
        f" of world {NUM_WORLDS - 1}: {float(angles[-1]):.3f} rad"
    )


def main() -> int:
    print_platform()
    try:
        gpu = check_gpu()
        check_jax_computation(gpu)
        check_mjx_simulation(gpu)
    except CheckFailed as failure:
        print(f"FAILED: {failure}")
        return 1
    except Exception as error:  # safety net: always end with OK or FAILED
        traceback.print_exc()  # full details on stderr, to help diagnose
        print(f"FAILED: unexpected error: {error!r}. {INSTALL_HINT}")
        return 1
    print(f"OK: JAX and MJX run on the GPU ({gpu.device_kind}). Your setup is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
