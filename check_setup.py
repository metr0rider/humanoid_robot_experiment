#!/usr/bin/env python3
"""Check that your installation is ready for the tutorial.

Run it from the root of the repository, with the Python of your virtual
environment:

    python check_setup.py

It checks, in order:
  1. the platform and the versions of the main packages;
  2. that PyTorch sees a CUDA GPU and computes correctly on it;
  3. that Warp, NVIDIA's GPU library under MuJoCo Warp, sees that GPU;
  4. that MuJoCo Warp simulates many small pendulums at once on the GPU,
     that PyTorch reads their state without any copy, and that a physics
     step can be recorded and replayed as a CUDA graph (the two ways the
     lessons connect MuJoCo Warp and PyTorch); the result is compared with
     native MuJoCo on the CPU;
  5. that MuJoCo can draw the model into an image without a window
     (offscreen rendering, used by the lessons to make images and GIFs).

It ends with a line starting with "OK" (exit code 0) or "FAILED" (exit
code 1), and the FAILED line names the cause: INSTALL.md has one
troubleshooting entry for each cause. No window is opened, and the only
thing written to disk is Warp's cache of compiled GPU code (~/.cache/warp),
which makes the next runs faster.
"""

from __future__ import annotations

import os
import platform
import sys
import traceback
from importlib import metadata

# MuJoCo picks its OpenGL backend when it is imported, from the MUJOCO_GL
# variable. EGL draws on the GPU without any window or display, so it also
# works over SSH. A value set by the reader is kept.
os.environ.setdefault("MUJOCO_GL", "egl")

INSTALL_HINT = (
    "See INSTALL.md: PyTorch comes from PyTorch's own index"
    " (pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0),"
    " the other packages from PyPI with the versions of the guide."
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
ANGLE_TOLERANCE = 1e-5  # rad, largest gap allowed between MuJoCo Warp and native MuJoCo
IMAGE_WIDTH, IMAGE_HEIGHT = 160, 120  # size of the offscreen test image, in pixels

# Printed with their versions: the first thing to compare when asking for help.
PACKAGES = ("torch", "warp-lang", "mujoco", "mujoco-warp", "numpy", "pyopengl")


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
    for name in PACKAGES:
        print(f"  {name + ':':13} {package_version(name)}")


def check_pytorch():
    """Return PyTorch's CUDA device after a small computation on it, or fail clearly."""
    try:
        import torch
    except ImportError as error:
        raise CheckFailed(f"PyTorch is not installed ({error}). {INSTALL_HINT}") from error

    # torch.version.cuda is the CUDA version this PyTorch was built for, or
    # None for a build without CUDA (the usual result of a plain
    # "pip install torch" from the wrong index).
    built_for = torch.version.cuda or "none, CPU-only build"
    print("PyTorch")
    print(f"  built for CUDA: {built_for}")

    if not torch.cuda.is_available():
        raise CheckFailed(
            f"PyTorch does not see any GPU (PyTorch {torch.__version__}, built for CUDA: {built_for})."
            f" {INSTALL_HINT}"
        )
    device = torch.device("cuda")
    print(f"  GPU: {torch.cuda.get_device_name(device)}")

    # The sum of the squares of each row, for a batch of 3 rows at once.
    batch = torch.arange(12.0, device=device).reshape(3, 4)
    result = (batch * batch).sum(dim=1)
    expected = torch.tensor([14.0, 126.0, 366.0], device=device)
    if not torch.allclose(result, expected):
        raise CheckFailed(f"Wrong PyTorch result on the GPU: {result.tolist()} instead of {expected.tolist()}.")
    print(f"  ok, batch computed on {result.device}")
    return device


def check_warp() -> None:
    """Start Warp and check that it sees a CUDA GPU."""
    try:
        import warp as wp
    except ImportError as error:
        raise CheckFailed(f"Warp is not installed ({error}). {INSTALL_HINT}") from error

    wp.config.log_level = wp.LOG_WARNING  # keep warnings, hide Warp's banner
    wp.init()
    print("Warp")
    if not wp.is_cuda_available():
        raise CheckFailed(f"Warp does not see any GPU, although PyTorch does. {INSTALL_HINT}")
    device = wp.get_device("cuda:0")
    print(f"  ok, {device.alias}: {device.name}")


def rendering_failed(error: Exception) -> CheckFailed:
    backend = os.environ["MUJOCO_GL"]
    return CheckFailed(f"Offscreen rendering failed (MUJOCO_GL={backend}): {error!r}. See INSTALL.md.")


def check_mujoco_warp() -> None:
    """Simulate NUM_WORLDS pendulums with MuJoCo Warp, read them from PyTorch, replay a CUDA graph."""
    # Importing mujoco also loads the OpenGL backend chosen by MUJOCO_GL: an
    # unusable backend fails here, before any drawing.
    try:
        import mujoco
    except Exception as error:
        if package_version("mujoco") == "not installed":
            raise CheckFailed(f"MuJoCo is not installed ({error}). {INSTALL_HINT}") from error
        # An import error that does not mention OpenGL or EGL comes from
        # MuJoCo itself (a broken or mismatched install), not from rendering.
        if isinstance(error, ImportError) and "GL" not in str(error):
            raise CheckFailed(f"MuJoCo could not be imported ({error!r}). {INSTALL_HINT}") from error
        raise rendering_failed(error) from error

    # MuJoCo Warp is imported separately: its failures (for example mujoco
    # and mujoco-warp of different versions) have nothing to do with rendering.
    try:
        import mujoco_warp as mjw
    except Exception as error:
        if package_version("mujoco-warp") == "not installed":
            raise CheckFailed(f"MuJoCo Warp is not installed ({error}). {INSTALL_HINT}") from error
        raise CheckFailed(
            f"MuJoCo Warp could not be imported ({error!r}). Check that 'mujoco' and 'mujoco-warp'"
            " have the same version. See INSTALL.md."
        ) from error
    import torch
    import warp as wp

    print(
        f"MuJoCo Warp ({NUM_WORLDS} worlds x {NUM_STEPS} steps; the very first run compiles"
        " the GPU code, about 30 s on a Jetson AGX Thor) ...",
        flush=True,
    )

    # PyTorch and Warp share one CUDA stream (the queue of work of the GPU), so
    # that their work stays in order. It is a new one: PyTorch's default stream
    # is the GPU's null stream, on which a CUDA graph cannot be recorded.
    torch.cuda.set_stream(torch.cuda.Stream())
    wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))

    model = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    warp_model = mjw.put_model(model)
    data = mjw.make_data(model, nworld=NUM_WORLDS)  # one pendulum per "world"

    # PyTorch writes the start angles straight into MuJoCo Warp's memory.
    qpos = wp.to_torch(data.qpos)
    if qpos.data_ptr() != data.qpos.ptr:
        raise CheckFailed("PyTorch does not share MuJoCo Warp's memory: wp.to_torch made a copy. See INSTALL.md.")
    start_angles = torch.linspace(0.1, 1.0, NUM_WORLDS, device="cuda")
    qpos[:, 0] = start_angles

    # One step outside the recording loads the GPU code, then one step is
    # recorded as a CUDA graph and replayed for the remaining steps.
    mjw.step(warp_model, data)
    try:
        with wp.ScopedCapture() as capture:
            mjw.step(warp_model, data)
    except Exception as error:
        raise CheckFailed(f"Recording a CUDA graph of MuJoCo Warp failed ({error!r}). See INSTALL.md.") from error
    for _ in range(NUM_STEPS - 1):
        wp.capture_launch(capture.graph)
    torch.cuda.synchronize()

    angles = qpos[:, 0]  # read by PyTorch, still without copy
    if not bool(torch.isfinite(angles).all()):
        raise CheckFailed("The MuJoCo Warp simulation produced NaN or infinite values. See INSTALL.md.")

    # The recording itself does not run the step: the angles moved by one
    # warm-up step, then by NUM_STEPS - 1 replays. Native MuJoCo on the CPU,
    # given the same NUM_STEPS steps, must land at the same place, so a graph
    # that replays nothing (or wrong physics) is caught. MuJoCo Warp computes
    # in 32-bit numbers, hence the tolerance.
    for world in (0, NUM_WORLDS - 1):
        native = mujoco.MjData(model)
        native.qpos[0] = start_angles[world].item()
        for _ in range(NUM_STEPS):
            mujoco.mj_step(model, native)
        gap = abs(angles[world].item() - native.qpos[0])
        if gap > ANGLE_TOLERANCE:
            raise CheckFailed(
                f"The MuJoCo Warp simulation differs from native MuJoCo: world {world} ends at"
                f" {angles[world].item():.4f} rad instead of {native.qpos[0]:.4f} rad. See INSTALL.md."
            )
    print(
        f"  ok, final angle of world 0: {angles[0].item():.3f} rad,"
        f" of world {NUM_WORLDS - 1}: {angles[-1].item():.3f} rad"
        " (read by PyTorch without copy, CUDA graph replayed, same as native MuJoCo)"
    )


def opengl_renderer_name() -> str:
    """Name of the device that draws, for example the GPU, or "unknown"."""
    try:
        from OpenGL import GL  # PyOpenGL, installed together with mujoco

        return GL.glGetString(GL.GL_RENDERER).decode()
    except Exception:  # only informative: never fail the check for it
        return "unknown"


def check_offscreen_rendering() -> None:
    """Draw the pendulum into an image, without opening any window."""
    import mujoco
    import numpy as np

    backend = os.environ["MUJOCO_GL"]
    print(f"Offscreen rendering (MUJOCO_GL={backend}) ...", flush=True)

    model = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    try:
        # "with" closes the drawing context; without it, EGL prints an error
        # when Python exits.
        with mujoco.Renderer(model, IMAGE_HEIGHT, IMAGE_WIDTH) as renderer:
            renderer.update_scene(data)
            image = renderer.render()
            drawn_by = opengl_renderer_name()
    except Exception as error:
        raise rendering_failed(error) from error

    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
        raise CheckFailed(
            f"Offscreen rendering gave an image of the wrong size: {image.shape}. See INSTALL.md."
        )
    # A uniform image means nothing was drawn, only the background.
    if np.ptp(image) == 0:
        raise CheckFailed("Offscreen rendering gave an empty image: nothing was drawn. See INSTALL.md.")
    print(f"  ok, {IMAGE_WIDTH}x{IMAGE_HEIGHT} image drawn by {drawn_by}")


def main() -> int:
    print_platform()
    try:
        device = check_pytorch()
        check_warp()
        check_mujoco_warp()
        check_offscreen_rendering()
    except CheckFailed as failure:
        print(f"FAILED: {failure}")
        return 1
    except Exception as error:  # safety net: always end with OK or FAILED
        traceback.print_exc()  # full details on stderr, to help diagnose
        print(f"FAILED: unexpected error: {error!r}. {INSTALL_HINT}")
        return 1

    import torch

    print(
        f"OK: PyTorch, Warp and MuJoCo Warp run on the GPU ({torch.cuda.get_device_name(device)})"
        " and MuJoCo renders offscreen. Your setup is ready."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
