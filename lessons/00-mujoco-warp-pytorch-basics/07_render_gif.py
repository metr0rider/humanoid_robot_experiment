"""Step 7: draw the swinging pendulum into a GIF, without any window.

The pendulum is simulated with native MuJoCo, as in step 2, and MuJoCo's
renderer takes a picture through the camera "side" of pendulum.xml 25 times
per simulated second. The pictures are then saved as an animated GIF.

Writes results/pendulum.gif.

Run: python 07_render_gif.py
"""

import os

# EGL draws on the GPU without a display, also over SSH. It must be chosen
# before mujoco is imported.
# setdefault keeps the value if MUJOCO_GL is already set in the terminal
# (for example MUJOCO_GL=osmesa, drawing on the CPU, on a computer without EGL).
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402 (imported after setting MUJOCO_GL on purpose)
from PIL import Image  # noqa: E402  (Pillow: builds and saves images)

from pendulum import MODEL_PATH, load_model  # noqa: E402

START_ANGLE = 0.6
SECONDS = 5.0
FRAMES_PER_SECOND = 25  # pictures per second of simulated time
WIDTH, HEIGHT = 320, 240  # size of each picture, in pixels

model = load_model()
data = mujoco.MjData(model)
data.qpos[0] = START_ANGLE
# Setting qpos only changes the angle. mj_forward computes everything that
# follows from it (where the bar and the ball are in space) without moving
# time forward, so that the first picture shows the pendulum at its start.
mujoco.mj_forward(model, data)  # compute positions before drawing the first frame

# 25 pictures per second with steps of 2 ms: one picture every 20 steps.
steps_per_frame = round(1 / (FRAMES_PER_SECOND * model.opt.timestep))
frames = []  # the pictures, as Pillow images
with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:  # "with" frees the GPU context
    for step in range(round(SECONDS / model.opt.timestep)):
        # % is the remainder of the division: true on steps 0, 20, 40...
        if step % steps_per_frame == 0:
            renderer.update_scene(data, camera="side")  # place the scene as in `data`
            # render() returns the picture as a NumPy array of pixels
            # (height x width x 3 colours); fromarray turns it into an image.
            frames.append(Image.fromarray(renderer.render()))
        mujoco.mj_step(model, data)

output = MODEL_PATH.parent / "results" / "pendulum.gif"
output.parent.mkdir(exist_ok=True)
# A GIF is saved from its first picture, with the others appended.
# duration: milliseconds per picture (1000 / 25 = 40 ms); loop=0: repeat forever.
frames[0].save(output, save_all=True, append_images=frames[1:], duration=1000 // FRAMES_PER_SECOND, loop=0)
print(f"{len(frames)} frames of {WIDTH}x{HEIGHT} drawn with MUJOCO_GL={os.environ['MUJOCO_GL']}")
print(f"GIF written to {output.parent.name}/{output.name} ({output.stat().st_size // 1024} KB)")
