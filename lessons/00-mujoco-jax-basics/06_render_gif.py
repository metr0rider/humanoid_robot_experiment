"""Step 6: draw the swinging pendulum into a GIF, without any window.

Writes results/pendulum.gif.
"""

import os

# EGL draws on the GPU without a display, also over SSH. It must be chosen
# before mujoco is imported.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

from pendulum import MODEL_PATH, load_model  # noqa: E402

START_ANGLE = 0.6
SECONDS = 5.0
FRAMES_PER_SECOND = 25
WIDTH, HEIGHT = 320, 240

model = load_model()
data = mujoco.MjData(model)
data.qpos[0] = START_ANGLE
mujoco.mj_forward(model, data)  # compute positions before drawing the first frame

steps_per_frame = round(1 / (FRAMES_PER_SECOND * model.opt.timestep))
frames = []
with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:  # "with" frees the GPU context
    for step in range(round(SECONDS / model.opt.timestep)):
        if step % steps_per_frame == 0:
            renderer.update_scene(data, camera="side")
            frames.append(Image.fromarray(renderer.render()))
        mujoco.mj_step(model, data)

output = MODEL_PATH.parent / "results" / "pendulum.gif"
output.parent.mkdir(exist_ok=True)
frames[0].save(output, save_all=True, append_images=frames[1:], duration=1000 // FRAMES_PER_SECOND, loop=0)
print(f"{len(frames)} frames of {WIDTH}x{HEIGHT} drawn with MUJOCO_GL={os.environ['MUJOCO_GL']}")
print(f"GIF written to {output.parent.name}/{output.name} ({output.stat().st_size // 1024} KB)")
