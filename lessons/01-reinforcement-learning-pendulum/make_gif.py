"""Draw one episode of the trained pendulum into a GIF, without any window.

    python make_gif.py              the episode number 0, from hanging
    python make_gif.py --seed 3     another episode

Uses your weights if you have trained the pendulum, or else those of the
lesson. Writes checkpoints/swing_up.gif. No GPU is needed for the computation.
"""

import os

# EGL draws without a screen. It must be chosen before mujoco is imported (lesson 00).
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402 (imported after setting MUJOCO_GL on purpose)
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

import pendulum_env  # noqa: E402
import ppo  # noqa: E402
from pendulum import TRAINED, find_weights, seed_number  # noqa: E402

SECONDS = 8  # the pendulum is upright after about 4 s: the end shows that it stays there
ACTIONS_PER_PICTURE = 2  # one picture every 40 ms: 25 per second
SIZE = 320  # width and height of the pictures, in pixels


def draw_episode(act, start: str, seed: int) -> list[Image.Image]:
    """Play an episode in native MuJoCo and take a picture every 40 ms."""
    model = pendulum_env.load_model()
    data = mujoco.MjData(model)
    pendulum_env.put_at(model, data, *pendulum_env.episode_start(start, seed))
    actions = round(SECONDS / (model.opt.timestep * pendulum_env.PHYSICS_STEPS))
    pictures = []
    with mujoco.Renderer(model, SIZE, SIZE) as renderer:  # "with" frees the GPU context
        for action in range(actions):
            if action % ACTIONS_PER_PICTURE == 0:
                renderer.update_scene(data, camera="side")
                pictures.append(Image.fromarray(renderer.render()))
            pendulum_env.act_once(model, data, act)
    return pictures


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw one episode of the trained pendulum into a GIF.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--weights", type=Path,
                        help="file of the weights; by default yours, or else those of the lesson")
    parser.add_argument("--start", choices=pendulum_env.STARTS, default="hanging", help="where the episode begins")
    parser.add_argument("--seed", type=seed_number, default=0, help="number of the episode")
    parser.add_argument("--out", type=Path, default=TRAINED.with_name("swing_up.gif"), help="file of the GIF")
    args = parser.parse_args()
    if args.out.suffix != ".gif":
        sys.exit(f"The output file must end with .gif: {args.out}")

    path = find_weights(args.weights)
    policy = ppo.load_policy(path, pendulum_env.OBS_DIM, pendulum_env.ACTION_DIM)
    print(f"Weights: {path}")
    pictures = draw_episode(policy.best_action, args.start, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # duration: milliseconds per picture; loop=0: repeat for ever.
    pictures[0].save(args.out, save_all=True, append_images=pictures[1:], duration=20 * ACTIONS_PER_PICTURE, loop=0)
    print(f"GIF written: {args.out} ({len(pictures)} pictures, {args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
