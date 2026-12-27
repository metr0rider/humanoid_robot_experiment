"""Draw one episode of the trained biped into a GIF, without any window.

    python make_gif.py              the first 8 seconds of episode 0
    python make_gif.py --seed 3     another episode
    python make_gif.py --seconds 16 --weights other.npz --out other.gif

Uses your weights, checkpoints/policy.npz, or else the walk of the lesson,
policies/walk.npz, and the fall of their training. Writes the GIF next to the
weights, with their name: checkpoints/policy.gif (checkpoints/walk.gif for the
weights of --preset walk); for the weights of the lesson, in checkpoints/ too. The episode is played
in native MuJoCo on the CPU, as the window plays it; no GPU is needed for the
computation. The camera "side" of biped.xml follows the robot.
"""

import os

# EGL draws without a screen. It must be chosen before mujoco is imported (lesson 00).
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402 (imported after setting MUJOCO_GL on purpose)
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import biped_env  # noqa: E402
import ppo  # noqa: E402
from biped import find_weights, output_file, rules_of, seed_number  # noqa: E402
from plot import positive_seconds  # noqa: E402

ACTIONS_PER_PICTURE = 2  # one picture every 40 ms: 25 per second
WIDTH, HEIGHT = 400, 225  # size of the pictures, in pixels
LARGEST = 2 * 2**20  # bytes: 2 MB, the limit of the files of the repository


def draw_episode(act, seed: int, seconds: float, fall: biped_env.FallSettings) -> tuple[list[Image.Image], str]:
    """Play an episode in native MuJoCo and take a picture every 40 ms.

    The episode stops at a fall, by the rules of the training, as in the
    window. Returns the pictures and how the episode ended.
    """
    model = biped_env.load_model()
    data = mujoco.MjData(model)
    biped_env.put_at(model, data, biped_env.episode_start(seed))
    falling_steps, steps = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
    pictures = []
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:  # "with" frees the GPU context
        for action in range(round(seconds / biped_env.ACTION_SECONDS)):
            if action % ACTIONS_PER_PICTURE == 0:
                renderer.update_scene(data, camera="side")
                pictures.append(Image.fromarray(renderer.render()))
            positions, speeds = biped_env.act_once(model, data, act)
            steps += 1
            diverged = biped_env.has_diverged(positions, speeds)
            if diverged.any():
                return pictures, f"the simulation diverged after {int(steps) * biped_env.ACTION_SECONDS:.2f} s"
            falling_steps = biped_env.count_falling_steps(falling_steps, positions, fall)
            fallen, _ = biped_env.how_episodes_end(falling_steps, steps, diverged, fall)
            if fallen.any():
                renderer.update_scene(data, camera="side")  # the fall itself, last picture
                pictures.append(Image.fromarray(renderer.render()))
                return pictures, f"fell after {int(steps) * biped_env.ACTION_SECONDS:.2f} s"
    return pictures, "no fall"


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw one episode of the trained biped into a GIF.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--weights", type=Path, help="file of the weights; by default yours, checkpoints/policy.npz, "
                        "or else the walk of the lesson, policies/walk.npz")
    parser.add_argument("--seed", type=seed_number, default=0, help="number of the episode")
    parser.add_argument("--seconds", type=positive_seconds, default=8.0, help="how long, from the start (16 at most)")
    parser.add_argument("--out", type=Path, help="file of the GIF; by default next to the weights, policy.npz gives policy.gif")
    args = parser.parse_args()
    if args.out is not None and args.out.suffix != ".gif":
        sys.exit(f"The output file must end with .gif: {args.out}")

    path = find_weights(args.weights)
    if args.out is None:
        args.out = output_file(path, ".gif")
    policy = ppo.load_policy(path, biped_env.OBS_DIM, biped_env.ACTION_DIM)
    print(f"Weights: {path}")
    _, fall = rules_of(path)  # _: the reward, not needed to draw
    pictures, end = draw_episode(policy.best_action, args.seed, args.seconds, fall)
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # duration: milliseconds per picture; loop=0: repeat for ever.
        pictures[0].save(args.out, save_all=True, append_images=pictures[1:],
                         duration=round(1000 * biped_env.ACTION_SECONDS * ACTIONS_PER_PICTURE), loop=0)
    except OSError as error:
        sys.exit(f"Could not write the GIF {args.out}: {error}")
    size = args.out.stat().st_size
    print(f"GIF written: {args.out} ({len(pictures)} pictures, {size // 1024} KB; episode {args.seed}: {end})")
    if size > LARGEST:
        print(f"Warning: more than {LARGEST // 2**20} MB, too large for the repository; try fewer --seconds.")


if __name__ == "__main__":
    main()
