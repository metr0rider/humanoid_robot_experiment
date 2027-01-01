"""Draw the pendulum at three angles, with what the agent observes there (PNG).

    python draw_angles.py                            writes checkpoints/angles.png
                                                     (the picture of the lesson is results/angles.png)

Three pictures drawn by MuJoCo, side by side: hanging (0 degrees), horizontal
(90 degrees) and upright (180 degrees), each with its sine, its cosine and the
observation the agent receives there, at rest. No window and no GPU are needed.
"""

import os

# EGL draws without a screen. It must be chosen before mujoco is imported (lesson 00).
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402 (imported after setting MUJOCO_GL on purpose)
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # draw into a file, without a window (lesson 00)
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import torch  # noqa: E402

import pendulum_env  # noqa: E402
from pendulum import TRAINED  # noqa: E402

ANGLES = {"hanging": 0, "horizontal": 90, "upright": 180}  # degrees
SIZE = 240  # width and height of each picture, in pixels


def observation_at(degrees: float) -> list[float]:
    """The three numbers the agent observes at this angle, at rest."""
    angle = torch.tensor([math.radians(degrees)])
    return pendulum_env.observe(angle, torch.zeros(1))[0].tolist()


def draw_angles(out: Path) -> None:
    """Draw the three pictures with their numbers into one PNG file."""
    model = pendulum_env.load_model()
    data = mujoco.MjData(model)
    figure, axes = plt.subplots(1, len(ANGLES), figsize=(9, 3.8))
    with mujoco.Renderer(model, SIZE, SIZE) as renderer:  # "with" frees the GPU context
        for ax, (name, degrees) in zip(axes, ANGLES.items()):
            pendulum_env.put_at(model, data, math.radians(degrees), 0.0)
            renderer.update_scene(data, camera="side")
            ax.imshow(renderer.render())
            ax.set_axis_off()
            # cos(90 degrees) is -0.00000004 for the computer: rounded first, then
            # + 0.0 turns -0.0 into 0.0, so that no "-0.00" is written.
            sine, cosine, speed = (round(number, 2) + 0.0 for number in observation_at(degrees))
            ax.set_title(f"{name}: {degrees} degrees")
            ax.text(0.5, -0.06, f"sin {sine:.2f}   cos {cosine:.2f}   speed/8 {speed:.2f}",
                    transform=ax.transAxes, ha="center", va="top")
    figure.suptitle("What the agent observes, at rest")
    figure.tight_layout()
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(out, dpi=100)
    except OSError as error:
        sys.exit(f"Could not write the picture {out}: {error}")
    finally:
        plt.close(figure)
    print(f"Written: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the pendulum at three angles, with what the agent observes.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", type=Path, default=TRAINED.with_name("angles.png"), help="file of the picture")
    args = parser.parse_args()
    if args.out.suffix != ".png":
        sys.exit(f"The output file must end with .png: {args.out}")
    draw_angles(args.out)


if __name__ == "__main__":
    main()
