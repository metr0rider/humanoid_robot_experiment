"""Measure the gait of trained bipeds: steps, lifted feet, likeness of the left and right steps.

Usage: gait.py WEIGHTS.npz [...]

A measurement script of step 5 (2026-12-18, see ../reglages-recompense.md),
not part of the lesson, nor maintained. For each file: episodes 0 to 9 of
lesson 02, 16 s each, in native MuJoCo, with the window's rules
(biped_env.act_once, the fall of the lesson). The steps are counted by
biped_env.gait_reward with its default step_gap (0.10 m), as the training
counts them. Prints, over the 10 episodes:
- steps per second;
- seconds per second with one foot in the air and the other on the ground
  (whatever the length of the lift);
- the mean difference between a step and the previous one (length and
  duration, each divided by their mean, then added: 0 for alike steps);
- the mean length and duration of the steps of each foot.
"""
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "lessons" / "02-biped-walking"))
import biped_env as b  # noqa: E402
import ppo  # noqa: E402

for name in sys.argv[1:]:
    policy = ppo.load_policy(Path(name), b.OBS_DIM, b.ACTION_DIM)
    model = b.load_model()
    data = mujoco.MjData(model)
    steps, lifted, seconds, differences = 0, 0.0, 0.0, []
    by_foot = {1.0: [], -1.0: []}  # (length, duration) of the steps with the left (1) or right (-1) foot in front
    for seed in range(10):
        b.put_at(model, data, b.episode_start(seed))
        gait = b.Gait.start(1)
        for _ in range(b.EPISODE_STEPS):
            positions, _ = b.act_once(model, data, policy.best_action)
            forward, height = b.feet_of(positions)
            before = b.Gait(**{key: value.clone() for key, value in vars(gait).items()})
            count, gait = b.gait_reward(gait, forward, height, b.RewardSettings(step_points=1.0))
            steps += int(count.item())
            up = height[0] > b.RewardSettings().lift_height
            lifted += b.ACTION_SECONDS * bool(up[0] ^ up[1])
            seconds += b.ACTION_SECONDS
            if count.item() and before.ahead.item() != 0:  # a step has just ended
                length, duration = gait.last_length.item(), gait.last_duration.item()
                by_foot[before.ahead.item()].append((length, duration))
                if before.last_length.item() > 0:
                    old_length, old_duration = before.last_length.item(), before.last_duration.item()
                    differences.append(abs(length - old_length) / ((length + old_length) / 2)
                                       + abs(duration - old_duration) / ((duration + old_duration) / 2))
            if b.is_falling(positions).any():
                print(f"{name}: episode {seed} leans or sinks at some point (not a fall unless it lasts)")
                break

    def mean(values):
        return sum(values) / len(values) if values else float("nan")

    feet = " | ".join(
        f"{side} foot in front: {mean([s[0] for s in by_foot[key]]):.2f} m, {mean([s[1] for s in by_foot[key]]):.2f} s"
        for side, key in (("left", 1.0), ("right", -1.0)))
    print(f"{name}: {steps / seconds:.2f} steps/s | one foot up {lifted / seconds:.2f} s/s | "
          f"difference between steps {mean(differences):.2f} | {feet}")
