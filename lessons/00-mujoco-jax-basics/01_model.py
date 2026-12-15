"""Step 1: load the pendulum model and look at what MuJoCo built from it."""

import mujoco

from pendulum import MODEL_PATH, load_model

model = load_model()  # an MjModel: everything that does not change during a simulation

print(f"Model loaded from {MODEL_PATH.name}")
print(f"  bodies:             {model.nbody}  (the world, the bar, the ball)")
print(f"  joints:             {model.njnt}  (the pivot)")
print(f"  degrees of freedom: {model.nv}  (one angle is enough to describe the pendulum)")
print(f"  geoms:              {model.ngeom}  (floor, rod, ball: the shapes that are drawn)")
print(f"  timestep:           {model.opt.timestep} s")
for body in range(1, model.nbody):
    print(f"  mass of {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)!r}: {model.body_mass[body]:.3f} kg")
