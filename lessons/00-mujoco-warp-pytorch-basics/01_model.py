"""Step 1: load the pendulum model and look at what MuJoCo built from it.

The model is written in pendulum.xml, in MuJoCo's MJCF format. Loading it
turns the XML text into an MjModel: MuJoCo counts the bodies and joints,
computes the masses from the shapes and densities, and stores the settings of
the simulation such as the timestep. This script prints part of it.

Run: python 01_model.py
"""

import mujoco

# MODEL_PATH and load_model come from pendulum.py, next to this script.
from pendulum import MODEL_PATH, load_model

model = load_model()  # an MjModel: everything that does not change during a simulation

print(f"Model loaded from {MODEL_PATH.name}")
# nbody counts the world itself as body 0, which is why there are 3 bodies
# for a pendulum made of 2 pieces.
print(f"  bodies:             {model.nbody}  (the world, the bar, the ball)")
print(f"  joints:             {model.njnt}  (the pivot)")
# nv: the number of degrees of freedom, the independent ways the system can
# move. A hinge joint adds one: its angle.
print(f"  degrees of freedom: {model.nv}  (one angle is enough to describe the pendulum)")
print(f"  geoms:              {model.ngeom}  (floor, rod, ball: the shapes that are drawn)")
print(f"  timestep:           {model.opt.timestep} s")

# Start at 1 to skip body 0, the world, which has no mass.
# mj_id2name turns a body number back into the name written in the XML.
for body in range(1, model.nbody):
    print(f"  mass of {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)!r}: {model.body_mass[body]:.3f} kg")
