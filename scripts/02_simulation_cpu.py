
import mujoco
import numpy as np
import os

model = mujoco.MjModel.from_xml_path(os.getcwd()+"/models/pendule.xml")
data = mujoco.MjData(model)

# Départ avec le pendule légèrement écarté de la verticale.
data.qpos[0] = 0.6

duree = 5.0
nombre_pas = int(duree / model.opt.timestep)

for i in range(nombre_pas):
    mujoco.mj_step(model, data)

    if i % 250 == 0:
        print(
            f"t={data.time:.2f}s",
            f"angle={data.qpos[0]:.3f} rad",
            f"vitesse={data.qvel[0]:.3f} rad/s",
        )

print("Simulation terminée")
