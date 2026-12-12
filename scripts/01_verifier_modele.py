import mujoco
import os

model = mujoco.MjModel.from_xml_path(os.getcwd()+"/models/pendule.xml")

print("Modèle chargé correctement")
print("Corps :", model.nbody)
print("Articulations :", model.njnt)
print("Degrés de liberté :", model.nv)
print("Géométries :", model.ngeom)
print("Pas de temps :", model.opt.timestep)