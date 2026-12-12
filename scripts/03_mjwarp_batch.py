
import mujoco
import mujoco_warp as mjw
import warp as wp
import os

wp.init()
wp.set_device("cuda:0")

# Compilation du modèle XML sur le CPU.
print(os.getcwd())
model_cpu = mujoco.MjModel.from_xml_path(os.getcwd()+"/models/pendule.xml")

# Transfert du modèle vers le GPU.
model_gpu = mjw.put_model(model_cpu)

# 256 pendules indépendants, simulés en parallèle.
nworld = 256
data_gpu = mjw.make_data(model_cpu, nworld=nworld)

# Une position initiale différente pour chaque pendule.
angles = [
    [0.2 + 0.8 * i / (nworld - 1)]
    for i in range(nworld)
]

wp.copy(
    data_gpu.qpos,
    wp.array(angles, dtype=float),
)

# Exécuter 500 pas de physique.
for _ in range(500):
    mjw.step(model_gpu, data_gpu)

wp.synchronize_device("cuda:0")

# Rapatrier les résultats sur le CPU pour les afficher.
qpos = data_gpu.qpos.numpy()

print("Périphérique :", wp.get_device("cuda:0"))
print("Nombre de mondes :", nworld)
print("Angle du premier pendule :", qpos[0, 0])
print("Angle du dernier pendule :", qpos[-1, 0])
print("Simulation GPU terminée")
