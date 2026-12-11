"""Aggancia il Robotiq 2F-140 (robotiq_2f_140/robotiq_2f_140.xml) al FR3 di Menagerie.

Il gripper viene attaccato ad `attachment_site` di fr3_link7, cioe' alla flangia
(107 mm lungo z di link7). Scrive:
  - fr3_robotiq.xml        modello robot + gripper
  - scene_fr3_robotiq.xml  scena con pavimento e luci (come scene.xml di Menagerie)

Prima di eseguirlo, robotiq_2f_140.xml va generato con robotiq_2f_140/build_mjcf.py.

Uso: python3 build_fr3_robotiq.py
"""
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FR3_XML = os.path.expanduser("~/Scrivania/Tesi/mujoco_menagerie/franka_fr3/fr3.xml")
GRIPPER_XML = os.path.join(HERE, "robotiq_2f_140", "robotiq_2f_140.xml")
OUT = os.path.join(HERE, "fr3_robotiq.xml")
SCENE = os.path.join(HERE, "scene_fr3_robotiq.xml")

# Montaggio sulla flangia.
# Rotazione attorno a z della flangia: +45 gradi allinea la direzione di chiusura
# delle dita (asse x del gripper) all'asse y del frame della Franka Hand, che e'
# ruotata di -45 gradi rispetto a link7.
# [NEW 30/10/2026] +90 deg checked in the lab against the real gripper (+45 and -45 were wrong): use H3 with --tool-yaw 90
MOUNT_YAW = np.pi / 2
# Spessore della flangia adattatrice ISO 31.5 -> Robotiq (0 = gripper a contatto
# con la flangia).
# [NEW 18/11/2026] 0.032 = Desk TCP (0.244) - model fingertips without adapter (0.212): works in the lab.
# To be measured when precision matters (the lab URDF says 17 mm).
MOUNT_OFFSET = 0.032
# TCP: punto in cui si toccano i pad a gripper chiuso (finger_joint = 0.7),
# a 200.7 mm dalla base del gripper.
TCP_Z = 0.2007

HOME_ARM = [0, 0, 0, -1.57079, 0, 1.57079, -0.7853]


def absolute_meshes(spec, xml_path):
    """Rende assoluti i percorsi delle mesh.

    to_xml() scrive un solo meshdir per tutto il modello, quindi i percorsi
    dei due modelli (assets/ per FR3, ./ per il gripper) vanno resi espliciti.
    """
    meshdir = os.path.join(os.path.dirname(xml_path), spec.meshdir)
    for mesh in spec.meshes:
        mesh.file = os.path.join(meshdir, mesh.file)
    spec.meshdir = ""


fr3 = mujoco.MjSpec.from_file(FR3_XML)
gripper = mujoco.MjSpec.from_file(GRIPPER_XML)
absolute_meshes(fr3, FR3_XML)
absolute_meshes(gripper, GRIPPER_XML)
fr3.modelname = "fr3_robotiq_2f_140"

# Il keyframe di Menagerie ha 7 valori: lo rifacciamo dopo l'aggancio.
fr3.delete(fr3.key("home"))

site = fr3.site("attachment_site")
site.pos = [0, 0, 0.107 + MOUNT_OFFSET]
site.quat = [np.cos(MOUNT_YAW / 2), 0, 0, np.sin(MOUNT_YAW / 2)]
root = site.attach_body(gripper.body("robotiq_base_link"), "", "")

# Escludi l'attrito secco dei giunti del FR3 da tutta la pinza.
robotiq_defaults = fr3.add_default("robotiq", fr3.find_default("fr3"))
robotiq_defaults.joint.frictionloss = 0
root.childclass = robotiq_defaults.name

# [NEW 18/11/2026] Adapter between flange and gripper: visual only (no contacts, no mass: gripper mass = Desk)
if MOUNT_OFFSET > 0:
    adapter = fr3.body("fr3_link7").add_geom()
    adapter.name = "robotiq_adapter"
    adapter.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    adapter.size = [0.0375, MOUNT_OFFSET / 2, 0]
    adapter.pos = [0, 0, 0.107 + MOUNT_OFFSET / 2]
    adapter.contype = adapter.conaffinity = 0
    adapter.group = 1
    adapter.density = 0
    adapter.rgba = [0.6, 0.6, 0.6, 1]

# TCP con gli stessi assi della flangia ruotata: z = avvicinamento,
# x = direzione di chiusura delle dita. robotiq_base_link e' ruotato di +90 gradi
# attorno a z (vedi URDF), quindi il sito lo compensa con -90 gradi.
tcp = root.add_site()
tcp.name = "tcp"
tcp.pos = [0, 0, TCP_Z]
tcp.quat = [np.cos(-np.pi / 4), 0, 0, np.sin(-np.pi / 4)]
tcp.size = [0.005, 0.005, 0.005]
tcp.rgba = [1, 0, 0, 1]
tcp.group = 4

# link7 e la base del gripper non sono padre-figlio diretti (in mezzo c'e'
# robotiq_base_link, senza geometrie), quindi il filtro automatico non basta.
ex = fr3.add_exclude()
ex.bodyname1, ex.bodyname2 = "fr3_link7", "robotiq_140_base_link"

model = fr3.compile()
key = fr3.add_key()
key.name = "home"
key.qpos = HOME_ARM + [0] * (model.nq - len(HOME_ARM))
key.ctrl = HOME_ARM + [0] * (model.nu - len(HOME_ARM))
fr3.compile()

# Nel file scritto i percorsi tornano relativi, cosi' la cartella resta spostabile
# insieme a mujoco_menagerie (to_xml ricompila, quindi si sostituisce nel testo).
xml = fr3.to_xml()
for mesh in fr3.meshes:
    xml = xml.replace(f'file="{mesh.file}"', f'file="{os.path.relpath(mesh.file, HERE)}"')
# La classe di default (vuota) del gripper agganciato senza prefisso viene
# scritta come <default/> senza nome, che il parser XML rifiuta.
xml = xml.replace("    <default/>\n", "")
with open(OUT, "w") as f:
    f.write(xml)

with open(SCENE, "w") as f:
    f.write(f"""<mujoco model="fr3 robotiq scene">
  <include file="{os.path.basename(OUT)}"/>

  <statistic center="0.3 0 0.4" extent="1"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
""")
print(f"Scritti {os.path.basename(OUT)} e {os.path.basename(SCENE)}")
