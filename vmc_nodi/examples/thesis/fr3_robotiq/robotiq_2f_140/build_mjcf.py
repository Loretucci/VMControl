"""Costruisce robotiq_2f_140.xml (MJCF) a partire da robotiq_2f_140.urdf.

L'URDF descrive ogni dito come catena aperta e accoppia i giunti con <mimic>,
che MuJoCo ignora. Qui:
  1. chiudiamo il quadrilatero di ogni dito con un vincolo `connect` tra
     inner_knuckle e inner_finger (il quadrilatero e' un parallelogramma, quindi
     il punto di chiusura e' fisso in entrambi i corpi su tutta la corsa);
  2. accoppiamo dito destro e sinistro: right_outer_knuckle_joint = -finger_joint
     (come il mimic dell'URDF). Gli altri mimic sono garantiti dalla chiusura;
  3. controlliamo finger_joint in posizione con un vincolo di uguaglianza
     (`gripper_position`), senza attuatori: 0 = aperto, 0.7 = chiuso;
  4. escludiamo i contatti interni tra le maglie dello stesso dito e con la base.

Uso: python3 build_mjcf.py
"""
import mujoco

URDF = "robotiq_2f_140.urdf"
OUT = "robotiq_2f_140.xml"
SIDES = ("left", "right")
GRIPPER_MASS = 1.025  # kg, massa totale del gripper (Desk)

spec = mujoco.MjSpec.from_file(URDF)

# Punto di chiusura nel frame di inner_knuckle, calcolato alla configurazione q = 0
# (MuJoCo ricava il punto corrispondente su inner_finger dalla stessa configurazione).
model = spec.compile()
data = mujoco.MjData(model)
mujoco.mj_kinematics(model, data)


def anchor(side):
    jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    outer = "finger_joint" if side == "left" else "right_outer_knuckle_joint"
    a = data.xanchor[jid(outer)]
    b = data.xanchor[jid(f"{side}_inner_knuckle_joint")]
    c = data.xanchor[jid(f"{side}_inner_finger_joint")]
    d = c + (b - a)  # quarto vertice del parallelogramma
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_inner_knuckle")
    return data.xmat[bid].reshape(3, 3).T @ (d - data.xpos[bid])


# 1. Chiusura dei quadrilateri
for side in SIDES:
    eq = spec.add_equality()
    eq.name = f"{side}_loop"
    eq.type = mujoco.mjtEq.mjEQ_CONNECT
    eq.objtype = mujoco.mjtObj.mjOBJ_BODY
    eq.name1 = f"{side}_inner_knuckle"
    eq.name2 = f"{side}_inner_finger"
    eq.data[:3] = anchor(side)
    eq.solref = [0.005, 1]

# 2. Accoppiamento destro/sinistro (mimic multiplier = -1)
eq = spec.add_equality()
eq.name = "right_mimic"
eq.type = mujoco.mjtEq.mjEQ_JOINT
eq.objtype = mujoco.mjtObj.mjOBJ_JOINT
eq.name1 = "right_outer_knuckle_joint"
eq.name2 = "finger_joint"
eq.data[:5] = [0, -1, 0, 0, 0]
eq.solref = [0.005, 1]

# Smorzamento e armatura: le maglie sono leggere (~10-30 g), senza questi
# termini il sistema vincolato oscilla.
for j in spec.joints:
    j.damping[0] = 0.1
    j.armature = 0.001

# Massa: l'URDF da' 0.395 kg in tutto, il gripper reale pesa 1.025 kg (valore
# impostato in Desk). La differenza va sulla base, con l'inerzia scalata dello
# stesso fattore (stessa distribuzione, densita' maggiore); il CoM resta quello
# dell'URDF.
base = spec.body("robotiq_140_base_link")
others = sum(model.body_mass) - base.mass
scale = (GRIPPER_MASS - others) / base.mass
base.mass *= scale
base.fullinertia = base.fullinertia * scale

# 3. Controllo in posizione senza attuatore: vincolo finger_joint = q_target.
# Con joint2 vuoto il vincolo e' q1 = polycoef[0], quindi il riferimento si
# cambia a runtime con model.eq_data[id, 0] = q_target (0 = aperto, 0.7 = chiuso).
# Cosi' il gripper non occupa posti in data.ctrl. Con solimp alto l'errore a
# regime resta < 1e-3 rad nonostante gravita' e smorzamento; con solref 0.02 un
# gradino 0 -> 0.7 si assesta in ~0.14 s (per un moto piu' lento, far variare il
# riferimento a rampa).
eq = spec.add_equality()
eq.name = "gripper_position"
eq.type = mujoco.mjtEq.mjEQ_JOINT
eq.objtype = mujoco.mjtObj.mjOBJ_JOINT
eq.name1 = "finger_joint"
eq.data[:5] = [0, 0, 0, 0, 0]
eq.solref = [0.02, 1]
eq.solimp[:3] = [0.99, 0.999, 0.001]

# 4. Contatti interni allo stesso dito e con la base
for side in SIDES:
    links = [f"{side}_{n}" for n in ("outer_knuckle", "outer_finger", "inner_knuckle", "inner_finger")]
    for i, b1 in enumerate(links):
        for b2 in links[i + 1:]:
            ex = spec.add_exclude()
            ex.bodyname1, ex.bodyname2 = b1, b2
    # La base e' saldata al mondo, quindi il filtro automatico padre-figlio di
    # MuJoCo non si applica: senza esclusioni le maglie partono compenetrate.
    for b in links:
        ex = spec.add_exclude()
        ex.bodyname1, ex.bodyname2 = "robotiq_140_base_link", b

spec.compile()
with open(OUT, "w") as f:
    f.write(spec.to_xml())
print(f"Scritto {OUT}")
