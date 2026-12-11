# Comandi di laboratorio: H5 doppia molla (aggiornato 23/11/2026, commit `ffbfce9`)

Sostituisce `COMANDI_H4_H5_pick_place.md` (16/11, usava `H5_grasp.py --attractor double`, ora superato) e
`COMANDI_H5_esperimenti_20-11.md`. Omar presente, stop in mano. **La Robotiq è alimentata a parte: lo stop del Franka
non la ferma** (§7).

> Dal 23/11 H5 è cambiato (TCP a pinza chiusa, goal che segue la pallina anche dopo una presa mancata, altezza di presa
> dalla pallina, pezza `--camera-offset`). **Provato solo in simulazione**: prima la prova a vuoto.

---

## 0. Codice sul PC GPU (terminale normale, senza venv)
```
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10
git status
git diff --stat
git pull
git log --oneline -1
```
Se `git status` mostra modifiche locali (es. quelle fatte in lab il 20/11): **prima** `git diff`, copiarle, poi
`git stash` e `git pull`. In cima deve esserci `ffbfce9` (o successivo).

## 1. Driver del robot (PC del Julia, container `franka_ros2_humble`, `ROS_DOMAIN_ID=0`)
```
ros2 launch franka_bringup example.launch.py controller_names:=torque_subscriber_controller
```

## 2. Ambiente in ogni terminale del PC GPU (una riga alla volta)
```
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0
export FASTRTPS_DEFAULT_PROFILES_FILE=~/fastdds_robotnet.xml
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10
```
Per H5 in più: `source ~/venvs/vmc/bin/activate` e `export MUJOCO_MENAGERIE_PATH=~/Scrivania/Tesi/mujoco_menagerie`.

## 3. Nodi
**T1 camera** (venv `yolo`, Zivid Studio chiuso). `--period 0.2` = più reattiva (default 0.5):
```
source ~/venvs/yolo/bin/activate
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/examples/thesis
python3 zivid_ball_node.py --device 0 --period 0.2
```
**T2 mano** (venv `vmc`; se `id -nG | grep -o dialout` non stampa niente: `newgrp dialout` DA SOLO, poi rifare §2):
```
source ~/venvs/vmc/bin/activate
python3 examples/thesis/gripper_node.py
```
**T3 verifica**: `ros2 topic hz /robot1/franka/joint_states` (~1000 Hz), `ros2 topic hz /h4/ball_pose` (~3–5 Hz con
`--period 0.2`), `ros2 topic echo /h4/ball_pose --once`, `ros2 topic hz /gripper/current_distance` (~10 Hz).

---

## 4. H5 (T4, dalla radice del repo)

**4a. A vuoto** (il robot non si muove):
```
python3 examples/thesis/H5_grasp_double_spring.py --update-state --publish-torques --torque-pub-topic /prova/coppie --scene examples/thesis/fr3_robotiq/scene_h5.xml --table-z 0.0156 --drop 0.57 -0.23 --command-gripper --grasp-width 0.10 --gripper-kp 100 --gripper-torque 5 --stiffness 1500 --max-force 2 --soft-stiffness 150 --soft-force 9 --damping 40 --funnel-force 20 --funnel-slope 2.5 --table-force 15 --tip-clearance 0.02 --table-d0 0.012 --close-tol 0.015 --drop-tol 0.015
```
Controllare all'avvio:
- `Publishing computed torques on: /prova/coppie`
- `TCP = fingertips closed on the object: 0.3690 m from fr3_link7 (--offset 0.2620 from the flange)`
- `TEMPORARY PATCH: camera offset [ 8.6  3.  18.2] mm subtracted from every ball`
- `table plane z = 0.0156`, `Drop point: [0.57 -0.23 ...]`
- goal di presa (riga di stato) con la pallina sul tavolo: z ≈ 0.036 come prima.

**4b. Attivo**: stesso comando **senza** `--torque-pub-topic /prova/coppie`.

Varianti:
- conferma a scatto singolo (più reattiva, nessuna protezione dai falsi positivi): aggiungere `--confirm-tol 0`;
- resta fermo 1–2 cm sopra la pallina senza chiudere: `--max-force 3`;
- dopo una nuova calibrazione della camera: `--camera-offset 0 0 0`.

Prima di ogni prova: robot in posa alta (punte ≥ 15 cm dal tavolo, gomito in alto): è la posa "home".

---

## 5. Esperimenti e comportamento atteso (codice del 23/11)

| # | Cosa fare | Atteso |
|---|---|---|
| E1 | ciclo normale | `command 100 mm` → discesa → `command 1 mm` → `hold 1` → deposito → `command 110 mm` → home |
| E2 | spostare la pallina **durante la chiusura**, fuori dalla mano | quando la camera la conferma il goal si sposta e il braccio la segue chiudendo; alla presa mancata **resta sulla pallina nuova** (non va a home), riapre, scende, la prende |
| E3 | togliere la pallina durante l'avvicinamento | la misura vecchia non scade: chiude sul vuoto → presa mancata → home. Rimettendola altrove: nuova presa |
| E4 | togliere la pallina dalla mano durante il trasporto | goal di nuovo `pick` sull'ultima pallina accettata (può essere a mezz'aria): stop pronto |
| E5 | **pallina tenuta in mano** (ferma, Omar presente, forza bassa) | presa alla sua altezza: TCP 13 mm sotto il centro misurato (dopo la pezza `--camera-offset`) |
| E6 | pallina di misura diversa | il nodo accetta raggi 28–38 mm; fuori: nessuna pubblicazione |
| E7 | mela (codice com'è) | YOLO cerca la classe 49 "orange": probabilmente non vista |

Mela riconosciuta (solo PC GPU, NON committare): in `percezione/sfera_presa.py` `CLASS=47`, `BALL_RADIUS_MM` = raggio
della mela, `MAX_RADIUS_ERR_MM = 8.0`; H5 con `--grasp-width 0.12`. Poi `git checkout examples/thesis/percezione/sfera_presa.py`.

Annotare: righe `[gripper]`, riga di stato, tempi, video.

---

## 6. Simulazione sul portatile (da `examples/thesis/`, niente `--offset`)
```
python3 H5_grasp_double_spring.py --scene fr3_robotiq/scene_h5.xml --sim-ball 0.627 0.085 0.0486 --drop 0.57 -0.23 --table-z 0.0156
```

## 7. Emergenza
- Braccio: stop del Franka (poi sbloccare nel Desk).
- Mano: `ros2 topic pub --once /gripper/stop std_msgs/msg/Bool "{data: true}"` (sblocco: `"{data: false}"`).
