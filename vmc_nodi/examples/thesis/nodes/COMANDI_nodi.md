# Comandi: architettura a nodi (branch `nodi`, aggiornato 26/11/2026 sera)

Contratto (messaggi, topic, QoS, regole): `claude/20_architettura_a_nodi.md` nel progetto TESI.
Ogni chat aggiorna la **sua** sezione quando il suo nodo cambia. H5 di oggi (branch `antonio`): `docs/COMANDI_H5_lab.md`.

Percorsi: tutti i file nuovi stanno in `examples/thesis/nodes/` (spostamento del 24/11, vedi §0).

| File | Nodo / ruolo | Chat |
|---|---|---|
| `nodes/interfaces.py` | messaggi come dataclass + tabella topic/QoS | Refactoring H5 → architettura a nodi |
| `nodes/vmc_node.py` | il `vmc` (ex `H5_nodes.py`, rinominato al passo 7): loop a 1 kHz, meccanismo di H5, camera e mano finte in simulazione | Refactoring H5 → architettura a nodi |
| `nodes/pgoal.py`, `pwhere.py`, `pgripper.py` | logica degli orchestratori (classi, senza ROS, unica copia) | Refactoring H5 → architettura a nodi |
| `nodes/pgoal_node.py`, `pwhere_node.py`, `pgripper_node.py`, `orchestrators_node.py` | nodi ROS degli orchestratori (da soli o in un processo) | Refactoring H5 → architettura a nodi |
| `nodes/diagnosis_node.py` | diagnosi: frequenze, buchi dei `joint_states`, `FAULT` (solo log) | Refactoring H5 → architettura a nodi |
| `nodes/launch/pick_place.launch.py` | launch di tutto (simulazione e lab) + rosbag | Refactoring H5 → architettura a nodi |
| `nodes/gripper_node.py` | driver della mano (`/gripper/state`) | Gripper Robotiq 2F-140 |
| `nodes/camera_node.py` | camera: acquisizione + percezione, 2 thread | YOLO per segmentazione mele |

---

## 0. Spostamento nella cartella `nodes/` (una volta sola, portatile, radice del repo)
Da fare **quando nessuna chat sta scrivendo** `H5_nodes.py` o `gripper_node.py`, dopo aver committato il lavoro:
```
git mv examples/thesis/H5_nodes.py examples/thesis/nodes/H5_nodes.py
git mv examples/thesis/gripper_node.py examples/thesis/nodes/gripper_node.py
git add examples/thesis/nodes/COMANDI_nodi.md
git commit -m "nodes: all node-architecture files in examples/thesis/nodes/"
```
Dopo lo spostamento `H5_nodes.py` va corretto (lo fa la chat del refactoring): deve aggiungere al `sys.path` sia la radice
del repo (`mujoco_vmc`, un livello in più di prima) sia `examples/thesis` (`vmc_common`, `vmc_fields`, `nodes.interfaces`),
come fa già `camera_node.py`. `gripper_node.py` non importa file locali: si sposta senza modifiche.
Sul branch `antonio` resta tutto com'era (H5 e il vecchio `gripper_node.py` per le prove in lab).

---

## 1. Ambiente

**Portatile** (fuori da Docker, senza venv, in ogni terminale):
```
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=1        # a casa: i messaggi restano sul portatile
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/examples/thesis
```
**PC GPU** (fuori da Docker, in ogni terminale; niente `ROS_LOCALHOST_ONLY`):
```
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0
export FASTRTPS_DEFAULT_PROFILES_FILE=~/fastdds_robotnet.xml
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10
git fetch && git checkout nodi && git pull
cd examples/thesis
```
Venv sul PC GPU: `source ~/venvs/vmc/bin/activate` (mano, VMC) oppure `source ~/venvs/yolo/bin/activate` (camera).

---

## 2. Messaggi (portatile)
```
python3 nodes/interfaces.py        # atteso: "interfaces.py: all checks passed"
```

### 2b. Pacchetto `vmc_msgs` (passo 2; `ros2_pkgs/vmc_msgs/`, build dalla radice del repo)
**Senza venv attivo** (`deactivate` se serve; la build usa il Python di sistema di ROS Humble). Una volta sola:
`sudo apt install python3-colcon-common-extensions` se `colcon` non esiste.
```
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10
source /opt/ros/humble/setup.bash
colcon build --base-paths ros2_pkgs --packages-select vmc_msgs
source install/setup.bash          # in OGNI terminale che usa vmc_msgs, dopo /opt/ros/humble/setup.bash
```
Le cartelle `build/`, `install/`, `log/` nella radice del repo sono ignorate da git. Verificato sul portatile il 24/11 (build 8 s, `ros2 interface show` e import Python ok). Ricompilare dopo ogni modifica a un
`.msg` (prima `rm -rf build/vmc_msgs install/vmc_msgs` se cambia un campo).
Verifica:
```
ros2 interface list | grep vmc_msgs                  # 4 righe: Ball, BallArray, GripperState, Target
ros2 interface show vmc_msgs/msg/Target              # costanti BALL/DROP/HOME, header, kind, tcp
ros2 interface show vmc_msgs/msg/GripperState
python3 -c "from vmc_msgs.msg import Ball, BallArray, GripperState, Target; print(GripperState.HOLDING, Target.DROP)"   # 2 2
```
L'ultima riga va provata anche **con il venv attivo** (PC GPU: `vmc` e `yolo`), dopo i due `source`: i nodi girano lì.

## 3. Simulazione sul portatile: `vmc` + orchestratori (DUE processi, ROS solo locale, tempo simulato)
**Passo 6 (25/11)**: `H5_nodes.py` (dal passo 7 **`vmc_node.py`**) è solo il **`vmc`**; `pgoal`, `pwhere`, `pgripper` stanno in
`nodes/orchestrators_node.py` (un executor a thread singolo; classi in `nodes/pgoal.py`, `nodes/pwhere.py`,
`nodes/pgripper.py`, unica copia; ogni nodo si lancia anche da solo: `nodes/pgoal_node.py`, `nodes/pwhere_node.py`,
`nodes/pgripper_node.py`). Riferimenti: tag `nodi-1b-ii` (un processo), commit del passo 5 (`pgripper` separato).

Il `vmc` in simulazione:
- riceve `/target` (latched: se gli orchestratori si fermano resta sull'ultimo) e pubblica `/vmc/tcp` (100 Hz),
  `/vmc/home` (posa iniziale = `HOME` + orientamento fisso, latched: `pwhere` non pubblica nulla prima di riceverla);
- pubblica **`/clock` = `data.time`**: gli orchestratori vanno lanciati con **`use_sim_time:=true`**, così lo stamp
  della cattura (camera finta) e gli istanti di chiusura / `HOLDING` (arrivo di `/gripper/state` in `pwhere`) sono
  sullo stesso orologio (decisione 17). In lab niente `/clock`: tutto sull'orologio di sistema del PC GPU;
- fa da **camera finta** (`/perception/balls`, ogni 0.5 s simulati, vuota se la mano copre la pallina) e da **mano
  finta** (`/gripper/state` a 10 Hz e a ogni cambio di stato, segue `/hand/finger_distance`).
Opzioni spostate dal `vmc` agli orchestratori: `--confirm-tol`, `--workspace`, `--drop-radius`,
`--grasp-below-centre`, `--ball-timeout` (+ quelle di `pgripper`). Tolte dal `vmc`: `--wait-target` (non aspetta più la
pallina), `--target-timeout` e `--gripper-object-topic` (26/11, non usate).
**Parametri condivisi (26/11)**: `--drop`, `--table-z`, `--tip-clearance`, `--grasp-width`, `--object-width-min/max`
esistono in più nodi e hanno **una sola fonte**: `DEFAULTS` in `nodes/interfaces.py` (drop 0.57 −0.23, tavolo 0.0156,
clearance 0.02, apertura 0.10, oggetto 0.035–0.085). Tutti i nodi partono da lì: per cambiarli in modo permanente si
cambia `DEFAULTS`; per una prova, con il launch (`drop:="X Y"`, `table_z:=...`, §7) che li passa uguali a tutti. A mano,
se se ne cambia uno, va dato **uguale** a tutti i processi.

In **ogni terminale** (portatile, fuori Docker, senza venv):
```
source /opt/ros/humble/setup.bash
source ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/install/setup.bash
export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=1
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/examples/thesis
```
```
T1 (orchestratori): python3 nodes/orchestrators_node.py --ros-args -p use_sim_time:=true
T2 (vmc):           python3 nodes/vmc_node.py --scene fr3_robotiq/scene_h5.xml --sim-ball 0.627 0.085 0.0486 --drop 0.57 -0.23 --table-z 0.0156
```
Simulazione veloce (SOLO simulazione): in T2 aggiungere
`--stiffness 5000 --max-force 3 --soft-stiffness 300 --soft-force 15 --carry-height 0.20 --funnel-slope 4 --floor-speed 0.5 --funnel-force 40`.
Controllo (terzo terminale): `ros2 topic info -v /target` (e `/goal_object`, `/vmc/home`, `/hand/finger_distance`:
RELIABLE + TRANSIENT_LOCAL da entrambi i lati), `ros2 topic echo /clock --once`; nessun warning di QoS incompatibile.

**Cosa guardare**: sequenza, errore al deposito, errore massimo (non i tempi). In T1 le righe `[pwhere] ... kind A -> B`
e `[pgripper] ... command X mm`; in T2 `[vmc] ... target A -> B`, `[gripper] ... received command`, e a fine corsa
`Largest orientation error` e `Ball at the end: ... distance from the drop point`.

| Prova | Come | Atteso |
|---|---|---|
| P1 ciclo normale | T1, poi T2 | `home → ball` (mano `open`), `1 mm`, `ball → drop` (`holding`), `110 mm`, `drop → home` + `100 mm`; stessa sequenza del passo 5 |
| P2 ordine invertito | T2, aspettare 3–5 s, poi T1 | prima di T1 il `vmc` resta fermo a casa (nessun `/target`); avviato T1: `first target: home`, alla prima cattura dopo l'avvio `home → ball`, poi il ciclo |
| P3 Ctrl+C su `pgripper` | T1 con `--nodes pgoal pwhere`, T3: `python3 nodes/pgripper_node.py --ros-args -p use_sim_time:=true`; dopo `ball → drop` Ctrl+C su T3, rilancio dopo 1–2 s | mano chiusa mentre T3 è spento; rilanciato: `first /target: drop`, `1 mm (drop, arrived False)`, poi `110 mm` al deposito |
| P4 Ctrl+C sugli orchestratori | P1; dopo `ball → drop` Ctrl+C su T1, rilancio dopo 1–2 s | il `vmc` resta sull'ultimo `/target` (`drop`) e la mano chiusa (ultimo comando); rilanciato: `[pwhere] first target: drop (hand holding)`, `[pgripper] first /target: drop`, `1 mm` poi `110 mm` al deposito, casa |
| E2 pallina spostata durante la chiusura | nel viewer: doppio clic sulla pallina, Ctrl + trascinamento destro di ~12 cm mentre le dita chiudono | misura nuova → `pgripper` **riapre** (`100 mm (ball, arrived False)`), scende sulla pallina nuova, presa, deposito, casa |
| E3 pallina tolta durante l'avvicinamento | togliere la pallina (fuori dal workspace) mentre il braccio scende; dopo la presa mancata rimetterla altrove | chiude sul vuoto → `ball → home (hand closed_empty)`; rimessa: `home → ball` alla prima cattura, presa, deposito, casa |
| E4 pallina vista nella mano | T1 con `--confirm-tol 0`, T2 con `--sim-occlusion 0` (la camera finta vede anche la pallina nella mano) | durante il trasporto `[pgoal] goal object [... z ≈ 0.15]` (a mezz'aria); dopo il rilascio `drop → home`, **mai** `drop → ball` (decisione 17: catturata prima dell'ultimo `HOLDING`) |

Limite noto di P4: se gli orchestratori vengono riavviati mentre la mano è `moving` (chiusura o apertura in corso),
`pwhere` riparte da `HOME` (non ricorda il `kind` precedente: il latch di `/target` muore con il suo publisher) e
attende uno stato stabile. Fare P4 durante il trasporto (`holding`).

Esiti della prova qui (25/11, simulazione veloce headless, due processi su un ROS finto in memoria con QoS, latch,
`/clock` e `use_sim_time`): P1, P2, P3, P4, E2, E3, E4 completi; pallina a **1.5–3.3 mm** dal deposito; errore
massimo **7.6–8.7°**; nessun warning di QoS. E4 di controllo (regola "dopo l'ultimo `HOLDING`" disattivata): dopo il
rilascio `drop → ball` verso la pallina vista a mezz'aria, chiusura sul vuoto → la prova distingue.

**Storico**: passo 5 (`pgripper` separato) P1–P3 sul portatile ok (deposito 2.6–3.3 mm, 7.8°); 1b-ii un processo,
ripetibile (decisione 20); 1b-i uguale a H5 (≤ 3·10⁻¹⁰ rad).

### 3b. In lab (PC GPU, dalla radice del repo, ambiente ROS di §1 + `source install/setup.bash`)
Prerequisito: §2b fatta **sul PC GPU** e import di `vmc_msgs` provato **con il venv `vmc` attivo**. Processi: driver
FR3 (PC del Julia), camera, driver mano, **orchestratori** (senza `use_sim_time`: orologio di sistema, come la camera)
e **`vmc`** (`vmc_node.py`, venv `vmc`). Tutti con il profilo Fast DDS e lo stesso `ROS_DOMAIN_ID` (§1).
- **Mano**: la comanda solo `pgripper` (`/hand/finger_distance`, RELIABLE + TRANSIENT_LOCAL).
- **Ingressi** (decisione 19): `pgoal` ascolta `/perception/balls` (`nodes/camera_node.py`), `pwhere` `/gripper/state`
  (`nodes/gripper_node.py`). **Prima** che camera (§5) e mano (§4) siano provate da sole: `vmc` con `--legacy-topics`
  (converte `/h4/ball_pose`, con la pezza `--camera-offset`, e `/gripper/current_distance` nei topic nuovi: lo stato della
  mano è imitato dall'apertura; camera `nodes/camera_node.py --device 0 --legacy-topic /h4/ball_pose`).
- `--table-z` del `vmc`: default 0.0156 (touch test, `DEFAULTS`); non si ricava più dalla pallina simulata.

Prova a vuoto con i topic legacy (coppie su `/prova/coppie`, mano su `/prova/gripper`: né il braccio né la mano si muovono):
```
T1: python3 examples/thesis/nodes/orchestrators_node.py --confirm-tol 0 --drop 0.57 -0.23 --table-z 0.0156 --cmd-topic /prova/gripper
T2: python3 examples/thesis/nodes/vmc_node.py --legacy-topics --gripper-cmd-topic /prova/gripper --update-state --publish-torques --torque-pub-topic /prova/coppie --scene examples/thesis/fr3_robotiq/scene_h5.xml --table-z 0.0156 --drop 0.57 -0.23 --grasp-width 0.10 --gripper-kp 100 --gripper-torque 5 --stiffness 1500 --max-force 2 --soft-stiffness 150 --soft-force 9 --damping 40 --funnel-force 20 --funnel-slope 2.5 --table-force 15 --tip-clearance 0.02 --table-d0 0.012
```
Con i topic nuovi: T2 senza `--legacy-topics` (camera e driver nuovi accesi). Controllo QoS: `ros2 topic info -v
/prova/gripper`. Nella prova a vuoto la mano vera non si muove: niente `holding`, nessuna presa: normale.
Prova attiva (Omar presente, stop in mano): togliere `--torque-pub-topic /prova/coppie` (T2) e `--cmd-topic
/prova/gripper` / `--gripper-cmd-topic /prova/gripper`. **Emergenza mano**: Ctrl+C su T1 **e** riapertura da
terminale (§6). Con T1 spento il `vmc` resta sull'ultimo `/target`: per fermare il braccio, stop del Franka.

---

## 4. Driver della mano `nodes/gripper_node.py`

### 4a. Senza mano: finto gripper (portatile, 3 terminali + 1 per i comandi)
```
T1: socat -d -d pty,raw,echo=0,link=/tmp/ttyGRIPPER pty,raw,echo=0,link=/tmp/ttyFAKE
T2: python3 tools/fake_robotiq.py --port /tmp/ttyFAKE --object-mm 50      # senza --object-mm: nessun oggetto
T3: python3 nodes/gripper_node.py --ros-args -p port:=/tmp/ttyGRIPPER
T4: ros2 topic echo /gripper/state            # data = [state, width, width_cmd, current]
```
`state`: 0 MOVING, 1 OPEN, 2 HOLDING, 3 CLOSED_EMPTY, 255 FAULT.

### 4b. Comandi da terminale: SEMPRE con QoS TRANSIENT_LOCAL
Il driver ascolta `/hand/finger_distance` con RELIABLE + **TRANSIENT_LOCAL**: un `ros2 topic pub` senza opzioni è
VOLATILE, quindi **incompatibile** (il messaggio non arriva, compare solo un warning di QoS). Usare:
```
ros2 topic pub --once -w 1 --qos-durability transient_local --qos-reliability reliable /hand/finger_distance std_msgs/msg/Float64 "{data: 0.001}"   # chiudi
ros2 topic pub --once -w 1 --qos-durability transient_local --qos-reliability reliable /hand/finger_distance std_msgs/msg/Float64 "{data: 0.10}"    # apri a 100 mm
ros2 topic pub --once -w 1 --qos-durability transient_local --qos-reliability reliable /hand/finger_distance std_msgs/msg/Float64 "{data: 0.14}"    # apri tutta
```
`-w 1` = aspetta di aver trovato il driver prima di pubblicare. Se `ros2 topic pub --help` non mostra `-w`: usare
`-r 10 -t 5` al posto di `--once -w 1`.

Esiti attesi (righe `state A -> B (after ... s)` nel log del driver):
| Azione | `state` |
|---|---|
| chiusura sul vuoto (finto gripper senza `--object-mm`) | MOVING → CLOSED_EMPTY |
| chiusura su un oggetto nell'intervallo 35–85 mm (`--object-mm 50`) | MOVING → HOLDING |
| chiusura su un oggetto fuori intervallo (`--object-mm 20`) | MOVING → CLOSED_EMPTY + warning "outside the object range" |
| apertura a 100 o 140 mm | MOVING → OPEN quando `|width − width_cmd| ≤ open_tol` (5 mm) |
| da 140 a 100 mm (le dita si chiudono) | resta MOVING fino a ~100 mm, poi OPEN (non subito) |
| nodo riavviato dopo un comando | riceve subito l'ultimo comando (TRANSIENT_LOCAL) **solo se il publisher è ancora vivo** (`pgripper`, oppure `ros2 topic pub -r 1 ...` lasciato aperto); con `--once` il publisher è già uscito e il driver riavviato non riceve niente |

### 4c. Mano vera (PC GPU, venv `vmc`)
Se `id -nG | grep -o dialout` non stampa niente: `newgrp dialout` da solo, poi rifare §1.
```
python3 nodes/gripper_node.py                                          # /dev/ttyUSB0
python3 nodes/gripper_node.py --ros-args -p speed:=30 -p force:=10     # prime prove: piano e piano
```
Stessi comandi e stessa tabella di §4b. Annotare dal log del driver quanto dura MOVING dopo ogni comando
(`state MOVING -> ... (after X s)`): serve per i timeout di `pwhere`. Riavviare il driver vuol dire anche riattivare la mano
(`rACT` 0 → 1): con un oggetto in presa, tenerlo con l'altra mano. I topic vecchi (`/gripper/current_distance`, `/gripper/object_detected`,
`/gripper/status`) sono ancora pubblicati. **Attenzione**: H5 di oggi e `H5_nodes.py` pubblicano `/hand/finger_distance`
come VOLATILE → **non comandano** questo driver (QoS incompatibile). Per le prove di H5 in lab usare il branch `antonio`
(vecchio driver) finché `pgripper`/`H5_nodes.py` non pubblicano TRANSIENT_LOCAL.

---

## 5. Camera `nodes/camera_node.py` (PC GPU, venv `yolo`, Zivid Studio e altri nodi camera chiusi)
Una cattura salvata, senza ROS (atteso con la pezza ≈ [0.6791, −0.0473, 0.0450] m):
```
python3 nodes/camera_node.py --once --zdf ~/Scrivania/Tesi/percezione/pallina/zdf/p05_pallina.zdf
```
Una cattura live, senza ROS:
```
python3 nodes/camera_node.py --once
```
Nodo ROS live (altro terminale: `ros2 topic echo /perception/balls`, `ros2 topic hz /perception/balls`):
```
python3 nodes/camera_node.py --device 0
```
Atteso: un messaggio a **ogni** cattura; con la pallina tolta o coperta dalla mano **lista vuota** (mai silenzio).
Con H5 di oggi (che ascolta il vecchio `/h4/ball_pose`): aggiungere `--legacy-topic /h4/ball_pose`.
Pezza della camera: default come H5 (messaggio "TEMPORARY PATCH"); `--camera-offset 0 0 0` per toglierla.

---

## 6. Emergenza
- **Braccio**: stop del Franka.
- **Mano** (lo stop del Franka non la ferma; `/gripper/stop` non esiste più nel nuovo driver): riaprire
  ```
  ros2 topic pub --once -w 1 --qos-durability transient_local --qos-reliability reliable /hand/finger_distance std_msgs/msg/Float64 "{data: 0.14}"
  ```
  e **Ctrl+C** sul processo che comanda la mano (H5 / orchestratori), altrimenti può ri-chiuderla. Ultima risorsa: 24 V.

---

## 7. Launch, diagnosi, rosbag (passo 7, 25/11)
**Un comando per tutto**: `nodes/launch/pick_place.launch.py`. Prima, nel terminale: `source /opt/ros/humble/setup.bash`,
`source ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/install/setup.bash`, `export ROS_DOMAIN_ID=0`; in lab anche
`export FASTRTPS_DEFAULT_PROFILES_FILE=~/fastdds_robotnet.xml` (senza, il launch in lab **si rifiuta di partire**). In
simulazione il launch mette da sé `ROS_LOCALHOST_ONLY=1`. Dalla radice del repo:
```
ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=sim                       # portatile
ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab                       # PC GPU, A VUOTO (default)
ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab legacy:=true          # a vuoto, topic vecchi
ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab dry_run:=false        # ROBOT SI MUOVE (Omar, stop)
```
| Processo | sim | lab |
|---|---|---|
| `vmc` (`vmc_node.py`) | robot simulato, camera e mano finte, `/clock` | `--update-state --publish-torques`, guadagni del lab (§3b); a vuoto: coppie su `/prova/coppie`; `legacy:=true` → `--legacy-topics` |
| orchestratori | `use_sim_time:=true` | `--confirm-tol 0`; a vuoto: comando mano su `/prova/gripper` |
| camera (venv `yolo`) | – | `camera_node.py --device 0` (`--legacy-topic /h4/ball_pose` con `legacy:=true`) |
| driver mano (venv `vmc`) | – | `gripper_node.py` (a vuoto riceve niente: `pgripper` scrive su `/prova/gripper`) |
| `diagnosis` | camera, mano (tempo simulato) | camera, mano, `joint_states` |
| rosbag | topic del contratto + `/clock` | topic del contratto + `joint_states` + coppie (o `/prova/coppie`, `/prova/gripper`) (+ topic vecchi con `legacy:=true`) |
Il driver FR3 (PC del Julia) non è nel launch. Quando il `vmc` termina (viewer chiuso, Ctrl+C) si ferma tutto.
Argomenti: `camera:=false`, `gripper:=false` (se lanciati a parte), `diagnosis:=false`, `record:=false`,
`bag_dir:=~/tesi_bags`, `python_vmc:=...`, `python_yolo:=...` (default `~/venvs/vmc/bin/python3`, `~/venvs/yolo/bin/python3`
in lab, `python3` in sim), `vmc_args:="..."`, `orch_args:="..."` (opzioni aggiunte), es. simulazione veloce:
`vmc_args:="--stiffness 5000 --max-force 3 --soft-stiffness 300 --soft-force 15 --carry-height 0.20 --funnel-slope 4 --floor-speed 0.5 --funnel-force 40"`.
**Parametri condivisi** (26/11, default da `DEFAULTS` di `interfaces.py`, passati dal launch a **tutti** i processi che li
usano): `drop:="0.57 -0.23"`, `table_z:=0.0156`, `tip_clearance:=0.02`, `grasp_width:=0.10` (vmc + pgripper),
`object_width_min:=0.035`, `object_width_max:=0.085` (vmc + driver della mano, come parametri ROS). Mai dentro `vmc_args` /
`orch_args`: i nodi non sarebbero più d'accordo. Esempio: `ros2 launch ... mode:=lab drop:="0.60 -0.20"`.
I comandi esatti di ogni processo sono stampati all'avvio (`[launch] vmc: ...`).

**Diagnosi** (`nodes/diagnosis_node.py`, anche da sola: `python3 nodes/diagnosis_node.py`): ogni secondo, per camera,
mano e `joint_states`, frequenza, età dell'ultimo messaggio, buco massimo; pubblica `/diagnostics` e scrive nel log solo
i **cambi di livello** + un riepilogo ogni 10 s. Soglie: camera < 1 Hz → WARN; mano `FAULT` → ERROR, < 5 Hz → WARN;
`joint_states` buco > 30 ms → WARN ("robot a scatti"), > 100 ms → ERROR (il controller azzera le coppie); qualunque stream
fermo da più di 2 s → ERROR; mai ricevuto → WARN "waiting". Nessun nodo reagisce (solo log). Guardare in diretta:
`ros2 topic echo /diagnostics`.

**Rosbag** (in `bag_dir`, default `~/tesi_bags/<mode>[_dry]_<data_ora>`):
```
ros2 bag info ~/tesi_bags/lab_dry_20261125_153000           # topic, numero di messaggi, durata
ros2 bag play ~/tesi_bags/lab_dry_20261125_153000 --clock   # rimanda in onda (+ /clock per i nodi con use_sim_time)
```
Per rileggere i `vmc_msgs` serve `source install/setup.bash`. Niente immagini nel bag (solo topic leggeri).

**Emergenza con il launch**: Ctrl+C sul terminale del launch ferma **tutti** i processi (anche `pgripper`: la mano resta
com'è, riaprire come in §6). Braccio: stop del Franka.

Esiti della prova qui (25/11, ROS finto): comandi costruiti dal launch controllati per `sim`, `lab`, `lab legacy`,
`lab dry_run:=false`; `lab` senza profilo Fast DDS → errore. Diagnosi: buco di 45 ms → WARN, 150 ms → ERROR, `FAULT` →
ERROR, camera ferma 3 s → ERROR "stopped", ritorno a OK; P1 con `vmc_node.py` + diagnosi: stessa sequenza, deposito 3.2 mm,
errore max 8.7°. Il launch vero (`ros2 launch`) **non** è stato provato qui (niente ROS): primo giro sul portatile.

### 7b. Giornata in lab con il launch: sequenza completa per terminale (tag `nodi-7` o successivo)
Omar presente, stop in mano. **La Robotiq è alimentata a parte: lo stop del Franka non la ferma** (§6). Tutti i terminali
del PC GPU sono **fuori da Docker**. Ogni riga dei blocchi va lanciata in ordine.

**PC del Julia, T0: driver del robot** (container `franka_ros2_humble`, `ROS_DOMAIN_ID=0`)
```
ros2 launch franka_bringup example.launch.py controller_names:=torque_subscriber_controller
```

**PC GPU, T1: codice e messaggi (una volta sola, terminale normale, senza venv)**
```
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10
git status                                  # modifiche locali? prima git diff, poi git stash
git fetch && git checkout nodi && git pull
git log --oneline -1                        # deve esserci "Step 7: vmc_node.py ..." (o successivo)
source /opt/ros/humble/setup.bash
colcon build --packages-select vmc_msgs
```
Se `colcon` dà errori: per oggi non serve (i formati sono ancora provvisori): nei terminali dopo saltare la riga
`source install/setup.bash`.

**PC GPU, T2: il launch** (il launch usa da sé `~/venvs/vmc/bin/python3` e `~/venvs/yolo/bin/python3`: **non**
attivare venv). Se `id -nG | grep -o dialout` non stampa niente: `newgrp dialout` DA SOLO, poi le righe sotto.
```
source /opt/ros/humble/setup.bash
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10
source install/setup.bash
export ROS_DOMAIN_ID=0
export FASTRTPS_DEFAULT_PROFILES_FILE=~/fastdds_robotnet.xml
export MUJOCO_MENAGERIE_PATH=~/Scrivania/Tesi/mujoco_menagerie
```
Robot in posa alta (punte ≥ 15 cm dal tavolo, gomito in alto) prima di ogni prova. Poi **una** delle prove sotto,
nell'ordine A → (B) → C; tra una e l'altra Ctrl+C su T2 (ferma tutto).

- **A. A vuoto, driver nuovi** (né il braccio né la mano si muovono):
  ```
  ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab
  ```
- **B. A vuoto, topic vecchi**, solo se in A camera o mano nuove non partono (vedi §4c, §5):
  ```
  ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab legacy:=true
  ```
- **C. Attiva: IL ROBOT SI MUOVE** (solo se A, o B, è pulita; Omar allo stop):
  ```
  ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab dry_run:=false
  ```
  (con i topic vecchi: aggiungere `legacy:=true`).

Controllare all'avvio di T2:
- 6 righe `[launch] ...`: vmc, orchestrators, camera, gripper, diagnosis, rosbag (A/B: vmc con `--torque-pub-topic
  /prova/coppie`, orchestrators con `--cmd-topic /prova/gripper`; C: **senza**);
- dal vmc: `Publishing computed torques on: /prova/coppie` (A/B), `TCP = fingertips closed on the object ...`,
  `table plane z = 0.0156`, `Drop point: [0.57 -0.23 ...]`; la pezza `TEMPORARY PATCH ...` la stampa la camera (A, C)
  o il vmc (B, `legacy:=true`): una sola volta, mai tutti e due;
- dalla diagnosi, dopo qualche secondo: `joint_states: OK` (≥ 900 Hz, buco < 30 ms), `camera: OK`, `gripper: OK`.

**PC GPU, T3: verifiche** (stesso ambiente di T2, righe 1–5)
```
ros2 topic echo /diagnostics                                   # stato di camera, mano, joint_states
ros2 topic hz /robot1/franka/joint_states                      # ~1000 Hz
ros2 topic hz /perception/balls                                # una per cattura (A, C)
ros2 topic echo /target                                        # home -> ball -> drop -> home
ros2 topic echo /prova/gripper --qos-durability transient_local --qos-reliability reliable   # A/B: comandi mano
```
Atteso in A/B con la pallina sul tavolo: `/target` passa a `ball` (riga del vmc: `ball | tip->goal ... z +280 mm`), il
braccio **non** si muove e su `/prova/gripper` il comando resta **aperta (100 mm)**: `pgripper` chiude solo con il TCP a
1.5 cm dalla pallina, cosa che a vuoto non succede mai. Il ciclo si ferma lì: normale (verificato il 25/11).
Camera: all'avvio ~20 s (Zivid + YOLO) prima di `Publishing balls ...`; il 25/11 YOLO vedeva la pallina in ~1 cattura su 6
(conf 0.16–0.22): con `--confirm-tol 0` basta.
In C: ciclo E1 di `docs/COMANDI_H5_lab.md` (§5: `command 100 mm` → discesa → chiusura → `hold` → deposito → apertura
→ home); poi, se va, E2–E4.

**PC GPU, T4: emergenza mano pronta** (stesso ambiente di T2, righe 1–5; da lanciare solo se serve)
```
ros2 topic pub --once -w 1 --qos-durability transient_local --qos-reliability reliable /hand/finger_distance std_msgs/msg/Float64 "{data: 0.14}"
```
Braccio: stop del Franka (poi sbloccare nel Desk). Mano: Ctrl+C su T2 **e** il comando di T4.

**Da annotare**: le righe `[diagnosis]` (soprattutto `joint_states`: frequenza, buco massimo, eventuali WARN/ERROR),
le righe `[pwhere]` / `[vmc] target ...`, errore al deposito, video. A fine giornata i bag stanno in
`~/tesi_bags/lab_dry_<data_ora>` (A/B) e `~/tesi_bags/lab_<data_ora>` (C) sul PC GPU: `ros2 bag info <cartella>` e
copiarli sul portatile (chiavetta o `scp -r`).

### 7c. Loop del vmc a ~1 kHz (lab 26/11)
Il 25/11 il vmc girava a ~500 passi/s (coppie ogni ~2 ms). Due cause, due rimedi (misure in `claude/21_chat7_refactoring_nodi.md`):
1. **Libreria di Omar** (`mujoco_vmc/core/mechanisms.py`, OK di Omar il 26/11): con `frame` = WORLD (il default, usato da
   tutte le nostre connessioni) `apply` faceva comunque 14 trasformazioni identità per passo. Ora le salta: `apply` da
   ~720 a ~295 µs (simulazione), coppie **identiche** (diff. 0.0). Lab, a vuoto: ~650 → ~950–995 coppie/s.
2. **Camera sullo stesso PC**: quando vede palline il fit (CPU, numpy/scipy con 48 thread) disturbava il vmc anche su un
   core dedicato. Rimedio: camera **a parte** con 2 thread di calcolo e lontana dal core del vmc (0 e il suo gemello 24),
   vmc sul core 0. Risultato in prova attiva (bag `lab_20261126_124600`, 12 min): **973 coppie/s** (ieri 497).

Sequenza in lab (PC GPU, fuori Docker; ambiente di §7b in ogni terminale):
```
T2 (launch senza camera, robot ATTIVO; valori provati con Omar il 26/11, "funziona bene"):
ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab dry_run:=false camera:=false vmc_args:="--headless --carry-height 0.20 --max-force 5 --soft-force 20 --funnel-force 35 --drop 0.45 -0.55 --stiffness 3000 --soft-stiffness 300" orch_args:="--drop 0.45 -0.55" 2>&1 | tee ~/tesi_bags/launch_$(date +%H%M%S).log

T4 (camera: 2 thread di calcolo, core 1-23 e 25-47):
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/examples/thesis
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 1-23,25-47 ~/venvs/yolo/bin/python3 nodes/camera_node.py --device 0

T3 (appena compare "[vmc-1] t = ...", e a OGNI riavvio del launch):
taskset -acp 0 $(pgrep -f nodes/vmc_node.py) > /dev/null
taskset -cp $(pgrep -f nodes/vmc_node.py)                      # deve stampare: 0
taskset -c 1-23,25-47 ros2 topic hz /robot1/torque_subscriber_controller/external_torques -w 2000   # ~1000 Hz
```
- Valori del 26/11: molla rigida 3000 N/m fino a 5 N, morbida 300 N/m fino a 20 N, imbuto 35 N (> 5 + 20), trasporto a
  0.20 m, deposito (0.45, −0.55) fuori dalla vista della camera (in simulazione (0.70, −0.80) **non** è raggiungibile e
  (0.35, −0.60) è al limite: non rilascia).
- Il bag si registra comunque (anche `/perception/balls`, rosbag si iscrive per nome). 12 min ≈ 400 MB: `df -h ~`.
- Core 0/24 = stesso core fisico (`cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list`). Governor `performance`
  provato: cambia poco.
- **Filtro del goal (26/11)**: con la pallina che si sposta di poco il braccio **scattava** inseguendola (il goal salta a
  ogni cattura, 5 Hz). `vmc_args:="... --goal-tau 0.2"`: il goal delle molle e dell'imbuto segue quello misurato con un
  passa-basso del primo ordine (63% di un salto in τ, 95% in 3τ). Filtra la POSIZIONE del goal, non le forze; nessuna
  traiettoria e nessuna molla nuova. Simulazione (valori di Omar): strappo massimo (variazione di coppia in 1 ms)
  14.1 → 3.7 Nm con la pallina spinta di 1 cm ogni 0.4 s, 24.5 → 7.1 Nm nel ciclo normale; tempi del ciclo +0.04 s.
  Valori da provare: 0.1 (insegue subito), **0.2**, 0.3–0.5 (molto morbido, ritardo ~1–1.5 s). 0 = spento (default).
- **Camera** (`--camera-force`, default 15 N): con le molle 5 + 20 N l'attrazione supera la repulsione della camera →
  con questi valori aggiungere `--camera-force 30` (sopra l'attrazione massima).
- Comando con filtro e camera (codice dal 26/11: il deposito si dà con `drop:=`, uguale a tutti i nodi):
  `ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab dry_run:=false camera:=false drop:="0.45 -0.55" vmc_args:="--headless --carry-height 0.20 --max-force 5 --soft-force 20 --funnel-force 35 --stiffness 3000 --soft-stiffness 300 --camera-force 30 --goal-tau 0.2" 2>&1 | tee ~/tesi_bags/launch_$(date +%H%M%S).log`
  (`record:=false` per non registrare il bag). Camera (T4) e `taskset` del vmc (T3) come sopra.

### 7d. Comando che funziona (lab 26/11 sera) — RIFERIMENTO
Codice: branch `nodi` dal commit `082a0ce` (patch WORLD della libreria, filtro del goal). PC GPU, fuori Docker, ambiente di
§7b in ogni terminale. Omar allo stop, robot in posa alta.
```
T2 (launch: robot ATTIVO, senza camera e senza mano, nessun bag):
ros2 launch examples/thesis/nodes/launch/pick_place.launch.py mode:=lab dry_run:=false camera:=false gripper:=false record:=false drop:="0.45 -0.55" vmc_args:="--headless --carry-height 0.20 --max-force 5 --soft-force 30 --funnel-force 35 --stiffness 3000 --soft-stiffness 600 --damping 90 --camera-force 30 --table-force 30 --goal-tau 0.3"

T5 (mano veloce; se `id -nG | grep -o dialout` è vuoto: prima `newgrp dialout`):
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/examples/thesis
taskset -c 1-23,25-47 ~/venvs/vmc/bin/python3 nodes/gripper_node.py --ros-args -p speed:=255 -p force:=30 -p object_width_min:=0.035 -p object_width_max:=0.085

T4 (camera, 2 thread di calcolo, lontana dal core 0/24):
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/examples/thesis
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 1-23,25-47 ~/venvs/yolo/bin/python3 nodes/camera_node.py --device 0

T3 (appena compare "[vmc-1] t = ...", e a ogni riavvio del launch):
taskset -acp 0 $(pgrep -f nodes/vmc_node.py) > /dev/null
```
| Parametro | Valore | Nota |
|---|---|---|
| molla rigida | 3000 N/m fino a 5 N | |
| molla morbida | 600 N/m fino a 30 N | satura a 5 cm dal goal |
| smorzamento | 90 N·s/m | più alto dei 30–40 usati finora: movimento più calmo con molle forti |
| imbuto | 35 N, trasporto 0.20 m | **= attrazione massima (5 + 30)**: la regola è imbuto > attrazione → se il braccio "sfonda" la parete dell'imbuto, `--funnel-force 40` |
| camera / tavolo | 30 N / 30 N | **sotto** l'attrazione massima (35 N): se serve protezione piena, 40 N |
| filtro del goal | τ = 0.3 s | niente scatti inseguendo la pallina |
| mano | speed 255, force 30 | lanciata a parte (T5): `gripper:=false` nel launch |
| deposito | (0.45, −0.55) | fuori dalla vista della camera |
- Blocco di sicurezza del Franka al deposito (26/11, prima di questo comando): con la presa più ferma la pallina non
  scivola più tra le dita quando tocca il tavolo; al deposito il fondo della pallina arriva proprio sul tavolo (presa 13 mm
  sotto il centro, TCP a 20 mm). Rimedio provvisorio senza codice: `--offset 0.267` (mano vera 5 mm più in alto in presa e
  in deposito); da decidere una soluzione stabile (altezza di rilascio separata o TCP che segue l'apertura).
- Per registrare: togliere `record:=false` (bag in `~/tesi_bags/lab_<data_ora>`) e aggiungere
  `2>&1 | tee ~/tesi_bags/launch_$(date +%H%M%S).log`; nota in `~/tesi_bags/NOTE.txt`.

