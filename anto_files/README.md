# Architettura concorrente a partire da H5

Questa implementazione separa il controllo di Antonio in componenti autonomi.
Il braccio continua a calcolare le coppie mentre la pinza apre o chiude: nessun
callback attende il completamento di una presa. Pmc, Pgoal e Pmg sono tre moduli
Python distinti, istanziati come tre nodi nello stesso processo.

La base numerica rimane `H5_grasp_double_spring.py`: tre coppie di punti, due
molle saturate per coppia, smorzamento, imbuto di trasporto, repulsione dal tavolo
e dalla camera, barriere ai limiti articolari. Non sono stati importati gli
offset ArUco o la macchina a stati globale di H3.

## Grafo e processi

```mermaid
flowchart LR
  subgraph Camera[Processo camera]
    C1["C1: acquisizione"] --> C2["C2: percezione di tutti gli oggetti"]
  end
  subgraph Orchestratori[Un processo / un executor]
    Pmc["Pmc: selezione centro"] -->|c_goal| Pgoal["Pgoal: riferimento"]
    Pgoal -->|"target di confronto + feedback G originale"| Pmg["Pmg: apertura / chiusura"]
  end
  C2 -->|"centri + confidenze"| Pmc
  Pgoal -->|riferimento| VMC
  VMC -->|"TCP, PAD, target, velocità"| Pmg
  Pmg -->|comando| G["G: driver pinza"]
  G -->|feedback| Pgoal
  VMC -->|coppie| Robot
  Robot -->|joint_states| VMC
  Camera -.-> Diagnosi
  Orchestratori -.-> Diagnosi
  VMC -.-> Diagnosi
  G -.-> Diagnosi
```

| Processo | File di ingresso | Nodi | Thread applicativi |
| --- | --- | --- | --- |
| Driver FR3 | già presente su PC1 | invariati | invariati |
| Camera | `camera_process.py` | `/camera` | 2: C1 principale, C2 worker |
| Mano | `gripper_process.py` | `/robotiq_gripper` | 1: executor e seriale |
| Orchestratori | `orchestrators_main.py` | `/pmc`, `/pgoal`, `/pmg` | 1: `SingleThreadedExecutor` |
| VMC | `vmc_process.py` | `/vmc` | 2: comunicazione ROS e calcolo numerico |
| Diagnosi | `diagnostics_process.py` | `/vmc_diagnostics` | 1: executor |

I thread interni a DDS, SDK camera, librerie numeriche e viewer sono aggiuntivi.
Nel VMC un solo thread possiede e modifica modello, meccanismi e dati MuJoCo.
Il thread ROS salva snapshot immutabili protetti da un lock; il calcolo li copia
con una breve acquisizione dello stesso lock. Questo evita di cambiare un
meccanismo mentre viene utilizzato per calcolare le coppie.

## Responsabilità e messaggi

Tutti i topic interni usano messaggi tipizzati del package `vmc_interfaces`.
Coordinate in **metri**, frame predefinito **`fr3_link0`**. Le acquisizioni e i
feedback mantengono il proprio timestamp originale anche se ripubblicati.

| Topic predefinito | Tipo | Collegamento e contenuto |
| --- | --- | --- |
| `/vmc/detections` | `DetectionArray` | C2 → Pmc: tutti i centri validati, confidenza, raggio, indice nella singola immagine |
| `/vmc/c_goal` | `SelectedTarget` | Pmc → Pgoal: centro selezionato e identificativo della selezione |
| `/vmc/reference` | `Reference` | Pgoal → VMC: obiettivo del PAD, quote tavolo/trasporto, validità; nessun feedback G |
| `/vmc/grasp_target` | `Reference` | Pgoal → Pmg: target per gli errori, permessi di chiusura/rilascio e feedback G inoltrato |
| `/vmc/kinematics` | `VmcKinematics` | VMC → Pmg: TCP, PAD fisso, velocità e tre punti sorgente/target |
| `/gripper/command` | `GripperCommand` | Pmg → G: apertura, forza rFR, stop e identificativo comando |
| `/gripper/feedback` | `GripperFeedback` | G → Pgoal e diagnosi: apertura, presa, registri, echo, disponibilità |
| `/robot1/franka/joint_states` | `sensor_msgs/JointState` | Driver FR3 → VMC in modalità reale |
| `/robot1/torque_subscriber_controller/external_torques` | `std_msgs/Float64MultiArray` | VMC → driver FR3, solo con pubblicazione esplicitamente abilitata |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | Diagnosi: età dei dati e disponibilità dei componenti |

Pmg **non sottoscrive** il feedback di G: lo riceve esclusivamente tramite
`Reference.hand`, conservandone il timestamp originale. Sul topic diretto al VMC
Pgoal pubblica il riferimento con `hand` vuoto/non disponibile; il campo resta
nello schema condiviso, ma non trasporta il feedback. VMC non sottoscrive G e
non legge `Reference.hand`. La validità della presa è gestita da Pgoal e Pmg.

`reference_id` collega una geometria VMC al relativo riferimento: Pmg non decide
una chiusura confrontando dati appartenenti a riferimenti diversi. Gli ID dei
comandi consentono ritentativi senza ripetere una scrittura già confermata.
`detection_id` è solo l'indice nell'immagine; Pmc mantiene separatamente una
selezione per prossimità spaziale, senza un tracker visivo persistente.

I messaggi emulati e i replay `.zdf` hanno `simulated=true`. Il VMC reale rifiuta
riferimenti emulati e il driver seriale rifiuta comandi emulati.

## Come nasce un ciclo

1. **C1** acquisisce XYZ e colore allineati dalla Zivid e consegna copie NumPy a
   **C2**. La coda contiene al massimo un'immagine in attesa; un'acquisizione più
   recente sostituisce quella non ancora elaborata.
2. **C2** segmenta tutti gli oggetti della classe configurata e applica a ciascuno
   i fit sferici di Antonio, libero e a raggio noto. Pubblica tutti quelli validi.
3. **Pmc** scarta punti fuori workspace, confidenze insufficienti e oggetti già
   nella zona drop; conferma il centro con due osservazioni consecutive entro
   1 cm. Mantiene l'oggetto selezionato se cambia l'ordine delle confidenze.
4. **Pgoal** ricava il riferimento di pick dal centro selezionato e dalla quota
   del tavolo. Ogni nuovo centro valido aggiorna il riferimento anche mentre la
   pinza apre o chiude; l'apertura non modifica la quota del target. Quando G
   conferma la presa, aggiorna il riferimento verso il drop.
5. **Pmg** usa errore XY/Z del PAD, velocità TCP e feedback inoltrato per chiedere
   la chiusura. Mantiene la presa durante il trasporto; chiede il rilascio solo
   vicino al drop e a velocità sufficientemente bassa.
6. **VMC** continua a ogni iterazione a costruire i target delle molle e calcolare
   le coppie. Il PAD è un punto rigido del tool: la sua posizione non dipende
   dall'apertura della pinza. Pgoal invia la posizione desiderata del PAD; VMC
   ricava la corrispondente posizione desiderata del TCP con l'offset fisso.
7. Quando G conferma un'apertura sufficiente, **Pgoal** ritorna verso home e
   richiede una nuova osservazione acquisita dopo il rilascio. Un altro oggetto
   fuori dalla zona drop può quindi avviare il ciclo successivo.

Non esiste un'unica variabile `phase` che sequenzia tutti i processi. I valori
`HOME`, `PICK`, `DROP`, `HOLD` classificano il riferimento pubblicato da Pgoal.
Le memorie locali di chiusura/rilascio e i fault sono comunque necessari: la
concorrenza non elimina lo stato interno dei singoli componenti.

Durante la chiusura, Pgoal aggiorna sia il riferimento inviato al VMC sia il
target di confronto inviato a Pmg. Il comando di chiusura non blocca queste
pubblicazioni e un normale ritardo nell'echo di G non mette in HOLD il movimento.
Pmg mantiene la memoria della chiusura e il suo tempo iniziale anche se cambia
l'ID del riferimento durante l'inseguimento. Restano le sue condizioni di
riapertura, presa vuota e timeout; nessun callback attende la fine del gesto.

Se durante la chiusura manca una nuova osservazione valida, si usa l'ultimo
target noto. Appena Pmc conferma un nuovo centro, l'inseguimento riprende da quel
centro. Le osservazioni restano filtrate da Pmc: il default richiede due misure
consecutive entro 1 cm, e la cadenza dei nuovi target dipende dalla camera.

## Parametri e frequenze

Tutti i processi devono leggere lo stesso JSON, ad esempio `config/default.json`.
I valori non presenti nel JSON assumono i default di `architecture/config.py`;
chiavi sconosciute o parametri non validi causano un errore all'avvio.

| Impostazione | Default |
| --- | --- |
| Passo numerico VMC | 0,001 s; obiettivo 1000 Hz, senza garanzia real time |
| Pmc/Pgoal/Pmg e telemetria VMC | 50 Hz |
| Polling G | 10 Hz |
| Camera | periodo minimo richiesto 0,5 s, limitato da acquisizione/inferenza |
| Diagnosi | 1 Hz |
| Stato robot / riferimento / feedback G / immagine scaduti | 0,2 / 0,3 / 0,5 / 2 s |
| Molla principale, forza massima | 1500 N/m, 2 N complessivi sulle tre coppie |
| Molla morbida, forza massima | 150 N/m, 9 N complessivi sulle tre coppie |
| Smorzamento | 40 Ns/m complessivi sulle tre coppie |
| Quota PAD pick e drop | `table_z + tip_clearance`, clearance 0,02 m |
| Flangia → TCP del codice | `offset = 0.244` m |
| Flangia → PAD fisso | `pad_offset = 0.262` m complessivi |
| Quota di trasporto | `table_z + carry_height`, altezza 0,12 m |
| Centro drop XY / raggio esclusione | (0,45; −0,25) m / 0,06 m |
| Apertura vuota / rilascio / chiusura | 0,10 / 0,11 / 0,001 m |
| Forza pinza | `force_setting=30`, registro **rFR 1..255**, non Newton |

Se `table_z` è `null`, Pgoal la stima una volta come centro Z della prima sfera
confermata meno il suo raggio. Una quota del tavolo misurata può essere impostata
esplicitamente nel JSON. La repulsione della camera richiede il body
`zivid_camera` nella scena oppure `camera_pos` nel JSON.

`pad_offset` è la distanza totale dalla flangia al PAD lungo l'asse del tool,
diretto verso il basso nella posa di presa. Non viene sommata ai 0,244 m già
usati per il TCP. Il tratto TCP → PAD vale `pad_offset - offset = 0.018` m.
I due punti sono siti rigidi sullo stesso link; se il tool ruota, l'offset ruota
con esso. In coordinate del link7:

```text
TCP_local = [0, 0, FLANGE_Z + offset]       # FLANGE_Z = 0.107 m
PAD_local = [0, 0, FLANGE_Z + pad_offset]
PAD_base  = TCP_base + R_tool @ [0, 0, pad_offset - offset]
```

Il campo `VmcKinematics.fingertips` conserva il nome precedente per compatibilità
del messaggio, ma contiene la posizione del **PAD fisso**. La visualizzazione
delle dita non segue più le letture della pinza: il punto blu indica il PAD
utilizzato dal controllo. I parametri del vecchio inseguitore delle dita
`gripper_kp` e `gripper_torque` sono stati rimossi dalla nuova configurazione.

In simulazione MuJoCo integra il braccio con le coppie VMC e la compensazione
`qfrc_bias`. In modalità reale il modello conserva le articolazioni
misurate e non viene integrato. Le
coppie pubblicate sono **aggiuntive**, senza gravità/coriolis: resta la convenzione
`torque-mode=vmc` della base H5 e del controller già utilizzato.

## Preparazione ROS 2 sul PC2

Esempi per il percorso del repository già usato sul PC2. Il Python dei processi
deve essere compatibile con quello della distribuzione ROS; per Humble su
Ubuntu 22.04 usare Python 3.10. Il test locale su macOS non sostituisce questa
compatibilità. Occorrono ROS 2, `colcon`, `rosidl_default_generators`,
`std_msgs`, `geometry_msgs`, `sensor_msgs`, `diagnostic_msgs`, `std_srvs` e `launch`.

Compilare i messaggi **sia sull'host sia nell'ambiente container che esegue VMC**:

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/vmc_graph_ws/src
ln -s /home/lorenzoantonio/VMControl/anto_files/vmc_interfaces ~/vmc_graph_ws/src/vmc_interfaces
cd ~/vmc_graph_ws
colcon build --packages-select vmc_interfaces
source install/setup.bash
ros2 interface show vmc_interfaces/msg/Reference
```

Creare il collegamento solo la prima volta; negli aggiornamenti basta ricompilare
e ricaricare `install/setup.bash`. Nel container usare il percorso montato
`/workspace/VMControl/anto_files/vmc_interfaces` come origine del collegamento.
Non riutilizzare binari generati con un altro Python o un altro sistema operativo.

Dipendenze Python per componente:

- **Orchestratori/diagnosi:** ROS e messaggi generati; nessun SDK camera o MuJoCo.
- **VMC:** MuJoCo con `MjSpec`, NumPy e libreria `mujoco_vmc` già usata da H5.
- **G reale:** `pymodbus` con API `device_id`, come il driver originale.
- **Camera reale:** SDK Zivid, OpenCV, Ultralytics, NumPy, SciPy, pesi YOLO,
  impostazioni camera e calibrazione di Antonio. La modalità mock evita gli SDK,
  ma richiede NumPy/SciPy attraverso le funzioni di percezione condivise.

Il file di scena e le mesh del modello FR3 + Robotiq devono essere presenti.
Se la ricerca automatica non li trova, passare `scene:=/percorso/scena.xml`.
I percorsi personali di camera/pesi presenti nella base possono essere sostituiti
con gli argomenti del launch, senza modificare il codice.

## Avvio della simulazione

Avvio completamente emulato, se un unico Python dispone di ROS, NumPy/SciPy,
MuJoCo e `mujoco_vmc`:

```bash
source /opt/ros/humble/setup.bash
source ~/vmc_graph_ws/install/setup.bash
export ROS_DOMAIN_ID=43
cd /home/lorenzoantonio/VMControl/anto_files
ros2 launch ./architecture.launch.py \
  config:=/home/lorenzoantonio/VMControl/anto_files/config/default.json \
  viewer:=true
```

I default sono `mode:=simulation`, `mock_camera:=true`, `hardware_hand:=false`,
`publish_torques:=false`. Questa modalità non apre la porta seriale e non pubblica
coppie al robot fisico. Il dominio 43 tiene questa prova separata dal dominio
42 già usato in laboratorio.

Il launch consente di scegliere Python diversi con `camera_python`, `hand_python`,
`orchestrators_python`, `vmc_python`, `diagnostics_python`. Sono avviati cinque
processi figli; i tre orchestratori rimangono nello stesso processo figlio.

Per usare **camera reale e braccio simulato**, lasciare invariati i default di
braccio e mano e aggiungere:

```bash
mock_camera:=false \
camera_python:=/home/lorenzoantonio/venvs/zivid/bin/python \
calibration:=/percorso/T_cam_to_base.npy \
camera_settings:=/percorso/zivid_camera_settings.yml \
model_weight:=/percorso/yolov8s-seg.pt
```

La pinza emulata genera un contatto quando raggiunge l'apertura dell'oggetto
fittizio; non modella le forze né un corpo afferrato. La camera mock continua a
pubblicare lo stesso oggetto statico e non lo sposta dopo il place. Per una prova
offline che rimuove due oggetti dalla scena dopo la presa usare il controllo
descritto nell'ultima sezione.

## Separare host PC2 e container VMC

Il launch non accede automaticamente al container. Usare le due shell e la
configurazione di rete già impiegate per H2/H3. In ogni shell caricare ROS,
l'overlay dei nuovi messaggi e lo stesso `ROS_DOMAIN_ID`. Per la simulazione:

**Host PC2**, con gli interpreti appropriati ai rispettivi ambienti:

```bash
ros2 launch /home/lorenzoantonio/VMControl/anto_files/architecture.launch.py \
  start_vmc:=false \
  config:=/home/lorenzoantonio/VMControl/anto_files/config/default.json \
  camera_python:=/home/lorenzoantonio/venvs/zivid/bin/python \
  hand_python:=/home/lorenzoantonio/venvs/vmc/bin/python
```

**Shell VMC nel container**, dopo avere compilato e caricato i messaggi lì:

```bash
ros2 launch /workspace/VMControl/anto_files/architecture.launch.py \
  start_camera:=false start_hand:=false start_orchestrators:=false start_diagnostics:=false \
  config:=/workspace/VMControl/anto_files/config/default.json \
  vmc_python:=/opt/venv/bin/python viewer:=true
```

Per passare alla camera reale aggiungere sull'host `mock_camera:=false` e i suoi
percorsi. Il JSON deve avere gli stessi contenuti nei due ambienti; il percorso
`scene` è usato solo da VMC e deve essere valido nel suo filesystem.

## Modalità reale e osservazione senza coppie

Per ricostruire il robot dai `joint_states` senza pubblicare coppie, avviare VMC
con `mode:=real`, lasciando `publish_torques:=false`. Pgoal marca come emulati i
riferimenti generati usando una pinza emulata; VMC reale li rifiuta. Per il ciclo reale servono:

- camera reale: `mock_camera:=false`;
- G seriale sull'host: `mode:=real hardware_hand:=true`;
- VMC dal robot misurato: `mode:=real`;
- pubblicazione coppie abilitata solo nel processo VMC: `publish_torques:=true`;
- driver FR3 esterno e dominio/rete del laboratorio già configurati.

`hardware_hand:=true` esegue reset, attivazione e apertura iniziale della pinza,
come il driver originale. Non avviare contemporaneamente `gripper_node.py` e il
nuovo `gripper_process.py` sulla stessa porta. Le modalità fisiche sono presenti
nel codice, ma **non sono state eseguite né validate sul robot in questa modifica**.

Per vedere tutti gli argomenti senza avviare i processi:

```bash
ros2 launch /home/lorenzoantonio/VMControl/anto_files/architecture.launch.py --show-args
```

## Errori e ripristino

- Feedback G scaduto o G non disponibile: Pgoal pubblica HOLD,
  VMC reagisce alla validità del riferimento ricevuto e conserva la posa corrente;
  Pmg non invia nuove aperture. VMC non riceve direttamente il feedback G.
- Echo di G in attesa di aggiornamento dopo un comando: Pgoal continua a
  inseguire i centri validi; Pmg attende un feedback coerente per le proprie
  decisioni e conferme. L'echo rimane necessario per confermare la presa.
- Immagine scaduta durante l'avvicinamento: HOLD. Una conferma visiva fresca
  permette di riprendere; durante una chiusura già comandata l'ultimo target
  resta utilizzato solo finché manca una nuova osservazione valida. Ogni nuovo
  centro confermato aggiorna subito il goal. Durante il trasporto si usa il
  feedback della presa.
- Stato robot scaduto: VMC produce coppie aggiuntive nulle.
- Presa vuota: Pmg riapre, Pgoal richiede una nuova acquisizione.
- Perdita di presa prima del rilascio: Pgoal mantiene un fault fino al reset.
- Mancata conferma della chiusura per 5 s: Pmg richiede uno stop software e
  mantiene il proprio fault fino al reset.
- FC16 fallito: nessun nuovo ID confermato, comando mantenuto in coda per ritentare.
  FC3 fallito: feedback non disponibile con timestamp dell'ultima lettura buona.
  Dopo oltre 1 s senza letture, oppure perdita di attivazione, G richiede riavvio.

Diagnosi osserva questi casi; le verifiche temporali avvengono anche localmente
nei componenti. Lo stop software non è l'arresto di emergenza del robot.

```bash
ros2 topic pub --once /gripper/stop std_msgs/msg/Bool '{data: true}'
ros2 topic pub --once /gripper/stop std_msgs/msg/Bool '{data: false}'
ros2 service call /pgoal/reset_fault std_srvs/srv/Trigger '{}'
ros2 service call /pmg/reset_fault std_srvs/srv/Trigger '{}'
ros2 topic echo /diagnostics
```

Un reset non rende validi dati scaduti e non sblocca un watchdog seriale latched.
All'uscita VMC tenta una pubblicazione di coppie aggiuntive nulle se il contesto
ROS è ancora disponibile; la gestione della perdita del processo rimane al
controller FR3 esterno.

## Verifiche eseguibili senza ROS

Dalla cartella `anto_files`, con un Python che abbia NumPy, SciPy, MuJoCo e la
libreria VMC:

```bash
python -m unittest discover -s tests -v
python check_architecture.py --cycles 2 --verbose
python check_architecture.py --cycles 1 --moving-target --verbose
```

La verifica locale ha superato **39 test**, incluso un ciclo numerico con due
pick and place con PAD fisso sulla scena
`fr3_robotiq_2f_140/scene_fr3_robotiq.xml`. Sono stati controllati anche registri,
echo, comandi in coda, watchdog, dati scaduti, perdita di presa, codec dei
messaggi e corrispondenza delle sottoscrizioni con il grafo. I test geometrici
verificano i 0,262 m complessivi, l'indipendenza del PAD dai giunti delle dita e
la corretta posizione dei target delle molle dopo l'applicazione dell'offset.
La prova `--moving-target` sposta la prima pallina durante una chiusura emulata
più lenta; verifica che più posizioni aggiornate arrivino al VMC prima della
conferma di presa, poi completa il place. Il report include il numero di
`tracking_updates_during_closure`.

I test dei messaggi usano sostituti costruiti dagli schemi `.msg`, non il
middleware ROS. I test Modbus usano un client fittizio, senza porta seriale.
La prova numerica usa dinamica MuJoCo del braccio e camera/contatto emulati,
senza simulare il vincolo fisico dell'oggetto afferrato. La compilazione
`colcon`, il trasporto DDS, Zivid/YOLO, il driver FR3 e il gripper fisico devono
ancora essere verificati sul PC2.

Le funzioni originali restano nei file di Antonio; in `sfera_presa.py` gli import
degli SDK sono stati rinviati al loro utilizzo. `zivid_ball_node.py` ora usa
dipendenze locali presenti al posto degli import mancanti. Il nuovo flusso
multioggetto usa `camera_process.py`; i vecchi script rimangono avviabili a parte.

Riferimenti ROS: [interfacce custom](https://docs.ros.org/en/humble/Tutorials/Beginner-Client-Libraries/Custom-ROS2-Interfaces.html),
[executor rclpy](https://docs.ros.org/en/humble/p/rclpy/api/execution_and_callbacks.html).
