# AGIBOT O12 destra — presa libera con VMC

La mano parte aperta, con il palmo fisso. Le forze virtuali sui 15 siti interni alle falangi guidano la chiusura. La sfera fisica ha diametro 60 mm, massa predefinita di 3 g e un supporto temporaneo rimosso a 5 s. La superficie virtuale di repulsione ha raggio 27 mm.

## Simulazione MuJoCo

Dalla cartella Progetto Tesi:

```bash
.venv/bin/python "MuJoCo Projects/agibot_lab/hand_lab.py" --headless
.venv/bin/python .venv/bin/mjpython "MuJoCo Projects/agibot_lab/hand_lab.py"
```

Nel viewer, **SPAZIO** avvia o sospende la simulazione e **R** la riporta alla mano aperta. Il terminale mobile è ciano e la proiezione radiale istantanea è bianca.

| Opzione | Prova |
|---|---|
| `--terminals sliding-index` | Solo il terminale distale dell’indice scorre sulla sfera fisica. È l’impostazione predefinita. |
| `--terminals sliding-all` | Tutti i 15 terminali possono scorrere sulla sfera fisica. |
| `--terminals projected` | Riferimento di confronto con i 15 bersagli proiettati sul template fisso. |
| `--gains paper` | Valori della riga *Power sphere*, Tabella I di *Grasping by interconnection*. Il valore predefinito è `baseline`. |
| `--no-thumb-opposition` | Disattiva le due molle torsionali del pollice. Il richiamo ×4 e l’allineamento del suo piano di flessione restano attivi. |
| `--inspect` | Stampa attuatori, accoppiamenti, sensori e distanza iniziale dalla superficie virtuale. |

La libreria `mujoco_vmc` fornisce molle, smorzatori e `VirtualMechanism.apply()`. `power_sphere.py` definisce la geometria, le leggi angolari tra dita e l’allineamento del pollice. Il terminale mobile segue la posa della sfera e scorre per effetto della forza tangenziale. `hand_lab.py` riporta sui motori il contributo dei sette giunti passivi usando le derivate dei loro accoppiamenti, poi applica i limiti di coppia.

## Prima prova sulla mano reale

La prima prova riproduce sulla O12 destra gli angoli generati in simulazione. Il CSV contiene il tempo in secondi e i 12 angoli attivi in radianti, nell’ordine dell’SDK.

```bash
.venv/bin/python "MuJoCo Projects/agibot_lab/hand_lab.py" --headless --export-trajectory sphere.csv
.venv/bin/python "MuJoCo Projects/agibot_lab/hand_ros.py" sphere.csv
```

Sul computer Linux del laboratorio, con ROS 2 configurato e la mano già nella posa iniziale aperta, avviare il nodo AGIBOT con la configurazione della mano destra. Poi eseguire il secondo comando con il Python di ROS 2 e aggiungere `--execute`.

```bash
ros2 launch omnihand_node omnihand_pro_2025_node.launch.py config_file:=/path/to/your_config.yaml
python3 "MuJoCo Projects/agibot_lab/hand_ros.py" sphere.csv --execute
```

Il player valida i limiti dell’SDK e invia un riferimento per volta su `/o12/right/joint_cmd`, controllando il feedback su `/o12/right/joint_states`. La velocità predefinita è un quarto di quella simulata. Questa prova usa il controllo di posizione interno della mano. La successiva prova VMC in coppia richiederà accesso alla modalità torque dell’SDK e verifica sulla versione installata nel laboratorio.

[Interfaccia ROS 2 O12](https://github.com/AgibotTech/agilink_omnihand_sdk/blob/main/doc/en/API_ROS2_O12.md) · [API SDK e limiti articolari O12](https://github.com/AgibotTech/agilink_omnihand_sdk/blob/main/doc/en/API_CPP_O12.md)

## Provenienza del modello

Pagina: https://agibot.com/DOCS/OS/omnihand-pro

Archivio ufficiale indicato come URDF, datato 2026-02-01:
https://cms-tos.agibot.com/legacy/agibot-en/en/file/ueditor/php/upload/file/20260201/1769940285147145.zip

Radice archivio: `o12_hand_description-o12_t3`.
Sono stati importati `assets/`, `README.md` e `README_EN.md`.

SHA256 dell'archivio:
`0cabe73c9af29540406008fc7595f0a36dd2284a87cabdbed4573dc1671399f8`

I limiti del modello non coincidono tutti con la documentazione SDK attuale.
In questo esperimento vengono conservati quelli del modello, senza considerarli
una conferma dei limiti del dispositivo reale.
