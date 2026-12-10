# AGIBOT O12 destra: esperimento isolato

Passo 1: osservare il modello, identificare i 12 giunti attivi, i 7 giunti
accoppiati e le cinque regioni `touch`. Nessun collegamento al FR3 o a ROS.

## Avvio sul Mac del progetto

Dalla cartella `/Users/lorenzotucci/Desktop/Progetto Tesi`:

```bash
.venv/bin/python .venv/bin/mjpython "MuJoCo Projects/agibot_lab/hand_lab.py"
```

Il launcher installato usa `#!/usr/bin/env python3`: il suo percorso dentro
`.venv/bin` non seleziona automaticamente il Python dell'ambiente. Il comando
sopra lo esegue esplicitamente con `.venv/bin/python`, dove MuJoCo e' installato.
In alternativa, attivare prima l'ambiente con `source .venv/bin/activate`
e poi eseguire `mjpython "MuJoCo Projects/agibot_lab/hand_lab.py"`.

La finestra parte in pausa: ruotare la vista con il mouse; SPAZIO avvia o
mette in pausa la simulazione. Chiudere la finestra termina lo script.
I siti dei sensori sono visibili; la loro visualizzazione non e' una mappa
di pressione. Gli eventuali slider Control del viewer impostano angoli in
radianti, NON coppie.

Ispezione da terminale e verifica senza finestra:

```bash
.venv/bin/python "MuJoCo Projects/agibot_lab/hand_lab.py" --inspect
.venv/bin/python "MuJoCo Projects/agibot_lab/hand_lab.py" --headless --duration 5
```

Su Linux usare `python` dell'ambiente contenente MuJoCo anche per il viewer.

## File e ipotesi

- `hand_lab.py`: caricamento, elenco dei componenti e visualizzazione.
- `model/assets/MJCF/scene_right.xml`: nuova scena della sola destra.
- Gli altri file in `model/` sono copie inalterate delle risorse ufficiali;
  `scene.xml` originale continua a contenere entrambe le mani.
- Il palmo e' fissato al mondo, nella posa originale del produttore.
- Gravita' nulla, nessun oggetto, timestep 1 ms e integratore implicitfast:
  scelta per isolare lo studio dei movimenti, non per validare una presa.
- Restano i servo di posizione e i vincoli polinomiali originali. Non sono
  ancora stati introdotti attuatori in coppia o elementi VMC.
- Il caricamento e una simulazione senza oggetto non verificano la fedelta'
  della mano reale, la presa o le prestazioni del feedback tattile.

## Prossimo esperimento

Usare la libreria `mujoco_vmc` nella cartella sorella `vmc_nodi` per una
molla e uno smorzatore su un dito. Prima: definire la mappa delle forze
virtuali sui 12 ingressi attivi rispettando gli accoppiamenti. Non assegnare
coppie indipendenti alle 7 articolazioni accoppiate. Il solo comando di
coppia non e' ancora VMC: le coppie devono derivare dagli elementi virtuali.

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

## Verifica eseguita

MuJoCo 3.14.0: caricamento della scena e simulazione headless di 5 secondi
completati, stato numerico finito. Verificati 19 giunti, 12 attuatori,
7 vincoli, 17 sensori (12 posizioni + 5 touch), palmo fisso e assenza della
sinistra. Il tentativo di rendering nella sessione di lavoro ha restituito
`invalid CoreGraphics connection`: finestra interattiva e inquadratura
restano da verificare sul desktop con `mjpython`.
Verificata la risoluzione del modulo MuJoCo con `.venv/bin/python`.
Il launcher nativo, provato da questa sessione anche con `--inspect`, termina
con codice 134 senza messaggio; l'avvio grafico non e' quindi confermato.
