# Percezione pallina: comandi principali

Script: `examples/thesis/percezione/sfera_presa.py`
(YOLO mask → punti 3D → fit sfera → punti di presa in terna base).
Ultimo aggiornamento: 13/11/2026.

---

## 1. Git

### Portatile: salvare e inviare le modifiche
```bash
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10
git status                                   # branch "antonio"? quali file sono cambiati?
git diff --stat                              # riassunto delle modifiche
git diff examples/thesis/percezione/sfera_presa.py   # modifiche riga per riga
git add examples/thesis/percezione/
git commit -m "messaggio breve su cosa cambia"
git push origin antonio
```

### PC GPU (pacmate22): prendere il file da `antonio`
Sul PC GPU il repo è sul branch `test-omar-update`: si prende solo il file, senza cambiare branch.
```bash
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10
git status && git branch                     # branch attivo = quello con *
git fetch origin                             # username + Personal Access Token
git checkout origin/antonio -- examples/thesis/percezione/sfera_presa.py
```
Non committare `sfera_presa.py` su `test-omar-update`: la versione ufficiale è su `antonio`.

### Versioni precedenti di un file
```bash
git log --oneline -- examples/thesis/percezione/sfera_presa.py     # elenco versioni
git diff <hash> -- examples/thesis/percezione/sfera_presa.py       # differenze con una versione
git checkout <hash> -- examples/thesis/percezione/sfera_presa.py   # tornare a quella versione
```

---

## 2. Ambiente (PC GPU, fuori da Docker)

In ogni terminale nuovo:
```bash
source /opt/ros/humble/setup.bash
source ~/venvs/yolo/bin/activate             # il prompt deve mostrare (yolo)
cd ~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/examples/thesis/percezione
```

Controlli utili:
```bash
which pip                                    # deve essere ~/venvs/yolo/bin/pip
nvidia-smi                                   # GPU libera: 0 o 1
python -c "import rclpy, zivid, ultralytics, scipy, numpy, torch; print(numpy.__version__, torch.cuda.is_available())"
```
numpy deve restare **1.x** (compatibile con rclpy di Humble). Per installare qualcosa:
```bash
pip install <pacchetto> "numpy<2"
pip freeze > ~/venvs/yolo_requirements.txt   # aggiornare l'elenco versioni
```

Venv: `~/venvs/yolo` = zivid 2.17.2 + ultralytics 8.4.210 + torch (CUDA) + scipy + numpy 1.26.4.

---

## 3. Lanciare lo script

### Offline (tutti i .zdf di una cartella)
```bash
python sfera_presa.py --device 0 --out out
```
Default già impostati per il lab:
- `--data` `~/Scrivania/Tesi/percezione/pallina/zdf`
- `--model-weight` `~/Scrivania/Tesi/percezione/pallina/yolov8s-seg.pt`
- `--calib` `~/zivid_ws/calib_board_2026-11-12_1628/T_cam_to_base_Zivid_board.npy`

Aggiungere `--show` per aprire i grafici 3D uno per uno.

### Live (cattura dalla camera)
```bash
python sfera_presa.py --live --device 0 --out out_live_<nome_sessione>
```
- **s** = salva la cattura (`live_NN.zdf` + immagini + grafico 3D)
- **q** = esci
- Default `--settings`: `~/Scrivania/Tesi/First_Ex_LAB_VMC_OmarLibrary_27-10/zivid_camera_settings.yml`

Prima del live:
- chiudere **Zivid Studio** e il nodo ArUco (una sola connessione alla camera);
- robot fuori dall'inquadratura;
- una cartella `--out` diversa per ogni sessione (altrimenti `live_01`… vengono sovrascritti).

### Output in `--out`
| File | Cosa controllare |
|---|---|
| `<nome>_1_bgr.png` | pallina gialla (ordine colori BGR corretto) |
| `<nome>_2_mask.png` | verde = maschera YOLO, rosso = maschera erosa (bordino verde sottile) |
| `<nome>_3_sphere.png` | punti, sfera (r fisso), centro, g1/g2, pre-presa, in terna base |

### Valori attesi (pallina da tennis)
- raggio libero 30–36 mm, RMS < 2 mm, `|c_fix - c_free|` < 5 mm, `surface_z - c_z` positivo (~24 mm)
- altrimenti stato `bad fit` → centro scartato
- immagine senza pallina → `no detection`

---

## 4. Parametri principali (in cima allo script)

| Costante | Valore | Significato |
|---|---|---|
| `CLASS` | 49 | classe COCO "orange" (la pallina viene vista come arancia) |
| `CONFIDENCE` | 0.15 | soglia YOLO |
| `RESOLUTION` | 1280 | `imgsz` di YOLO |
| `BALL_RADIUS_MM` | 33.0 | raggio pallina (cambiare per un'altra pallina) |
| `EROSION_RATIO` | 0.10 | erosione = 10% del raggio della maschera |
| `Z_WINDOW_MM` | 40 | filtro profondità attorno alla mediana |
| `MAX_RADIUS_ERR_MM` / `MAX_RMS_MM` / `MAX_CENTRE_DIFF_MM` | 5 / 2 / 5 | controllo di validità del fit |
| `GRASP_YAW_DEG` | 0 | direzione di chiusura delle dita in terna base |
| `PREGRASP_MM` | 100 | pre-presa sopra il centro |

---

## 5. Problemi frequenti
| Errore | Causa / soluzione |
|---|---|
| `can't open file ... sfera_presa.py` | cartella sbagliata: `cd .../examples/thesis/percezione` |
| `No module named 'scipy'` (o altro) | venv sbagliato o pacchetto mancante: `source ~/venvs/yolo/bin/activate`, poi `pip install ... "numpy<2"` |
| camera `busy` / errore di connessione | Zivid Studio o il nodo ArUco sono aperti |
| pallina azzurra in `_1_bgr.png` | conversione RGBA → BGR sbagliata |
| `bad fit` su una pallina diversa | controllare il raggio libero e aggiornare `BALL_RADIUS_MM` |
