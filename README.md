# Face Recognition (Flask + HTML client)

This project provides:

- A **Flask backend** for **face registration** and **face verification**.
- A simple **HTML/JS client UI** (camera, register, dashboard).
- Research scripts to **benchmark** verification scores and **analyse** performance (EER/ROC).

---

## Project structure (high-level)

- `server/app.py`: Flask API server (verify/register/dashboard/delete).
- `server/src/verify.py`: `FaceLogic` (InsightFace model + embedding + matching).
- `server/src/register.py`: `FaceRegister` (enrollment + DB updates + gallery images).
- `server/src/metrics_logger.py`: Writes `server/metrics_log.csv` (latency/cpu/memory per verification).
- `client/templates/`: Static UI pages:
  - `camera.html`: live camera + blink liveness + calls `/verify`
  - `register.html`: registration UI + calls `/api/register`
  - `dashboard.html`: admin dashboard + calls `/api/dashboard`
- `server/research/run_benchmark.py`: offline benchmark (genuine/impostor score CSVs).
- `server/research/analyse_results.py`: computes EER + saves ROC plot.

---

## Setup

### Python

Use Python 3.10+.

Install your dependencies (this repo currently does not include a `requirements.txt`, so install based on what your environment needs):

- `flask`, `flask-cors`
- `opencv-python`
- `numpy`
- `pandas`
- `psutil`
- `insightface` (+ its runtime deps)
- `matplotlib`, `scikit-learn` (for `server/research/analyse_results.py`)

If you want, we can generate a `requirements.txt` from your environment.

---

## Run the backend (Flask API)

**Important:** run from the project root so `server` package imports work.

```bash
cd path/to/face_recognition
python -m server.app
```

The API listens on:

- `http://0.0.0.0:5000` (reachable on your LAN via your PC IP)

### API endpoints

- `POST /verify`  
  Body: `{ "image": "<data-url-or-base64>" }`  
  Returns: `{ match, name, score, message }`
- `POST /api/register`  
  Body: `{ "user_id": "...", "image": "<data-url-or-base64>" }`
- `GET /api/dashboard?page=1&search=`  
  Returns user list + recent successful matches.
- `POST /api/delete_user`  
  Body: `{ "user_id": "..." }`

---

## Run the client (HTML)

The UI pages are static HTML files. Serve them with a static web server.

### Option A: serve the `client/templates` folder directly

```bash
cd path/to/face_recognition/client/templates
python -m http.server 3000
```

Open in your browser:

- `http://127.0.0.1:3000/camera.html`
- `http://127.0.0.1:3000/register.html`
- `http://127.0.0.1:3000/dashboard.html`

### Running on your phone (LAN)

1. Ensure your phone and PC are on the same Wi‑Fi.
2. Start Flask: `python -m server.app`
3. Start the static server (example above).
4. From your phone, open:
   - `http://<YOUR_PC_IP>:3000/camera.html`

**Note:** browser camera access (`getUserMedia`) typically requires HTTPS on mobile when using an IP address. If you see `navigator.mediaDevices.getUserMedia` missing, serve the client over **HTTPS** (or use a tunneling/HTTPS dev setup).

---

## Metrics (runtime)

Every `/verify` request logs a row to:

- `server/metrics_log.csv`

Written by `server/src/metrics_logger.py`, columns:

- `timestamp`
- `identity`
- `similarity_score`
- `match`
- `latency_ms` (time spent inside `face_engine.verify()` in ms)
- `cpu_percent`
- `memory_percent`

---

## Research: benchmark + analysis

### 1) Run the benchmark

```bash
cd path/to/face_recognition
python -m server.research.run_benchmark
```

This compares probe images under:

- `dataset_split/probe/`

against enrollment DBs:

- `server/data/database_1_img.pkl`
- `server/data/database_5_img.pkl`

Outputs CSVs into:

- `server/data/results_1_img.csv`
- `server/data/results_5_img.csv`

### 2) Analyse results (EER/ROC)

Run from the folder that contains the CSVs (or adjust the paths in the script):

```bash
cd path/to/face_recognition/server/data
python ..\research\analyse_results.py
```

This prints EER and writes:

- `performance_comparison.png`

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'server'`

Run scripts as modules from the project root:

```bash
cd path/to/face_recognition
python -m server.app
python -m server.research.run_benchmark
```

### `404 File not found` in the static server logs

Your URL path must match the directory you started `http.server` from.

Example: if you run in `client/templates`, then `camera.html` is at:

- `/camera.html` (NOT `/client/templates/camera.html`)

### Phone can load HTML but cannot access camera

On mobile browsers, camera access usually requires **HTTPS** when not on `localhost`.

---

