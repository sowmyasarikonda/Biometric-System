# Deployment guide — Production package

This document is for **deployment engineers** bringing up the hub from the **`production/`** directory. It covers verification, registration, dashboard, **Excel activity logging**, and **user deletion** (embeddings + gallery). It does not cover research code outside `production/`.

---

## Handoff

Send this block as-is if helpful:

- **What it is:** A Python **Flask** “hub” on port **5000** (by default) that receives face images over HTTP for **registration** and **1:N verification**, plus a small **admin dashboard** in the browser.
- **Where it lives:** Deploy from the **`production/`** folder only. Start the process with **working directory = `production/`** (`python -m server.app` or WSGI equivalent).
- **What gets stored:**  
  - **`server/data/database.pkl`** — face embeddings (must be backed up).  
  - **`server/data/activity_log.xlsx`** — append-only style **audit log** (Verification / Registration / Deletion rows); back this up if you need history.  
  - **`gallery/<user_id>/`** — JPEGs captured at registration; deleted when a user is removed via **`POST /api/delete_user`** (if that folder exists).
- **Dependencies:** Python 3.10+, plus `flask`, `flask-cors`, `opencv-python`, `numpy`, `insightface`, `onnxruntime`, **`openpyxl`** (required for the activity log).
- **Ops notes:** InsightFace may download models on first run (outbound HTTPS). The dashboard’s “recent activity” strip is **in-memory** and resets on restart; long-term history is in **`activity_log.xlsx`**. If Excel writes fail, the API still responds but a warning is printed to the server console.

---

## What you need (no implied local setup)

- A machine (physical or VM) reachable by your clients.
- **Python 3.10+** on the **PATH** used by the service.
- Write permission to **`production/server/data/`**, **`production/gallery/`**, and the process ability to create/update **`activity_log.xlsx`**.
- Firewall: allow inbound TCP on your chosen port (default **5000**).

The absolute path to **`production/`** is your choice (clone directory, release artifact, etc.).

---

## Required folders

Paths are relative to **`production/`** (application root).

| Path | Required? | Created by whom | Purpose |
|------|-----------|-----------------|--------|
| `server/` | Yes | Repository | `app.py`, package root. |
| `server/src/` | Yes | Repository | `verify.py`, `register.py`. |
| `server/data/` | Yes (writable) | You or first start | `database.pkl`, **`activity_log.xlsx`**. |
| `client/templates/` | Yes | Repository | HTML UI. |
| `gallery/` | Created at runtime | App (`makedirs` + registration) | Enrollment images per user: `gallery/<user_id>/`. |

**Create data directory if needed:**

```bash
# From inside production/
mkdir -p server/data
```

Windows (PowerShell):

```powershell
New-Item -ItemType Directory -Force -Path server\data
```

The app also ensures **`gallery/`** exists at startup under **`production/gallery/`**.

---

## Activity log (`activity_log.xlsx`)

- **Location:** `production/server/data/activity_log.xlsx`
- **Created:** On the first event that triggers logging (styled header row is written automatically).
- **Library:** `openpyxl` (required dependency).
- **Columns:** `Timestamp`, `Event`, `User ID`, `Similarity Score`, `Match`, `Threshold Used`, `Notes`
- **Event values:** `Verification` (each `/verify` call), `Registration` (each `/api/register` response), `Deletion` (successful `/api/delete_user`).
- **Failure behavior:** If a row cannot be written, the server prints `[WARN] Excel log write failed: ...` and continues serving API responses.
- **Concurrency:** Multiple workers writing the same file can corrupt or lock the workbook; prefer **one worker** for the ML process or centralize logging later.
- **Backup:** Include this file in your backup policy if audit history matters.

---

## Dependencies (required)

| Package | Role |
|---------|------|
| `flask` | HTTP server |
| `flask-cors` | Browser cross-origin calls |
| `opencv-python` | Image decode |
| `numpy` | Embeddings / arrays |
| `insightface` | Detection + recognition |
| `onnxruntime` | Typical InsightFace backend |
| **`openpyxl`** | **Excel activity log** |

**Install command**

```bash
pip install flask flask-cors opencv-python numpy insightface onnxruntime openpyxl
```

**First run:** InsightFace may download weights; outbound HTTPS and disk space required.

**Pinning:** Use `pip freeze > requirements.lock` from a tested venv and `pip install -r requirements.lock` in production.

---

## Installation procedure

1. Copy the repository or release artifact to the hub.

2. Set the application root:

   ```bash
   cd /path/to/your/checkout/production
   ```

3. Create and activate a virtual environment (recommended).

4. `python -m pip install --upgrade pip` (optional).

5. Install packages (table above).

6. Ensure **`server/data/`** exists and is writable.

---

## Environment variables

None are **required** by `production/server/app.py` today.

| Variable | Notes |
|----------|------|
| `FLASK_DEBUG` | Omit or `0` in production. |

---

## Working directory (mandatory)

The process **cwd** must be **`production/`**.

- Correct: `cd production && python -m server.app`
- Wrong: `cd production/server && python -m server.app` (imports break).

**Gallery path:** Registration writes to **`gallery/<user_id>/`** relative to **`production/`** (same tree the delete route removes).

---

## How to run: development

```bash
cd /path/to/checkout/production
source .venv/bin/activate   # if using venv
python -m server.app
```

- **Bind:** `0.0.0.0:5000`  
- **CORS:** enabled  

**Smoke test:**

```bash
curl -sS "http://127.0.0.1:5000/api/dashboard"
```

---

## How to run: production (recommended)

Use a WSGI server; prefer **one worker** if each worker loads large models (and to reduce Excel file contention).

### Gunicorn (Linux / containers)

```bash
pip install gunicorn
cd /path/to/checkout/production
source .venv/bin/activate
gunicorn -w 1 -b 0.0.0.0:5000 "server.app:app"
```

### Waitress (Windows-friendly)

```bash
pip install waitress
cd /path/to/checkout/production
source .venv/bin/activate
waitress-serve --listen=0.0.0.0:5000 server.app:app
```

Use a reverse proxy (e.g. nginx) for TLS and timeouts when exposed beyond the LAN.

---

## Serving the web UI

| URL | Page |
|-----|------|
| `/` | Dashboard |
| `/dashboard.html` | Dashboard |
| `/camera.html` | Live verification |
| `/register.html` | Registration |

---

## User deletion behavior (server-side)

When **`POST /api/delete_user`** succeeds:

1. The user key is removed from **`server/data/database.pkl`** (404 if the key is missing).
2. If **`production/gallery/<user_id>/`** exists, it is **removed recursively**.
3. A **`Deletion`** row is appended to **`activity_log.xlsx`** (notes indicate what was removed).

If the user is not in the pickle database, the API returns **404** and **does not** delete a gallery folder (orphan folders are possible if data was edited manually—clean up on disk if needed).

---

## Troubleshooting

| Symptom | Check |
|---------|--------|
| `No module named 'server'` | Cwd must be `production/`; use `python -m server.app`. |
| `No module named 'openpyxl'` | Install **`openpyxl`**; logging to Excel is disabled only in the sense that writes fail with a console warning. |
| `[WARN] Excel log write failed` | Disk full, permissions, file locked (e.g. open in Excel), or multi-worker contention. |
| Gallery not deleted | User must exist in **`database.pkl`** first; delete uses the **exact** `user_id` key. |
| Wrong gallery location | Restart with cwd = **`production/`** so `gallery/` is under that tree. |
| Empty dashboard | No enrollments or missing `database.pkl`. |
| InsightFace errors on first run | Network for model download; disk space. |

---

## After deploy (enterprise)

Typical follow-ups: TLS at proxy, API authentication, rate limits, monitored backups of **`database.pkl`** and **`activity_log.xlsx`**, and eventually replacing pickle/Excel with a database and centralized logging.
