# Face Recognition Hub (Production)

A small **Flask** service that enrolls faces, verifies them against a local gallery, and exposes a simple **web dashboard**. It runs as a **central hub** on your network; browser or app **clients** send images over HTTP.

## Features

- **Face verification** — submit a photo; the service finds the best matching enrolled user (1:N) and returns match / score.
- **Face registration** — enroll a user ID with a face image; embeddings are stored in `database.pkl` and enrollment images are saved under **`production/gallery/<user_id>/`**.
- **Dashboard** — list registered users, search, paginate, delete users, and view recent successful verifications (in-memory feed on the hub).
- **Persistent activity log** — every verification, registration, and user deletion appends a row to **`server/data/activity_log.xlsx`** (Excel) for audit and operations review.
- **Complete user deletion** — removing a user deletes their embeddings from `database.pkl` **and** removes their **`gallery/<user_id>/`** folder when present, then records a **Deletion** row in the activity log.

## Tech stack

- **Python 3** (3.10+ recommended)
- **Flask** + **flask-cors**
- **OpenCV**, **NumPy**
- **openpyxl** — Excel activity log read/write
- **InsightFace** (`buffalo_l`) for detection and face embeddings

## Project structure (production)

```text
production/
├── gallery/                    # Enrollment images (per user subfolder); created at runtime
├── server/
│   ├── app.py                  # Flask app, CORS, Excel logging, delete + gallery cleanup
│   ├── data/
│   │   ├── database.pkl        # Enrolled embeddings (created at runtime)
│   │   └── activity_log.xlsx   # Audit log (created on first logged event)
│   └── src/
│       ├── verify.py           # Face matching logic
│       └── register.py         # Enrollment + DB + gallery writes
└── client/
    └── templates/              # HTML UI (camera, register, dashboard)
```

Run the server with **current working directory** = `production/` so imports and gallery paths resolve correctly. See **`DEPLOYMENT.md`**.

## Quick start

1. `cd production`
2. Create a venv, then install:  
   `pip install flask flask-cors opencv-python numpy insightface onnxruntime openpyxl`
3. Ensure `server/data` exists and is writable (see **`DEPLOYMENT.md`**).
4. `python -m server.app` — listens on `0.0.0.0:5000`.
5. Open `http://<hub-host>:5000/` for the dashboard.

For deployment, API details, and a short brief, see **`DEPLOYMENT.md`**, **`INTEGRATION.md`**, and the **“Handoff for your team”** section in **`DEPLOYMENT.md`**.
