
'''
import os
import cv2
import numpy as np
import base64
import pickle
import time
from collections import deque
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask import send_from_directory

# --- IMPORT LOCAL MODULES ---
from server.src.register import register_engine
from server.src.verify import face_engine

# --- PATHS ---
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "data", "database.pkl")
TEMPLATE_DIR  = os.path.join(BASE_DIR, '..', 'client', 'templates')
print(f"TEMPLATE_DIR = {os.path.abspath(TEMPLATE_DIR)}")

# --- INITIALIZE APP ---
app = Flask(__name__, template_folder=TEMPLATE_DIR)
CORS(app)

# --- ENSURE DATABASE EXISTS ---
if not os.path.exists(DATABASE_PATH):
    with open(DATABASE_PATH, "wb") as f:
        pickle.dump({}, f)

# --- RECENT ACTIVITY ---
recent_activity = deque(maxlen=1000)


# --- ROUTES ---

@app.route('/verify', methods=['POST'])
def process_image():
    try:
        if not request.is_json:
            return jsonify({"success": False, "message": "Request body must be JSON"}), 400

        data = request.get_json(silent=True) or {}

        if 'image' not in data or not data['image']:
            return jsonify({"success": False, "message": "Missing image payload"}), 400

        base64_string = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes     = base64.b64decode(base64_string)
        np_arr        = np.frombuffer(img_bytes, np.uint8)
        opencv_img    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if opencv_img is None:
            return jsonify({"match": False, "message": "Decode failed"}), 400

        start_time = time.perf_counter()
        judgment   = face_engine.verify(opencv_img)
        latency    = (time.perf_counter() - start_time) * 1000

        if judgment.get("match"):
            recent_activity.append({
                "name":  judgment['name'],
                "time":  time.strftime('%H:%M:%S'),
                "score": round(judgment['score'], 4)
            })

        return jsonify(judgment)

    except Exception as e:
        return jsonify({"match": False, "message": str(e)}), 500


@app.route('/api/register', methods=['POST'])
def register_new_face():
    try:
        if not request.is_json:
            return jsonify({"success": False, "message": "Request body must be JSON"}), 400

        data = request.get_json(silent=True) or {}
        if 'user_id' not in data or not str(data['user_id']).strip():
            return jsonify({"success": False, "message": "Missing user_id payload"}), 400
        if 'image' not in data or not data['image']:
            return jsonify({"success": False, "message": "Missing image payload"}), 400

        user_id       = data['user_id']
        base64_string = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes     = base64.b64decode(base64_string)
        np_arr        = np.frombuffer(img_bytes, np.uint8)
        opencv_img    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        result = register_engine.save_new_user(user_id, opencv_img)
        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/dashboard', methods=['GET'])
def get_stats():
    last_update = "Never"
    user_count  = 0
    users_list  = []

    page         = int(request.args.get('page', 1))
    search_query = request.args.get('search', '').strip().lower()
    per_page     = 10

    if os.path.exists(DATABASE_PATH):
        mtime       = os.path.getmtime(DATABASE_PATH)
        last_update = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mtime))

        try:
            with open(DATABASE_PATH, 'rb') as f:
                db         = pickle.load(f)
                user_count = len(db)
                for user_id in db.keys():
                    str_id = str(user_id)
                    if search_query in str_id.lower():
                        users_list.append({"user_id": str_id, "date": "Stored"})
        except Exception as e:
            print(f"[ERROR] Dashboard read error: {e}")

    match_count     = len(users_list)
    start_index     = (page - 1) * per_page
    end_index       = start_index + per_page
    paginated_users = users_list[start_index:end_index]

    return jsonify({
        "last_update":  last_update,
        "user_count":   user_count,
        "match_count":  match_count,
        "recent_logs":  list(recent_activity)[-10:],
        "users":        paginated_users,
        "current_page": page,
        "has_next":     end_index < match_count
    })


@app.route('/api/delete_user', methods=['POST'])
def delete_user():
    try:
        data    = request.json
        user_id = data.get('user_id')
        if not user_id:
            return jsonify({"success": False, "message": "User ID required"}), 400

        if os.path.exists(DATABASE_PATH):
            with open(DATABASE_PATH, 'rb') as f:
                db = pickle.load(f)

            if user_id in db:
                del db[user_id]
                with open(DATABASE_PATH, 'wb') as f:
                    pickle.dump(db, f)
                return jsonify({"success": True, "message": f"User {user_id} deleted."})

        return jsonify({"success": False, "message": "User not found."}), 404

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/')
def home():
    return send_from_directory(TEMPLATE_DIR, 'dashboard.html')

@app.route('/camera.html')
def camera():
    return send_from_directory(TEMPLATE_DIR, 'camera.html')

@app.route('/register.html')
def register_page():
    return send_from_directory(TEMPLATE_DIR, 'register.html')

@app.route('/dashboard.html')
def dashboard_page():
    return send_from_directory(TEMPLATE_DIR, 'dashboard.html')


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False)'''

import os
import shutil
import cv2
import numpy as np
import base64
import pickle
import time
from collections import deque
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS
from flask import send_from_directory

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

# --- IMPORT LOCAL MODULES ---
from server.src.register import register_engine
from server.src.verify import face_engine

# --- PATHS ---
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))          # .../production/server/
PRODUCTION_DIR  = os.path.dirname(BASE_DIR)                           # .../production/
DATABASE_PATH   = os.path.join(BASE_DIR, "data", "database.pkl")
GALLERY_DIR     = os.path.join(PRODUCTION_DIR, "gallery")             # .../production/gallery/
TEMPLATE_DIR    = os.path.join(BASE_DIR, '..', 'client', 'templates')
EXCEL_LOG_PATH  = os.path.join(BASE_DIR, "data", "activity_log.xlsx")

print(f"TEMPLATE_DIR = {os.path.abspath(TEMPLATE_DIR)}")

# --- INITIALIZE APP ---
app = Flask(__name__, template_folder=TEMPLATE_DIR)
CORS(app)

# --- ENSURE DATABASE EXISTS ---
if not os.path.exists(DATABASE_PATH):
    with open(DATABASE_PATH, "wb") as f:
        pickle.dump({}, f)

# --- ENSURE GALLERY DIR EXISTS ---
os.makedirs(GALLERY_DIR, exist_ok=True)

# --- RECENT ACTIVITY ---
recent_activity = deque(maxlen=1000)


# ── EXCEL LOGGING HELPERS ─────────────────────────────────────────────────────

HEADERS = [
    "Timestamp", "Event", "User ID", "Similarity Score",
    "Match", "Threshold Used", "Notes"
]

def _init_excel():
    """Create the Excel log with headers and styled header row if it doesn't exist."""
    if os.path.exists(EXCEL_LOG_PATH):
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "Activity Log"

    # Write headers
    for col_idx, header in enumerate(HEADERS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font      = Font(bold=True, color="FFFFFF", name="Arial")
        cell.fill      = PatternFill("solid", start_color="2E75B6")
        cell.alignment = Alignment(horizontal="center")

    # Column widths
    widths = [22, 16, 20, 18, 10, 16, 30]
    for col_idx, w in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = w

    wb.save(EXCEL_LOG_PATH)


def _append_excel(event: str, user_id: str, score=None, match=None,
                  threshold=None, notes: str = ""):
    """Append one row to the Excel activity log."""
    _init_excel()
    try:
        wb = load_workbook(EXCEL_LOG_PATH)
        ws = wb.active
        next_row = ws.max_row + 1
        row_data = [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            event,
            user_id,
            round(float(score), 4) if score is not None else "",
            str(match) if match is not None else "",
            threshold if threshold is not None else "",
            notes,
        ]
        for col_idx, value in enumerate(row_data, start=1):
            cell = ws.cell(row=next_row, column=col_idx, value=value)
            cell.font = Font(name="Arial")
            # Zebra striping
            if next_row % 2 == 0:
                cell.fill = PatternFill("solid", start_color="DCE6F1")
        wb.save(EXCEL_LOG_PATH)
    except Exception as e:
        print(f"[WARN] Excel log write failed: {e}")


# ── ROUTES ────────────────────────────────────────────────────────────────────

@app.route('/verify', methods=['POST'])
def process_image():
    try:
        if not request.is_json:
            return jsonify({"success": False, "message": "Request body must be JSON"}), 400

        data = request.get_json(silent=True) or {}
        if 'image' not in data or not data['image']:
            return jsonify({"success": False, "message": "Missing image payload"}), 400

        base64_string = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes     = base64.b64decode(base64_string)
        np_arr        = np.frombuffer(img_bytes, np.uint8)
        opencv_img    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if opencv_img is None:
            return jsonify({"match": False, "message": "Decode failed"}), 400

        start_time = time.perf_counter()
        judgment   = face_engine.verify(opencv_img)
        latency    = (time.perf_counter() - start_time) * 1000

        matched_id = judgment.get("name", "Unknown")
        score      = judgment.get("score", 0)
        matched    = judgment.get("match", False)

        if matched:
            recent_activity.append({
                "name":  matched_id,
                "time":  time.strftime('%H:%M:%S'),
                "score": round(score, 4)
            })

        # Log to Excel
        _append_excel(
            event="Verification",
            user_id=matched_id if matched else "No Match",
            score=score,
            match=matched,
            threshold=face_engine.threshold if hasattr(face_engine, "threshold") else 0.8,
            notes=f"Latency: {latency:.1f} ms"
        )

        return jsonify(judgment)

    except Exception as e:
        return jsonify({"match": False, "message": str(e)}), 500


@app.route('/api/register', methods=['POST'])
def register_new_face():
    try:
        if not request.is_json:
            return jsonify({"success": False, "message": "Request body must be JSON"}), 400

        data = request.get_json(silent=True) or {}
        if 'user_id' not in data or not str(data['user_id']).strip():
            return jsonify({"success": False, "message": "Missing user_id payload"}), 400
        if 'image' not in data or not data['image']:
            return jsonify({"success": False, "message": "Missing image payload"}), 400

        user_id       = data['user_id']
        base64_string = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes     = base64.b64decode(base64_string)
        np_arr        = np.frombuffer(img_bytes, np.uint8)
        opencv_img    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        result = register_engine.save_new_user(user_id, opencv_img)

        # Log to Excel
        success = result.get("success", False)
        _append_excel(
            event="Registration",
            user_id=user_id,
            match=success,
            notes=result.get("message", "")
        )

        return jsonify(result)

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/dashboard', methods=['GET'])
def get_stats():
    last_update = "Never"
    user_count  = 0
    users_list  = []

    page         = int(request.args.get('page', 1))
    search_query = request.args.get('search', '').strip().lower()
    per_page     = 10

    if os.path.exists(DATABASE_PATH):
        mtime       = os.path.getmtime(DATABASE_PATH)
        last_update = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mtime))

        try:
            with open(DATABASE_PATH, 'rb') as f:
                db         = pickle.load(f)
                user_count = len(db)
                for user_id in db.keys():
                    str_id = str(user_id)
                    if search_query in str_id.lower():
                        users_list.append({"user_id": str_id, "date": "Stored"})
        except Exception as e:
            print(f"[ERROR] Dashboard read error: {e}")

    match_count     = len(users_list)
    start_index     = (page - 1) * per_page
    end_index       = start_index + per_page
    paginated_users = users_list[start_index:end_index]

    return jsonify({
        "last_update":  last_update,
        "user_count":   user_count,
        "match_count":  match_count,
        "recent_logs":  list(recent_activity)[-10:],
        "users":        paginated_users,
        "current_page": page,
        "has_next":     end_index < match_count
    })


@app.route('/api/delete_user', methods=['POST'])
def delete_user():
    try:
        data    = request.json
        user_id = data.get('user_id')
        if not user_id:
            return jsonify({"success": False, "message": "User ID required"}), 400

        deleted_from = []

        # 1. Remove from embedding database (database.pkl)
        if os.path.exists(DATABASE_PATH):
            with open(DATABASE_PATH, 'rb') as f:
                db = pickle.load(f)

            if user_id in db:
                del db[user_id]
                with open(DATABASE_PATH, 'wb') as f:
                    pickle.dump(db, f)
                deleted_from.append("embedding database")
            else:
                return jsonify({"success": False, "message": "User not found."}), 404

        # 2. Remove from anchor gallery folder (data/gallery/<user_id>/)
        user_gallery_path = os.path.join(GALLERY_DIR, user_id)
        if os.path.isdir(user_gallery_path):
            shutil.rmtree(user_gallery_path)
            deleted_from.append("anchor gallery")

        # 3. Log deletion to Excel
        _append_excel(
            event="Deletion",
            user_id=user_id,
            notes=f"Removed from: {', '.join(deleted_from) if deleted_from else 'N/A'}"
        )

        return jsonify({
            "success": True,
            "message": f"User '{user_id}' deleted from: {', '.join(deleted_from)}."
        })

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


# ── STATIC PAGES ──────────────────────────────────────────────────────────────

@app.route('/')
def home():
    return send_from_directory(TEMPLATE_DIR, 'dashboard.html')

@app.route('/camera.html')
def camera():
    return send_from_directory(TEMPLATE_DIR, 'camera.html')

@app.route('/register.html')
def register_page():
    return send_from_directory(TEMPLATE_DIR, 'register.html')

@app.route('/dashboard.html')
def dashboard_page():
    return send_from_directory(TEMPLATE_DIR, 'dashboard.html')


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=False)