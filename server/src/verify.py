'''import os
import sys
import pickle
import numpy as np
from insightface.app import FaceAnalysis
import cv2
import logging
import torch

# ── PATHS ─────────────────────────────────────────────────────────────────────
CURRENT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(CURRENT_DIR, "..", "data", "database.pkl")
MODEL_DIR     = os.path.join(CURRENT_DIR, "..", "data", "antispoof_models")
ANTISPOOF_DIR = os.path.join(CURRENT_DIR, "antispoof")

# MiniFASNet.py lives in server/src/antispoof/ (placed there by setup.py).
# Must be inserted before any import that references it.
if ANTISPOOF_DIR not in sys.path:
    sys.path.insert(0, ANTISPOOF_DIR)

# ── LOGGING ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
log = logging.getLogger(__name__)

log.info(f"Python executable : {sys.executable}")
log.info(f"PyTorch version   : {torch.__version__}")
log.info(f"ANTISPOOF_DIR     : {ANTISPOOF_DIR}")
log.info(f"MiniFASNet.py exists: {os.path.exists(os.path.join(ANTISPOOF_DIR, 'MiniFASNet.py'))}")


class HeadPoseLiveness:
    def __init__(self):
        # Ratios that indicate a definitive 3D rotation
        self.TURN_RIGHT_THRESHOLD = 2.0  # Nose is physically covering the right side
        self.TURN_LEFT_THRESHOLD = 0.5   # Nose is physically covering the left side

    def check_pose(self, landmarks):
        """
        Analyzes 2D landmarks to determine if the 3D head is turned.
        InsightFace 106-point model: index 72 is the nose tip.
        """
        # Extract all X coordinates from the 106 landmarks
        x_coords = landmarks[:, 0]
        
        # The physical edges of the detected face
        left_edge_x = np.min(x_coords)
        right_edge_x = np.max(x_coords)
        
        # The nose tip
        nose_x = landmarks[72][0]

        # Calculate distances from nose to edges
        left_distance = nose_x - left_edge_x
        right_distance = right_edge_x - nose_x

        # Prevent division by zero if the face is completely mangled
        if right_distance == 0:
            right_distance = 0.001

        # The magic number
        ratio = left_distance / right_distance

        # Determine the current physical pose
        if ratio > self.TURN_RIGHT_THRESHOLD:
            return "RIGHT", ratio
        elif ratio < self.TURN_LEFT_THRESHOLD:
            return "LEFT", ratio
        else:
            return "CENTER", ratio

# ─────────────────────────────────────────────────────────────────────────────
# Face Logic
# ─────────────────────────────────────────────────────────────────────────────
class FaceLogic:

    def __init__(self, db_path=DATABASE_PATH):
        self.db_path          = db_path
        self.database         = {}
        self.last_loaded_time = 0

        # Exclude 1k3d68.onnx (3D landmarks, 144 MB) — not needed for
        # blink detection or recognition.
        self.app_ai = FaceAnalysis(
            name='buffalo_l',
            allowed_modules=['detection', 'recognition', 'landmark_2d_106']
        )
        self.app_ai.prepare(ctx_id=-1, det_size=(640, 640))

        self.liveness_tracker = HeadPoseLiveness()
        self.load_db()

    def load_db(self):
        if os.path.exists(self.db_path):
            current_mtime = os.path.getmtime(self.db_path)
            if current_mtime > self.last_loaded_time:
                try:
                    with open(self.db_path, 'rb') as f:
                        self.database = pickle.load(f)
                    self.last_loaded_time = current_mtime
                    log.info(f"Database loaded — {len(self.database)} users active.")
                except Exception as e:
                    log.error(f"Failed to load database: {e}")

    def compute_similarity(self, emb1, emb2):
        return float(np.dot(emb1, emb2))

    def find_best_match(self, embedding):
        best_match    = "Unknown"
        highest_score = 0.0

        for name, saved_embeddings in self.database.items():
            if not isinstance(saved_embeddings, list):
                saved_embeddings = [saved_embeddings]
            for saved_emb in saved_embeddings:
                score = self.compute_similarity(embedding, saved_emb)
                if score > highest_score:
                    highest_score = score
                    best_match    = name

        return best_match, highest_score

    def get_embedding(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return None
        faces = self.app_ai.get(img)
        if not faces:
            return None
        faces = sorted(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True
        )
        return faces[0].normed_embedding

    def verify(self, img, expected_pose="CENTER"):
        self.load_db()

        if not self.database:
            return {"match": False, "name": "Unknown", "score": 0.0,
                    "message": "Database empty."}

        faces = self.app_ai.get(img)
        if not faces:
            return {"match": False, "name": "Unknown", "score": 0.0,
                    "message": "No face detected."}

        largest_face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        )

        # Extract the 106 landmarks and check the 3D rotation ratio
        current_pose, ratio = self.liveness_tracker.check_pose(largest_face.landmark_2d_106)
        
        log.info(f"Geometry Check -> Expected: {expected_pose} | Detected: {current_pose} (Ratio: {ratio:.2f})")

        if current_pose != expected_pose:
            return {
                "match": False, 
                "name": "Unknown", 
                "score": 0.0,
                "message": f"Spoof Check Failed. Please look {expected_pose}."
            }

        

        embedding                 = largest_face.normed_embedding
        best_match, highest_score = self.find_best_match(embedding)

        if highest_score > 0.8:
            return {"match": True, "name": best_match,
                    "score": round(highest_score, 2), "message": "Access Granted"}

        return {"match": False, "name": "Unknown",
                "score": round(highest_score, 2), "message": "Unknown Face"}

    def verify_two_images(self, path1, path2):
        img1 = cv2.imread(path1)
        img2 = cv2.imread(path2)

        if img1 is None or img2 is None:
            return {'match': False, 'score': 0.0}

        faces1 = self.app_ai.get(img1)
        faces2 = self.app_ai.get(img2)

        if not faces1 or not faces2:
            return {'match': False, 'score': 0.0}

        score = self.compute_similarity(
            faces1[0].normed_embedding,
            faces2[0].normed_embedding
        )
        return {'match': bool(score > 0.4), 'score': score}
    


# ── Module-level engine instance (imported by app.py) ────────────────────────
face_engine = FaceLogic(db_path=DATABASE_PATH)'''

import os
import pickle
import numpy as np
from insightface.app import FaceAnalysis
import cv2
import logging

# ── PATHS ─────────────────────────────────────────────────────────────────────
CURRENT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(CURRENT_DIR, "..", "data", "database.pkl")

# ── LOGGING ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Liveness Engine — Passive Screen Detection
# ─────────────────────────────────────────────────────────────────────────────
class LivenessEngine:
    BRIGHTNESS_THRESHOLD  = 220  # Increased from 200 to ignore "dimmer" office lights
    SCREEN_AREA_RATIO     = 0.35  # Increased from 0.15 based on your 0.321 log
    
    def detect_screen(self, img) -> dict:
        # Focus only on the center of the screen where a phone would be
        h, w = img.shape[:2]
        center_y1, center_y2 = int(h*0.2), int(h*0.8)
        center_x1, center_x2 = int(w*0.2), int(w*0.8)
        roi = img[center_y1:center_y2, center_x1:center_x2]
        
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, bright_mask = cv2.threshold(gray, self.BRIGHTNESS_THRESHOLD, 255, cv2.THRESH_BINARY)

        kernel = np.ones((9, 9), np.uint8)
        bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel)

        roi_area = roi.shape[0] * roi.shape[1]
        bright_area = cv2.countNonZero(bright_mask)
        area_ratio = bright_area / roi_area

        log.info(f"Screen check | ROI area_ratio={area_ratio:.3f}")

        if area_ratio > self.SCREEN_AREA_RATIO:
            bright_pixels = gray[bright_mask == 255]
            if len(bright_pixels) > 0:
                brightness_std = float(np.std(bright_pixels))
                log.info(f"Screen check | brightness_std={brightness_std:.2f}")

                # Strict uniformity check: Screens are < 15, your office was ~21
                if brightness_std < 15: 
                    return {
                        "screen_detected": True,
                        "reason": f"Screen detected (Area: {area_ratio:.2%}, Std: {brightness_std:.1f})",
                        "bright_area_ratio": area_ratio,
                        "brightness_std": brightness_std
                    }

        return {
            "screen_detected": False,
            "reason": "Environment accepted.",
            "bright_area_ratio": area_ratio,
            "brightness_std": 0.0
        }


# ─────────────────────────────────────────────────────────────────────────────
# Face Logic
# ─────────────────────────────────────────────────────────────────────────────
class FaceLogic:

    def __init__(self, db_path=DATABASE_PATH):
        self.db_path          = db_path
        self.database         = {}
        self.last_loaded_time = 0

        self.app_ai = FaceAnalysis(
            name='buffalo_l',
            allowed_modules=['detection', 'recognition', 'landmark_2d_106']
        )
        self.app_ai.prepare(ctx_id=-1, det_size=(640, 640))

        self.liveness = LivenessEngine()
        self.load_db()

    # ── DB ────────────────────────────────────────────────────────────────────

    def load_db(self):
        if not os.path.exists(self.db_path):
            return
        current_mtime = os.path.getmtime(self.db_path)
        if current_mtime <= self.last_loaded_time:
            return
        try:
            with open(self.db_path, 'rb') as f:
                self.database = pickle.load(f)
            for name in self.database:
                if not isinstance(self.database[name], list):
                    self.database[name] = [self.database[name]]
            self.last_loaded_time = current_mtime
            log.info(f"Database loaded — {len(self.database)} users.")
        except Exception as e:
            log.error(f"Failed to load database: {e}")

    # ── Similarity ────────────────────────────────────────────────────────────

    def compute_similarity(self, emb1, emb2) -> float:
        return float(np.dot(emb1, emb2))

    def find_best_match(self, embedding):
        best_match    = "Unknown"
        highest_score = 0.0
        for name, saved_embeddings in self.database.items():
            for saved_emb in saved_embeddings:
                score = self.compute_similarity(embedding, saved_emb)
                if score > highest_score:
                    highest_score = score
                    best_match    = name
        return best_match, highest_score

    # ── Embedding util ────────────────────────────────────────────────────────

    def get_embedding(self, img_path: str):
        img = cv2.imread(img_path)
        if img is None:
            return None
        faces = self.app_ai.get(img)
        if not faces:
            return None
        faces = sorted(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True
        )
        return faces[0].normed_embedding

    # ── Main verify ───────────────────────────────────────────────────────────

    def verify(self, img) -> dict:
        """
        Single-image verification pipeline:
          1. Passive screen detection — reject if a phone/tablet is visible.
          2. Face detection.
          3. Recognition.
        """
        self.load_db()

        if not self.database:
            return {"match": False, "name": "Unknown", "score": 0.0,
                    "message": "Database empty."}

        # ── Step 1: passive liveness ──────────────────────────────────────────
        liveness_result = self.liveness.detect_screen(img)
        log.info(f"Liveness: {liveness_result}")

        ratio = liveness_result.get("bright_area_ratio", 0.0)
        liveness_score = round(max(0.0, 1.0 - (ratio * 2)), 2)

        if liveness_result["screen_detected"]:
            return {
                "match":   False,
                "name":    "Unknown",
                "score":   0.0,
                "liveness_score": liveness_score,
                "message": "Spoof detected: screen visible in frame."
            }

        # ── Step 2: face detection ────────────────────────────────────────────
        faces = self.app_ai.get(img)
        if not faces:
            return {"match": False, "name": "Unknown", "score": 0.0,
                    "message": "No face detected."}

        largest_face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        )

        # ── Step 3: recognition ───────────────────────────────────────────────
        embedding                 = largest_face.normed_embedding
        best_match, highest_score = self.find_best_match(embedding)

        if highest_score > 0.45:
            return {
                "match":   True,
                "name":    best_match,
                "score":   round(highest_score, 2),
                "liveness_score": liveness_score,
                "message": "Access Granted"
            }

        return {
            "match":   False,
            "name":    "Unknown",
            "score":   round(highest_score, 2),
            "liveness_score": liveness_score,
            "message": "Unknown Face"
        }

    def verify_two_images(self, path1: str, path2: str) -> dict:
        img1 = cv2.imread(path1)
        img2 = cv2.imread(path2)
        if img1 is None or img2 is None:
            return {'match': False, 'score': 0.0}
        faces1 = self.app_ai.get(img1)
        faces2 = self.app_ai.get(img2)
        if not faces1 or not faces2:
            return {'match': False, 'score': 0.0}
        score = self.compute_similarity(
            faces1[0].normed_embedding,
            faces2[0].normed_embedding
        )
        return {'match': bool(score > 0.55), 'score': round(score, 2)}

    


# ── Singleton ────────────────────────────────────────────────────────────────
face_engine = FaceLogic(db_path=DATABASE_PATH)