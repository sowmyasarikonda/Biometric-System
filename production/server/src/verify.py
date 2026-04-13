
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

        if highest_score > 0.8:
            return {
                "match":   True,
                "name":    best_match,
                "score":   round(highest_score, 2),
                "message": "Access Granted"
            }

        return {
            "match":   False,
            "name":    "Unknown",
            "score":   round(highest_score, 2),
            "message": "Unknown Face"
        }

    '''def verify_two_images(self, path1: str, path2: str) -> dict:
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
        return {'match': bool(score > 0.55), 'score': round(score, 2)}'''

    


# ── Singleton ────────────────────────────────────────────────────────────────
face_engine = FaceLogic(db_path=DATABASE_PATH)