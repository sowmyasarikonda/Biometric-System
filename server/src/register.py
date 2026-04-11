
import os
import cv2
import pickle
import time
import logging
from insightface.app import FaceAnalysis

import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(CURRENT_DIR, "..", "data", "database.pkl")
# -----------------------------
# Logging setup
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

class FaceRegister:
    def __init__(self, db_path="database.pkl", gallery_folder="anchor_gallery"):
        self.db_path = db_path
        self.gallery_folder = gallery_folder
        
        # Initialize InsightFace model
        self.app_ai = FaceAnalysis(name='buffalo_l')
        
        self.app_ai.prepare(ctx_id=-1, det_size=(640, 640))

    def load_database(self):
        """Loads the database and ensures old single-embedding entries are converted to lists."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'rb') as f:
                    db = pickle.load(f)

                for user in db:
                    if not isinstance(db[user], list):
                        db[user] = [db[user]]
                return db
            except Exception as e:
                logging.error(f"Failed to load database: {e}")
        return {}

    def save_database(self, db):
        try:
            with open(self.db_path, 'wb') as f:
                pickle.dump(db, f)
            logging.info(f"Database {self.db_path} updated successfully.")
        except Exception as e:
            logging.error(f"Failed to save database: {e}")

    def save_new_user(self, user_id, img):
        safe_user_id = "".join(
            c for c in user_id if c.isalnum() or c in (' ', '_', '-')
        ).strip()

        if not safe_user_id:
            return {"success": False, "message": "Invalid user ID."}

        # 2. Extract face embedding
        faces = self.app_ai.get(img)

        if not faces:
            return {"success": False, "message": "No face detected in registration photo."}
            
        if len(faces) > 1:
            return {"success": False, "message": "Multiple faces detected! Please ensure only one person is in the frame."}

        # Get the normalized embedding
        embedding = faces[0].normed_embedding
        #print(embedding)

        # 3. Save physical image to gallery folder
        user_folder = os.path.join(self.gallery_folder, safe_user_id)
        if not os.path.exists(user_folder):
            os.makedirs(user_folder)

        filename = f"face_{int(time.time())}.jpg"
        file_path = os.path.join(user_folder, filename)
        cv2.imwrite(file_path, img)

        # 4. Update the Database
        db = self.load_database()

        if safe_user_id not in db:
            db[safe_user_id] = []

        # Add the new face embedding to the list for this user
        db[safe_user_id].append(embedding)
        self.save_database(db)

        logging.info(f"User {safe_user_id} now has {len(db[safe_user_id])} embeddings.")

        return {
            "success": True,
            "message": f"User {safe_user_id} registered successfully.",
            "embeddings_stored": len(db[safe_user_id])
        }

# Create the instance for easy importing
register_engine = FaceRegister(db_path=DATABASE_PATH)