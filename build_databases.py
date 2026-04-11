import os
import pickle
import random
import time
import cv2
from server.src.verify import FaceLogic

# ── FIX 2: Fixed random seed for reproducibility ─────────────────────────────
RANDOM_SEED = 42
MAX_GALLERY = 5


def select_quality_images(engine, person_path, n=5):
    images = [
        f for f in os.listdir(person_path)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]

    scored = []
    for img_name in images:
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        faces = engine.app_ai.get(img)
        if not faces:
            continue
        # InsightFace detection confidence score
        best_face = max(faces, key=lambda f: f.det_score)
        scored.append((img_path, float(best_face.det_score)))

    # Sort by confidence descending, take top n
    scored.sort(key=lambda x: x[1], reverse=True)
    return [path for path, _ in scored[:n]]


def main():
    print("Starting script... Please wait while the AI models load into memory!")

    project_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_split_dir = os.path.join(project_dir, "dataset_split")

    # ── FIX 1: Changed 'enrollment' to 'gallery' ─────────────────────────────
    enroll_dir = os.path.join(dataset_split_dir, "gallery")

    server_data_dir = os.path.join(project_dir, "server", "data")
    os.makedirs(server_data_dir, exist_ok=True)

    engine = FaceLogic(db_path=os.path.join(server_data_dir, "database_1_img.pkl"))

    db_1 = {}
    db_5 = {}
    db_5_quality = {}

    if not os.path.exists(enroll_dir):
        raise FileNotFoundError(
            f"Cannot find directory '{enroll_dir}'. Please make sure it exists."
        )

    identities = [
        d for d in os.listdir(enroll_dir)
        if os.path.isdir(os.path.join(enroll_dir, d))
    ]
    total_identities = len(identities)

    print(f"\nModels loaded! Found {total_identities} users in the gallery folder.")
    print("Starting face extraction...\n")

    start_time = time.time()
    total_images_processed = 0
    total_skipped = 0

    for idx, person in enumerate(identities, 1):
        person_path = os.path.join(enroll_dir, person)
        all_images = [
            f for f in os.listdir(person_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

        if not all_images:
            continue

        print(
            f"[{idx}/{total_identities}] Processing user: {person} ({len(all_images)} images)...",
            end=" ",
            flush=True
        )

        # ── FIX 2: Seed before every shuffle so selection is reproducible ─────
        # Re-seed per identity so each identity's shuffle is independent
        # but deterministic. Same seed = same 1 image selected every run.
        random.seed(RANDOM_SEED)

        # ── FIX 3: Shuffle all available images, not just first 5 ─────────────
        # With 15 images per identity, this selects 1 and 5 from the full pool
        shuffled = all_images.copy()
        random.shuffle(shuffled)

        db_1[person] = []
        db_5[person] = []
        count = 0

        for img_name in shuffled:
            if count >= MAX_GALLERY:
                break
            img_path = os.path.join(person_path, img_name)
            emb = engine.get_embedding(img_path)
            if emb is None:
                total_skipped += 1
                continue
            db_5[person].append(emb)
            if count == 0:
                db_1[person].append(emb)
            count += 1
            total_images_processed += 1

        # ── QUALITY SELECTION (unchanged — deterministic, no seed needed) ─────
        db_5_quality[person] = []
        quality_paths = select_quality_images(engine, person_path, n=MAX_GALLERY)

        for img_path in quality_paths:
            emb = engine.get_embedding(img_path)
            if emb is None:
                total_skipped += 1
                continue
            db_5_quality[person].append(emb)
            total_images_processed += 1

        print(
            f"Done! "
            f"(random_1={len(db_1[person])}, "
            f"random_5={len(db_5[person])}, "
            f"quality_5={len(db_5_quality[person])})"
        )

    # ── SAVE ALL THREE DATABASES ──────────────────────────────────────────────
    path_1 = os.path.join(server_data_dir, "database_1_img.pkl")
    path_5 = os.path.join(server_data_dir, "database_5_img.pkl")
    path_q = os.path.join(server_data_dir, "database_5_quality.pkl")

    with open(path_1, 'wb') as f:
        pickle.dump(db_1, f)

    with open(path_5, 'wb') as f:
        pickle.dump(db_5, f)

    with open(path_q, 'wb') as f:
        pickle.dump(db_5_quality, f)

    end_time = time.time()
    elapsed_time = end_time - start_time

    print("\n" + "=" * 50)
    print("EXTRACTION COMPLETE")
    print("=" * 50)
    print(f"Total Users Processed  : {total_identities}")
    print(f"Total Images Processed : {total_images_processed}")
    print(f"Total Images Skipped   : {total_skipped}")
    print(f"Total Time Taken       : {elapsed_time:.2f} seconds")
    if total_images_processed > 0:
        print(f"Average Speed          : {elapsed_time / total_images_processed:.2f} seconds per image")
    print(f"Random seed used       : {RANDOM_SEED}")
    print("=" * 50)
    print(f"SUCCESS: Created database_1_img.pkl     ({len(db_1)} users)")
    print(f"SUCCESS: Created database_5_img.pkl     ({len(db_5)} users)")
    print(f"SUCCESS: Created database_5_quality.pkl ({len(db_5_quality)} users)")


if __name__ == "__main__":
    main()