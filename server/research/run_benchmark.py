import os
import sys
import pandas as pd
import time

# --- BASE DIRECTORIES ---
# This script lives in server/research/
# server/research/ -> server/ -> project root
SERVER_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_DIR = os.path.dirname(SERVER_DIR)

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from server.src.verify import FaceLogic

# --- PATHS ---
DB_PATH_1         = os.path.join(SERVER_DIR, "data", "database_1_img.pkl")
DB_PATH_5         = os.path.join(SERVER_DIR, "data", "database_5_img.pkl")
DB_PATH_5_QUALITY = os.path.join(SERVER_DIR, "data", "database_5_quality.pkl")
PROBE_DIR         = os.path.join(PROJECT_DIR, "dataset_split", "probe")


def evaluate_database(db_path, output_csv):
    # ── FIX 2: Skip gracefully if database file doesn't exist yet ─────────────
    if not os.path.exists(db_path):
        print(f"\n[SKIPPED] {os.path.basename(db_path)} not found.")
        print(f"  Run build_databases.py first to generate this database.")
        return

    print(f"\n{'='*50}")
    print(f"STARTING BENCHMARK")
    print(f"  Database : {os.path.basename(db_path)}")
    print(f"  Output   : {output_csv}")
    print(f"{'='*50}")

    engine = FaceLogic(db_path=db_path)
    engine.load_db()
    gallery_db = engine.database

    if not gallery_db:
        print(f"ERROR: {db_path} loaded but is empty!")
        return

    print(f"Gallery loaded: {len(gallery_db)} identities enrolled.")

    results  = []
    skipped  = 0

    probe_identities = sorted([
        d for d in os.listdir(PROBE_DIR)
        if os.path.isdir(os.path.join(PROBE_DIR, d))
    ])
    total_probes = len(probe_identities)
    print(f"Probe identities: {total_probes}")
    print(f"Expected trials (approx): {total_probes * len(gallery_db) * 5:,}")
    print(f"\nRunning benchmark...\n")

    start_time = time.time()

    for idx, probe_id in enumerate(probe_identities, 1):
        probe_path   = os.path.join(PROBE_DIR, probe_id)
        probe_images = sorted([
            f for f in os.listdir(probe_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

        # ── FIX 3: Show ETA alongside progress ────────────────────────────────
        elapsed = time.time() - start_time
        eta     = (elapsed / idx) * (total_probes - idx) if idx > 1 else 0
        print(
            f"  [{idx:>3}/{total_probes}] {probe_id:<15} "
            f"elapsed: {elapsed/60:.1f}m  ETA: {eta/60:.1f}m",
            end="\r"
        )

        for probe_img_name in probe_images:
            probe_img_path = os.path.join(probe_path, probe_img_name)

            probe_emb = engine.get_embedding(probe_img_path)
            if probe_emb is None:
                skipped += 1
                continue

            for gallery_id, saved_embeddings in gallery_db.items():
                trial_type = "genuine" if probe_id == gallery_id else "impostor"

                if not isinstance(saved_embeddings, list):
                    saved_embeddings = [saved_embeddings]

                scores = [
                    engine.compute_similarity(probe_emb, e)
                    for e in saved_embeddings
                ]
                highest_score = max(scores) if scores else 0.0

                results.append({
                    "trial_type": trial_type,
                    "probe_id":   probe_id,
                    "gallery_id": gallery_id,
                    "score":      float(highest_score),
                })

    # Save results
    output_path = os.path.join(SERVER_DIR, "data", output_csv)
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)

    elapsed_total   = time.time() - start_time
    genuine_count   = (df['trial_type'] == 'genuine').sum()
    impostor_count  = (df['trial_type'] == 'impostor').sum()

    print(f"\n\n{'─'*50}")
    print(f"DONE: {os.path.basename(db_path)}")
    print(f"  Total trials    : {len(df):,}")
    print(f"  Genuine trials  : {genuine_count:,}")
    print(f"  Impostor trials : {impostor_count:,}")
    print(f"  Skipped images  : {skipped}")
    print(f"  Time taken      : {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"  Saved to        : {output_path}")
    print(f"{'─'*50}")


def main():
    # ── FIX 1: Verify paths before running anything ───────────────────────────
    print("=" * 50)
    print("BENCHMARK RUNNER")
    print("=" * 50)
    print(f"SERVER_DIR  : {SERVER_DIR}")
    print(f"PROJECT_DIR : {PROJECT_DIR}")
    print(f"PROBE_DIR   : {PROBE_DIR}")

    if not os.path.isdir(PROBE_DIR):
        print(f"\nERROR: Probe directory not found: {PROBE_DIR}")
        print("Check that dataset_split/probe exists in your project root.")
        sys.exit(1)
    else:
        probe_count = len([
            d for d in os.listdir(PROBE_DIR)
            if os.path.isdir(os.path.join(PROBE_DIR, d))
        ])
        print(f"Probe dir OK: {probe_count} identities found")

    # 1. 1-image random enrollment
    evaluate_database(DB_PATH_1, "results_1_img.csv")

    # 2. 5-image random enrollment
    evaluate_database(DB_PATH_5, "results_5_img.csv")

    # 3. 5-image quality-filtered enrollment
    #    Skipped automatically if database_5_quality.pkl doesn't exist yet
    evaluate_database(DB_PATH_5_QUALITY, "results_5_quality.csv")

    print("\n" + "=" * 50)
    print("ALL BENCHMARKS COMPLETE.")
    print("Run analyse_results_full.py next.")
    print("=" * 50)


if __name__ == "__main__":
    main()