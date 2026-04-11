"""
build_dataset_split.py
──────────────────────
Rebuilds your dataset_split folder from the VGGFace2 train directory.
Uses exactly the same 200 identities from your original database_1_img.pkl.

Splits each identity into:
  - 15 gallery images  (for 1-image, 5-image random, 5-image quality benchmarks)
  -  5 probe images    (held out entirely from enrollment)

Place this file anywhere and run:
    python build_dataset_split.py

OUTPUT:
    C:\\Users\\IDSL\\face_recognition\\dataset_split\\gallery\\n000046\\*.jpg
    C:\\Users\\IDSL\\face_recognition\\dataset_split\\probe\\n000046\\*.jpg
    ... (200 identities)

Approximate runtime: 2-5 minutes (just copying files, no inference)
"""

import os
import sys
import pickle
import random
import shutil
import time

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
RANDOM_SEED   = 42

PKL_PATH      = r'C:\Users\IDSL\face_recognition\server\data\database_1_img.pkl'
TRAIN_DIR     = r'C:\Users\IDSL\.cache\kagglehub\datasets\dimarodionov\vggface2\versions\1\train'
OUTPUT_DIR    = r'C:\Users\IDSL\face_recognition\dataset_split'

GALLERY_DIR   = os.path.join(OUTPUT_DIR, 'gallery')
PROBE_DIR     = os.path.join(OUTPUT_DIR, 'probe')

GALLERY_COUNT = 15   # images per identity for gallery
PROBE_COUNT   = 5    # images per identity for probe
TOTAL_NEEDED  = GALLERY_COUNT + PROBE_COUNT   # 20 per identity minimum


# ── LOAD IDENTITY LIST FROM PKL ───────────────────────────────────────────────
print("=" * 55)
print("DATASET SPLIT BUILDER")
print("=" * 55)

print(f"\nLoading identity list from pkl...")
with open(PKL_PATH, 'rb') as f:
    db = pickle.load(f)
identities = sorted(db.keys())
print(f"  Identities loaded : {len(identities)}")
print(f"  First 5           : {identities[:5]}")


# ── VALIDATE TRAIN FOLDER ─────────────────────────────────────────────────────
print(f"\nChecking train folder...")
if not os.path.isdir(TRAIN_DIR):
    print(f"ERROR: Train folder not found:\n  {TRAIN_DIR}")
    sys.exit(1)
print(f"  Train folder OK")


# ── PRE-FLIGHT CHECK ──────────────────────────────────────────────────────────
# Check how many images are available per identity before doing anything
print(f"\nRunning pre-flight check on all 200 identities...")
ok            = []
low           = []   # has images but fewer than 20
missing       = []   # not found in train folder at all

for iid in identities:
    folder = os.path.join(TRAIN_DIR, iid)
    if not os.path.isdir(folder):
        missing.append(iid)
        continue
    imgs = [
        f for f in os.listdir(folder)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    if len(imgs) >= TOTAL_NEEDED:
        ok.append((iid, imgs))
    else:
        low.append((iid, imgs))

print(f"  Have 20+ images   : {len(ok)}")
print(f"  Have <20 images   : {len(low)}")
print(f"  Not found         : {len(missing)}")

if missing:
    print(f"\n  Missing identities (not in train folder):")
    for iid in missing:
        print(f"    {iid}")

if low:
    print(f"\n  Low-image identities (will use all available, split proportionally):")
    for iid, imgs in low:
        print(f"    {iid} — {len(imgs)} images available")

# Combine ok and low — we handle low ones gracefully
all_valid = ok + low

if len(all_valid) == 0:
    print("\nERROR: No valid identities found. Check TRAIN_DIR path.")
    sys.exit(1)

print(f"\n  Proceeding with {len(all_valid)} identities.")
if missing:
    print(f"  WARNING: {len(missing)} identities will be skipped (not in train folder).")


# ── BUILD THE SPLIT ───────────────────────────────────────────────────────────
print(f"\nBuilding dataset split...")
print(f"  Gallery : {GALLERY_COUNT} images per identity")
print(f"  Probe   : {PROBE_COUNT} images per identity")
print(f"  Seed    : {RANDOM_SEED}")
print(f"  Output  : {OUTPUT_DIR}\n")

# Create output directories
os.makedirs(GALLERY_DIR, exist_ok=True)
os.makedirs(PROBE_DIR,   exist_ok=True)

random.seed(RANDOM_SEED)

start         = time.time()
gallery_total = 0
probe_total   = 0
skipped       = 0

for idx, (iid, imgs) in enumerate(all_valid, 1):
    src_folder      = os.path.join(TRAIN_DIR, iid)
    gallery_out     = os.path.join(GALLERY_DIR, iid)
    probe_out       = os.path.join(PROBE_DIR,   iid)

    os.makedirs(gallery_out, exist_ok=True)
    os.makedirs(probe_out,   exist_ok=True)

    # Shuffle with fixed seed — deterministic for this identity
    random.shuffle(imgs)

    if len(imgs) >= TOTAL_NEEDED:
        # Normal case — enough images for full split
        gallery_imgs = imgs[:GALLERY_COUNT]
        probe_imgs   = imgs[GALLERY_COUNT:GALLERY_COUNT + PROBE_COUNT]
    else:
        # Low image case — split proportionally, guarantee at least 1 probe
        n_probe      = max(1, min(PROBE_COUNT, len(imgs) // 4))
        n_gallery    = len(imgs) - n_probe
        gallery_imgs = imgs[:n_gallery]
        probe_imgs   = imgs[n_gallery:]

    # Copy gallery images
    for img_name in gallery_imgs:
        src = os.path.join(src_folder, img_name)
        dst = os.path.join(gallery_out, img_name)
        shutil.copy2(src, dst)

    # Copy probe images
    for img_name in probe_imgs:
        src = os.path.join(src_folder, img_name)
        dst = os.path.join(probe_out, img_name)
        shutil.copy2(src, dst)

    gallery_total += len(gallery_imgs)
    probe_total   += len(probe_imgs)

    print(
        f"  [{idx:>3}/{len(all_valid)}] {iid}  "
        f"gallery={len(gallery_imgs)}  probe={len(probe_imgs)}",
        end="\r"
    )

elapsed = time.time() - start


# ── VERIFICATION ──────────────────────────────────────────────────────────────
print(f"\n\n{'='*55}")
print("VERIFICATION")
print(f"{'='*55}")

gallery_identities = [
    d for d in os.listdir(GALLERY_DIR)
    if os.path.isdir(os.path.join(GALLERY_DIR, d))
]
probe_identities = [
    d for d in os.listdir(PROBE_DIR)
    if os.path.isdir(os.path.join(PROBE_DIR, d))
]

# Spot check — show image counts for first 5 identities
print(f"\nSpot check (first 5 identities):")
print(f"  {'Identity':<12} {'Gallery':>10} {'Probe':>8}")
print(f"  {'─'*32}")
for iid in sorted(gallery_identities)[:5]:
    g_imgs = os.listdir(os.path.join(GALLERY_DIR, iid))
    p_imgs = os.listdir(os.path.join(PROBE_DIR,   iid))
    print(f"  {iid:<12} {len(g_imgs):>10} {len(p_imgs):>8}")

print(f"\nSummary:")
print(f"  Gallery identities  : {len(gallery_identities)}")
print(f"  Probe identities    : {len(probe_identities)}")
print(f"  Total gallery imgs  : {gallery_total:,}")
print(f"  Total probe imgs    : {probe_total:,}")
print(f"  Skipped identities  : {len(missing)}")
print(f"  Time taken          : {elapsed:.1f}s ({elapsed/60:.1f} min)")

print(f"\nOutput saved to:")
print(f"  {GALLERY_DIR}")
print(f"  {PROBE_DIR}")

print(f"\n{'='*55}")
print("DONE. Run build_databases_seeded.py next.")
print(f"{'='*55}")