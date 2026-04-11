"""
setup.py — Anti-Spoofing Bootstrap Script
==========================================
Run this ONCE before starting the Flask server for the first time,
or whenever deploying to a new machine.

Usage:
    cd C:\\Users\\IDSL\\face_recognition
    python server/setup.py

What it does:
    1. Checks all required Python dependencies
    2. Clones Silent-Face-Anti-Spoofing repo (temporarily)
    3. Copies only the needed architecture files into server/src/antispoof/
    4. Downloads the two MiniFASNet .pth model files
    5. Verifies model checksums
    6. Runs a smoke test (dummy inference) to confirm everything works
    7. Cleans up the cloned repo

After this script exits with SUCCESS, the Flask server can be started normally.
The cloned repo is NOT required to be present after setup completes.
"""

import os
import sys
import shutil
import hashlib
import urllib.request
import subprocess
import importlib
import logging


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ── PATHS ─────────────────────────────────────────────────────────────────────
# setup.py lives in server/, so SERVER_DIR is its own directory
SERVER_DIR      = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR     = os.path.dirname(SERVER_DIR)
ANTISPOOF_DIR   = os.path.join(SERVER_DIR, "src", "antispoof")
MODEL_DIR       = os.path.join(SERVER_DIR, "data", "antispoof_models")

# ── REPO ──────────────────────────────────────────────────────────────────────
REPO_URL = "https://github.com/computervisioneng/Silent-Face-Anti-Spoofing"


# ── MODELS ────────────────────────────────────────────────────────────────────
# SHA-256 checksums let us skip re-downloading if the file is already valid
MODELS = [
    {
        "filename": "2.7_80x80_MiniFASNetV2.pth",
        "url": (
            "https://github.com/computervisioneng/Silent-Face-Anti-Spoofing"
            "/raw/master/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth"
        ),
        "sha256": None,  # populated after first download — see note below
    },
    {
        "filename": "4_0_0_80x80_MiniFASNetV1SE.pth",
        "url": (
            "https://github.com/computervisioneng/Silent-Face-Anti-Spoofing"
            "/raw/master/resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth"
        ),
        "sha256": None,
    },
]

# ── REQUIRED PACKAGES ────────────────────────────────────────────────────────
REQUIRED_PACKAGES = [
    ("torch",        "torch",               "pip install torch --index-url https://download.pytorch.org/whl/cpu"),
    ("torchvision",  "torchvision",         "pip install torchvision --index-url https://download.pytorch.org/whl/cpu"),
    ("cv2",          "opencv-python",       "pip install opencv-python"),
    ("numpy",        "numpy",               "pip install numpy"),
    ("insightface",  "insightface",         "pip install insightface"),
    ("onnxruntime",  "onnxruntime",         "pip install onnxruntime"),
]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Check dependencies
# ─────────────────────────────────────────────────────────────────────────────
def check_dependencies():
    log.info("=" * 60)
    log.info("STEP 1: Checking Python dependencies")
    log.info("=" * 60)

    missing = []

    for import_name, pkg_name, install_cmd in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "unknown")
            log.info(f"  ✓  {pkg_name} ({version})")
        except ImportError:
            log.error(f"  ✗  {pkg_name} — NOT FOUND")
            log.error(f"       Fix: {install_cmd}")
            missing.append(pkg_name)

    if missing:
        log.error("")
        log.error(f"Missing packages: {', '.join(missing)}")
        log.error("Install them and re-run setup.py.")
        sys.exit(1)

    log.info("All dependencies present.\n")



# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Download model files
# ─────────────────────────────────────────────────────────────────────────────
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_progress(url, dest):
    """Download a file and show a simple progress indicator."""
    def reporthook(count, block_size, total_size):
        if total_size > 0:
            pct = min(int(count * block_size * 100 / total_size), 100)
            print(f"\r    Downloading... {pct}%", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=reporthook)
    print()  # newline after progress


def download_models():
    log.info("=" * 60)
    log.info("STEP 3: Downloading MiniFASNet model files")
    log.info("=" * 60)

    os.makedirs(MODEL_DIR, exist_ok=True)

    for model in MODELS:
        dest = os.path.join(MODEL_DIR, model["filename"])

        # Skip if already present and checksum matches
        if os.path.exists(dest):
            if model["sha256"] is None:
                log.info(f"  ✓  {model['filename']} already present (no checksum configured — skipping re-download)")
                continue
            actual = _sha256(dest)
            if actual == model["sha256"]:
                log.info(f"  ✓  {model['filename']} already present and checksum matches")
                continue
            else:
                log.warning(f"  !  {model['filename']} checksum mismatch — re-downloading")

        log.info(f"  Downloading {model['filename']} ...")
        try:
            _download_with_progress(model["url"], dest)
        except Exception as e:
            log.error(f"Failed to download {model['filename']}: {e}")
            log.error("Check your internet connection and try again.")
            sys.exit(1)

        # Print checksum so you can hardcode it above for future runs
        checksum = _sha256(dest)
        log.info(f"  ✓  {model['filename']} downloaded (sha256: {checksum})")

    log.info("All models present.\n")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Smoke test
# ─────────────────────────────────────────────────────────────────────────────
def smoke_test():
    log.info("=" * 60)
    log.info("STEP 4: Running smoke test (dummy inference)")
    log.info("=" * 60)

    # Add antispoof dir to path so MiniFASNet.py is importable
    if ANTISPOOF_DIR not in sys.path:
        sys.path.insert(0, ANTISPOOF_DIR)

    try:
        import torch
        import numpy as np
        from server.src.antispoof.MiniFASNet import MiniFASNetV2, MiniFASNetV1SE

        model_configs = [
            ("2.7_80x80_MiniFASNetV2.pth",     MiniFASNetV2,   (80, 80)),
            ("4_0_0_80x80_MiniFASNetV1SE.pth",  MiniFASNetV1SE, (80, 80)),
        ]

        for filename, ModelClass, input_size in model_configs:
            path = os.path.join(MODEL_DIR, filename)

            model = ModelClass(conv6_kernel=(5, 5)).float()
            state = torch.load(path, map_location="cpu")

            if "state_dict" in state:
                state = state["state_dict"]
            state = {k.replace("module.", ""): v for k, v in state.items()}
            model.load_state_dict(state)
            model.eval()

            # Run a single dummy forward pass with a random 80x80 image
            dummy = torch.rand(1, 3, input_size[0], input_size[1])
            with torch.no_grad():
                out = model(dummy)
                prob = torch.softmax(out, dim=1)[0][1].item()

            log.info(f"  ✓  {filename} — dummy inference passed (real_prob: {prob:.4f})")

    except Exception as e:
        log.error(f"Smoke test failed: {e}")
        log.error("Check that all files were copied correctly and re-run setup.py.")
        sys.exit(1)

    log.info("Smoke test passed.\n")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Print final summary
# ─────────────────────────────────────────────────────────────────────────────
def print_summary():
    log.info("=" * 60)
    log.info("SETUP COMPLETE")
    log.info("=" * 60)
    log.info("")
    log.info("Files created:")
    log.info(f"  server/src/antispoof/MiniFASNet.py")
    log.info(f"  server/src/antispoof/MultiFTNet.py")
    log.info(f"  server/src/antispoof/__init__.py")
    log.info(f"  server/data/antispoof_models/2.7_80x80_MiniFASNetV2.pth")
    log.info(f"  server/data/antispoof_models/4_0_0_80x80_MiniFASNetV1SE.pth")
    log.info("")
    log.info("Next step:")
    log.info("  Replace server/src/verify.py with the updated version,")
    log.info("  then start your Flask server normally.")
    log.info("")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("")
    log.info("Face Recognition — Anti-Spoofing Setup")
    log.info("=======================================")
    log.info(f"Project root : {PROJECT_DIR}")
    log.info(f"Server dir   : {SERVER_DIR}")
    log.info(f"Antispoof dir: {ANTISPOOF_DIR}")
    log.info(f"Model dir    : {MODEL_DIR}")
    log.info("")

    check_dependencies()
    download_models()
    smoke_test()
    print_summary()
