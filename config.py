# config.py

import torch
import os

# ============================================================
# --- Urządzenie ---
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# --- Dane ---
# ============================================================
ROOT_DIR = "/home/tobi/PracaDyplomowa/data"

ROOT_GEN = os.path.join(ROOT_DIR, "word_bezier_generator")
ROOT_REAL = os.path.join(ROOT_DIR, "word_bezier_dataset")

# ============================================================
# --- Parametry modelu i treningu ---
# ============================================================
BATCH_SIZE = 32
MAX_POINTS = 800
MAX_LETTER_SEQ_LEN = 30

POINTS_PER_CURVE = 4
NUM_CURVES = MAX_POINTS // POINTS_PER_CURVE

NOISE_DIM = 64
EMBED_DIM = 32
EPOCHS = 500

# ============================================================
# --- Optymalizatory ---
# ============================================================
LR_G = 1e-4
LR_D = 2e-4
BETAS = (0.5, 0.999)

# ============================================================
# --- Wartości etykiet ---
# ============================================================
REAL_LABEL = 0.9
FAKE_LABEL = 0.1

# ============================================================
# --- Katalog wyjściowy ---
# ============================================================
OUTPUT_DIR = "outputs"
