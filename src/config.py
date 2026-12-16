"""Project-wide paths and constants.

All paths are resolved relative to the repository root, so scripts work no
matter which folder you launch them from (terminal, VS Code "Run" button, ...).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- data ----
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "Students-Social-Media-Addiction-1.csv"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_NPZ = PROCESSED_DIR / "sma10_processed.npz"
TEXT_SPLIT_DIR = PROCESSED_DIR / "text"          # NLP train/val/test CSVs

# ---- outputs (generated, git-ignored) ----
OUTPUT_DIR = ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"               # .pt checkpoints
FIGURES_DIR = OUTPUT_DIR / "figures"             # .png plots
RESULTS_DIR = OUTPUT_DIR / "results"             # .csv tables
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"     # per-model test predictions (.npy)

# ---- experiment settings ----
SEED = 42
TARGET = "Addicted_Score"
ID_COL = "Student_ID"
TEST_SIZE = 0.2      # 20% test
VAL_SIZE = 0.125     # 12.5% of the remaining 80% -> 10% of the full data
ADDICTED_THRESHOLD = 6.0   # Addicted_Score >= 6 counts as "Addicted"


def ensure_dirs():
    for d in (PROCESSED_DIR, TEXT_SPLIT_DIR, MODELS_DIR, FIGURES_DIR,
              RESULTS_DIR, PREDICTIONS_DIR):
        d.mkdir(parents=True, exist_ok=True)
