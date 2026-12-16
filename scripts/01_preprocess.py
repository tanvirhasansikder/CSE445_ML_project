"""Step 1: encode the raw CSV and save train/val/test arrays.

Output: data/processed/sma10_processed.npz
"""
import _bootstrap  # noqa: F401

from src.preprocessing import build_processed

if __name__ == "__main__":
    build_processed(save=True)
