"""Small helpers shared by the scripts: seeding, metrics, saving outputs."""
import random

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)

from src import config


def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"R2": r2_score(y_true, y_pred), "RMSE": float(np.sqrt(mse)),
            "MAE": mean_absolute_error(y_true, y_pred), "MSE": mse}


def print_regression(name, m):
    print(f"\n{name}:")
    print(f"  R² Score: {m['R2']:.4f}")
    print(f"  RMSE: {m['RMSE']:.4f}")
    print(f"  MAE: {m['MAE']:.4f}")
    print(f"  MSE: {m['MSE']:.4f}")


def binary_metrics(y_true, y_pred, threshold=config.ADDICTED_THRESHOLD):
    t = (np.asarray(y_true) >= threshold).astype(int)
    p = (np.asarray(y_pred) >= threshold).astype(int)
    return {"Accuracy": accuracy_score(t, p),
            "Precision": precision_score(t, p, zero_division=0),
            "Recall": recall_score(t, p, zero_division=0),
            "F1": f1_score(t, p, zero_division=0)}


def save_predictions(name, y_pred, y_true):
    """Save test predictions so scripts/09_evaluate_all_models.py can compare every model."""
    config.ensure_dirs()
    np.savez(config.PREDICTIONS_DIR / f"{name}.npz",
             y_pred=np.asarray(y_pred, dtype=np.float32).ravel(),
             y_true=np.asarray(y_true, dtype=np.float32).ravel())


def save_table(df: pd.DataFrame, filename, **kwargs):
    config.ensure_dirs()
    path = config.RESULTS_DIR / filename
    df.to_csv(path, **kwargs)
    print(f"✓ Saved: {path.relative_to(config.ROOT)}")
    return path


def save_figure(fig, filename, show=False):
    """Save a matplotlib figure to outputs/figures (and show it if requested)."""
    import matplotlib.pyplot as plt
    config.ensure_dirs()
    path = config.FIGURES_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"✓ Saved figure: {path.relative_to(config.ROOT)}")
    if show:
        plt.show()
    plt.close(fig)
    return path


def use_non_interactive_backend():
    """Scripts save plots to files; use a backend that works without a display."""
    matplotlib.use("Agg")
