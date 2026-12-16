"""Step 9: compare every regression model as a classifier.

Reads the test predictions saved by scripts 02-05 (outputs/predictions/*.npz)
and builds two tables:
  * binary:     Addicted_Score >= 6 -> "Addicted"
  * multiclass: round to the nearest integer score (2-9)

Outputs:
  outputs/results/all_models_classification_metrics.csv
  outputs/results/all_models_multiclass_metrics.csv
  outputs/results/all_models_regression_metrics.csv
"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)

from src import config
from src.utils import binary_metrics, regression_metrics, save_table

DISPLAY_NAMES = {
    "stablepfn": "StablePFN",
    "stablepfn_mb_masked": "StablePFN (MB-masked)",
    "iltm": "iLTM",
    "iltm_no_country": "iLTM (no Country)",
    "iltm_raw_preprocessing": "iLTM (raw preprocessing)",
    "xgboost": "XGBoost",
    "tabsra": "TabSRALinear",
}


def nice_name(stem):
    if stem in DISPLAY_NAMES:
        return DISPLAY_NAMES[stem]
    for suffix, label in (("_base", " (Base)"), ("_tuned", " (Tuned)")):
        if stem.endswith(suffix):
            return _title(stem[: -len(suffix)]) + label
    return _title(stem)


def _title(stem):
    words = stem.replace("_", " ").title()
    return words.replace("Svm", "SVM").replace("Adaboost", "AdaBoost")


def main():
    files = sorted(config.PREDICTIONS_DIR.glob("*.npz"))
    if not files:
        print("No predictions found. Run scripts 02-05 first.")
        return

    reg_rows, bin_rows, multi_rows = [], [], []
    for f in files:
        d = np.load(f)
        y_pred, y_true = d["y_pred"], d["y_true"]
        name = nice_name(f.stem)

        reg_rows.append({"Model": name, **regression_metrics(y_true, y_pred)})
        bin_rows.append({"Model": name, **binary_metrics(y_true, y_pred)})

        yp = np.clip(np.round(y_pred), 2, 9).astype(int)
        yt = np.clip(np.round(y_true), 2, 9).astype(int)
        multi_rows.append({
            "Model": name,
            "Exact-Match Accuracy": accuracy_score(yt, yp),
            "Precision (macro)": precision_score(yt, yp, average="macro", zero_division=0),
            "Recall (macro)": recall_score(yt, yp, average="macro", zero_division=0),
            "F1 (macro)": f1_score(yt, yp, average="macro", zero_division=0),
            "Within ±1 point": np.mean(np.abs(yp - yt) <= 1),
        })

    reg_df = pd.DataFrame(reg_rows).set_index("Model").round(4).sort_values("R2", ascending=False)
    bin_df = pd.DataFrame(bin_rows).set_index("Model").round(4).sort_values("F1", ascending=False)
    multi_df = pd.DataFrame(multi_rows).set_index("Model").round(4).sort_values("F1 (macro)", ascending=False)

    print("=" * 80)
    print("REGRESSION METRICS FOR ALL MODELS")
    print("=" * 80)
    print(reg_df.to_string())
    save_table(reg_df, "all_models_regression_metrics.csv")

    print("\n" + "=" * 80)
    print(f"CLASSIFICATION METRICS FOR ALL MODELS  (Addicted_Score >= {config.ADDICTED_THRESHOLD} = 'Addicted')")
    print("=" * 80)
    print(bin_df.to_string())
    save_table(bin_df, "all_models_classification_metrics.csv")

    print("\n" + "=" * 80)
    print("MULTICLASS METRICS (rounded score 2-9)")
    print("=" * 80)
    print(multi_df.to_string())
    save_table(multi_df, "all_models_multiclass_metrics.csv")

    # Test-set class distribution + a detailed report for tuned Random Forest
    y_test = np.load(files[0])["y_true"]
    print("\nTest-set score distribution:")
    print(pd.Series(y_test).value_counts().sort_index())
    rf = config.PREDICTIONS_DIR / "random_forest_tuned.npz"
    if rf.exists():
        d = np.load(rf)
        print("\nRandom Forest (Tuned) -- per-score classification report:")
        print(classification_report(np.clip(np.round(d["y_true"]), 2, 9).astype(int),
                                    np.clip(np.round(d["y_pred"]), 2, 9).astype(int), zero_division=0))


if __name__ == "__main__":
    main()
