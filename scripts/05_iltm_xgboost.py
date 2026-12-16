"""Step 5: XGBoost, plain Linear Regression, feature correlations and iLTM.

iLTM is optional: install it with `pip install iltm` (it downloads a
pre-trained checkpoint the first time, so it needs internet). If it is not
installed, the iLTM part is skipped and the rest still runs.

Outputs:
  outputs/results/xgb_iltm_results.csv
  outputs/results/feature_target_correlations.csv
  outputs/predictions/{xgboost,iltm,iltm_no_country,iltm_raw_preprocessing}.npz
"""
import _bootstrap  # noqa: F401

import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression

from src import config
from src.preprocessing import load_processed, load_raw, split_raw
from src.utils import (print_regression, regression_metrics, save_predictions,
                       save_table)


def run_iltm(X_train, y_train, X_test, y_test, feature_names, rows):
    try:
        import torch
        from iltm import iLTMRegressor
    except ImportError:
        print("\n[skip] iLTM is not installed (pip install iltm) -- skipping iLTM runs.")
        return

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # iLTM on our own encoding
    start = time.time()
    reg = iLTMRegressor(checkpoint="xgbrconcat", device=device, clip_predictions=True)
    reg.fit(X_train, y_train)
    print(f"iLTM fit took {time.time() - start:.1f}s")
    pred = reg.predict(X_test)
    m = regression_metrics(y_test, pred)
    print_regression("iLTM", m)
    rows.append({"Model": "iLTM", **m})
    save_predictions("iltm", pred, y_test)

    # iLTM without Country
    ci = feature_names.index("Country")
    reg_nc = iLTMRegressor(checkpoint="xgbrconcat", device=device, clip_predictions=True)
    reg_nc.fit(np.delete(X_train, ci, axis=1), y_train)
    pred_nc = reg_nc.predict(np.delete(X_test, ci, axis=1))
    m_nc = regression_metrics(y_test, pred_nc)
    print(f"R² with Country:    {m['R2']:.4f}")
    print(f"R² without Country: {m_nc['R2']:.4f}")
    rows.append({"Model": "iLTM (no Country)", **m_nc})
    save_predictions("iltm_no_country", pred_nc, y_test)

    # iLTM on the raw columns with its own preprocessing
    X_train_raw, _, X_test_raw, y_train_raw, _, y_test_raw = split_raw(load_raw())
    cat_cols = ["Gender", "Academic_Level", "Relationship_Status", "Country",
                "Most_Used_Platform", "Affects_Academic_Performance"]
    cat_idx = [X_train_raw.columns.get_loc(c) for c in cat_cols]
    reg_raw = iLTMRegressor(checkpoint="xgbrconcat", device=device, cat_features=cat_idx,
                            preprocessing="realmlp_td_s_v0", clip_predictions=True)
    reg_raw.fit(X_train_raw, y_train_raw)
    pred_raw = reg_raw.predict(X_test_raw)
    m_raw = regression_metrics(y_test_raw.values, pred_raw)
    print(f"iLTM R² (our manual preprocessing):  {m['R2']:.4f}")
    print(f"iLTM R² (iLTM's own preprocessing):  {m_raw['R2']:.4f}")
    rows.append({"Model": "iLTM (raw preprocessing)", **m_raw})
    save_predictions("iltm_raw_preprocessing", pred_raw, y_test_raw.values)


def main():
    data = load_processed()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    feature_names = [str(f) for f in data["feature_names"]]
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    rows = []

    # XGBoost
    xgb_reg = xgb.XGBRegressor(n_estimators=300, max_depth=5, random_state=config.SEED)
    xgb_reg.fit(X_train, y_train)
    pred = xgb_reg.predict(X_test)
    m = regression_metrics(y_test, pred)
    print_regression("Plain XGBoost", m)
    rows.append({"Model": "XGBoost", **m})
    save_predictions("xgboost", pred, y_test)

    # Plain linear regression
    lr = LinearRegression().fit(X_train, y_train)
    m_lr = regression_metrics(y_test, lr.predict(X_test))
    print(f"\nLinear Regression R²: {m_lr['R2']:.4f}")
    rows.append({"Model": "Linear Regression", **m_lr})

    # Correlations with the target (train set)
    correlations = {name: np.corrcoef(X_train[:, i], y_train)[0, 1] for i, name in enumerate(feature_names)}
    top_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    print("\nTop 10 features by |correlation| with Addicted_Score (train):")
    for name, corr in top_corr[:10]:
        print(f"{name:35s}: {corr:.4f}")
    save_table(pd.DataFrame(top_corr, columns=["Feature", "Correlation"]),
               "feature_target_correlations.csv", index=False)

    run_iltm(X_train, y_train, X_test, y_test, feature_names, rows)

    df = pd.DataFrame(rows).set_index("Model").round(4)
    print("\n" + df.to_string())
    save_table(df, "xgb_iltm_results.csv")


if __name__ == "__main__":
    main()
