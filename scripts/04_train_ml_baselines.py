"""Step 4: traditional ML regressors (base + tuned) and ensembles.

Decision Tree, SVM, Linear/Ridge, Random Forest, Gradient Boosting, AdaBoost,
Voting, Stacking and Blending, all on the same split as StablePFN.

Outputs:
  outputs/results/traditional_ml_comparison.csv
  outputs/results/tuning_improvement.csv
  outputs/figures/ml_r2_comparison.png, ml_tuning_improvement.png
  outputs/predictions/<model>.npz
"""
import _bootstrap  # noqa: F401

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor,
                              RandomForestRegressor, VotingRegressor)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src import config
from src.models.ensembles import BlendingRegressor, StackingRegressor
from src.preprocessing import load_processed
from src.utils import (print_regression, regression_metrics, save_figure,
                       save_predictions, save_table,
                       use_non_interactive_backend)

SEED = config.SEED

# name -> (base estimator, search class, search space, extra search kwargs)
TUNED_MODELS = {
    "Decision Tree": (
        DecisionTreeRegressor(random_state=SEED), GridSearchCV,
        {"max_depth": [5, 10, 15, 20, 30, None],
         "min_samples_split": [2, 5, 10, 20],
         "min_samples_leaf": [1, 2, 4, 8],
         "splitter": ["best", "random"]}, {}),
    "SVM": (
        SVR(kernel="rbf"), RandomizedSearchCV,
        {"kernel": ["linear", "rbf", "poly"],
         "C": [0.1, 1, 10, 100],
         "epsilon": [0.01, 0.1, 0.2],
         "gamma": ["scale", "auto", 0.001, 0.01, 0.1]},
        {"n_iter": 20, "random_state": SEED}),
    "Linear Regression": (
        LinearRegression(), GridSearchCV,
        {"alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000]}, {}),   # tuned version is Ridge
    "Random Forest": (
        RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1), GridSearchCV,
        {"n_estimators": [50, 100, 200],
         "max_depth": [10, 20, 30, None],
         "min_samples_split": [2, 5, 10],
         "min_samples_leaf": [1, 2, 4],
         "max_features": ["sqrt", "log2"]}, {}),
    "Gradient Boosting": (
        GradientBoostingRegressor(n_estimators=100, random_state=SEED), GridSearchCV,
        {"n_estimators": [50, 100, 200],
         "learning_rate": [0.01, 0.05, 0.1],
         "max_depth": [3, 5, 7],
         "min_samples_split": [2, 5],
         "min_samples_leaf": [1, 2]}, {}),
    "AdaBoost": (
        AdaBoostRegressor(n_estimators=100, random_state=SEED), GridSearchCV,
        {"n_estimators": [50, 100, 200],
         "learning_rate": [0.001, 0.01, 0.1, 1.0],
         "loss": ["linear", "square", "exponential"]}, {}),
}

# estimator searched over in the tuned run (differs from the base one only for Linear -> Ridge)
SEARCH_ESTIMATORS = {
    "Decision Tree": lambda: DecisionTreeRegressor(random_state=SEED),
    "SVM": lambda: SVR(),
    "Linear Regression": lambda: Ridge(),
    "Random Forest": lambda: RandomForestRegressor(random_state=SEED, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=SEED),
    "AdaBoost": lambda: AdaBoostRegressor(random_state=SEED),
}


def slug(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")


def main():
    use_non_interactive_backend()
    data = load_processed()
    X_train, X_test = data["X_train"].astype(np.float32), data["X_test"].astype(np.float32)
    y_train, y_test = data["y_train"].astype(np.float32), data["y_test"].astype(np.float32)
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}\n")

    results = {}

    # ---- base + tuned single models ----
    for name, (base, search_cls, space, extra) in TUNED_MODELS.items():
        print("\n" + "=" * 80)
        print(f"TRAINING {name.upper()}")
        print("=" * 80)

        base.fit(X_train, y_train)
        pred = base.predict(X_test)
        results[f"{name} (Base)"] = regression_metrics(y_test, pred)
        print_regression(f"{name} (Base)", results[f"{name} (Base)"])
        save_predictions(slug(f"{name} base"), pred, y_test)

        print(f"\nTuning {name} with {search_cls.__name__}...")
        search = search_cls(SEARCH_ESTIMATORS[name](), space, cv=5, scoring="r2",
                            n_jobs=-1, verbose=0, **extra)
        search.fit(X_train, y_train)
        pred = search.best_estimator_.predict(X_test)
        results[f"{name} (Tuned)"] = regression_metrics(y_test, pred)
        print(f"Best Parameters: {search.best_params_}")
        print(f"Best CV Score: {search.best_score_:.4f}")
        print_regression(f"{name} (Tuned)", results[f"{name} (Tuned)"])
        save_predictions(slug(f"{name} tuned"), pred, y_test)

    # ---- ensembles ----
    def base_trio():
        return [("dt", DecisionTreeRegressor(max_depth=15, random_state=SEED)),
                ("rf", RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)),
                ("gb", GradientBoostingRegressor(n_estimators=100, random_state=SEED))]

    ensembles = {
        "Voting Ensemble": VotingRegressor(estimators=[
            ("rf", RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)),
            ("gb", GradientBoostingRegressor(n_estimators=100, random_state=SEED)),
            ("lr", LinearRegression())]),
        "Stacking": StackingRegressor(base_models=base_trio(), meta_model=LinearRegression()),
        "Blending": BlendingRegressor(base_models=base_trio(), meta_model=Ridge(alpha=1.0),
                                      validation_split=0.2),
    }
    for name, model in ensembles.items():
        print("\n" + "=" * 80)
        print(f"TRAINING {name.upper()}")
        print("=" * 80)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = regression_metrics(y_test, pred)
        print_regression(name, results[name])
        save_predictions(slug(name), pred, y_test)

    # ---- comparison table ----
    print("\n" + "=" * 80)
    print("TRADITIONAL ML MODELS - COMPARISON TABLE")
    print("=" * 80)
    ml_comparison_df = pd.DataFrame(results).T[["R2", "RMSE", "MAE", "MSE"]].round(4)
    ml_comparison_df = ml_comparison_df.sort_values("R2", ascending=False)
    print(ml_comparison_df)
    save_table(ml_comparison_df, "traditional_ml_comparison.csv")

    fig = plt.figure(figsize=(14, 6))
    plt.barh(ml_comparison_df.index, ml_comparison_df["R2"], color="steelblue")
    plt.xlabel("R² Score", fontsize=12)
    plt.title("Traditional ML Models - R² Score Comparison", fontsize=14, fontweight="bold")
    plt.xlim([ml_comparison_df["R2"].min() - 0.05, 1.0])
    for i, v in enumerate(ml_comparison_df["R2"]):
        plt.text(v + 0.01, i, f"{v:.4f}", va="center")
    plt.tight_layout()
    save_figure(fig, "ml_r2_comparison.png")

    # ---- base vs tuned improvement ----
    print("\n" + "=" * 80)
    print("HYPERPARAMETER TUNING IMPROVEMENT ANALYSIS")
    print("=" * 80)
    improvements = {}
    for name in TUNED_MODELS:
        b, t = results[f"{name} (Base)"]["R2"], results[f"{name} (Tuned)"]["R2"]
        improvements[name] = ((t - b) / abs(b) * 100) if b != 0 else 0
    improvement_df = (pd.DataFrame(list(improvements.items()), columns=["Model", "Improvement %"])
                      .sort_values("Improvement %", ascending=False))
    print("\n", improvement_df.to_string(index=False))
    save_table(improvement_df, "tuning_improvement.csv", index=False)

    fig = plt.figure(figsize=(12, 5))
    colors = ["green" if x > 0 else "red" for x in improvement_df["Improvement %"]]
    plt.barh(improvement_df["Model"], improvement_df["Improvement %"], color=colors)
    plt.xlabel("Improvement in R² Score (%)", fontsize=12)
    plt.title("Improvement from Hyperparameter Tuning", fontsize=14, fontweight="bold")
    plt.axvline(x=0, color="black", linestyle="-", linewidth=0.8)
    for i, v in enumerate(improvement_df["Improvement %"]):
        plt.text(v + (0.5 if v > 0 else -0.5), i, f"{v:.2f}%", va="center", ha="left" if v > 0 else "right")
    plt.tight_layout()
    save_figure(fig, "ml_tuning_improvement.png")


if __name__ == "__main__":
    main()
