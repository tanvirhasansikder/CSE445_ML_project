"""Step 6: binary classification (Addicted_Score >= 6) with SMOTE-augmented training data.

Output: outputs/results/models_smote_augmented_results.csv
"""
import _bootstrap  # noqa: F401

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.preprocessing import load_processed
from src.utils import save_table

SEED = config.SEED


def main():
    data = load_processed()
    X_train_np, X_test_np = data["X_train"], data["X_test"]
    y_train_binary = (data["y_train"] >= config.ADDICTED_THRESHOLD).astype(int)
    y_test_binary = (data["y_test"] >= config.ADDICTED_THRESHOLD).astype(int)

    print("=" * 80)
    print("DATA AUGMENTATION: SMOTE ON TRAINING DATA")
    print("=" * 80)
    print("\nOriginal training set class distribution:")
    print(f"  Not Addicted (0): {(y_train_binary == 0).sum()}")
    print(f"  Addicted (1):     {(y_train_binary == 1).sum()}")

    X_aug, y_aug = SMOTE(random_state=SEED).fit_resample(X_train_np, y_train_binary)
    print("\nAfter SMOTE augmentation:")
    print(f"  Not Addicted (0): {(y_aug == 0).sum()}")
    print(f"  Addicted (1):     {(y_aug == 1).sum()}")

    scaler = StandardScaler()
    X_aug_scaled = scaler.fit_transform(X_aug)
    X_test_scaled = scaler.transform(X_test_np)

    # (name, model, uses scaled features?)
    models = [
        ("Decision Tree (SMOTE)", DecisionTreeClassifier(random_state=SEED), False),
        ("SVM (SMOTE)", SVC(kernel="rbf", random_state=SEED), True),
        ("Logistic Regression (SMOTE)", LogisticRegression(random_state=SEED, max_iter=200), True),
        ("Random Forest (SMOTE)", RandomForestClassifier(n_estimators=100, random_state=SEED), False),
        ("Gradient Boosting (SMOTE)", GradientBoostingClassifier(random_state=SEED), False),
        ("AdaBoost (SMOTE)", AdaBoostClassifier(random_state=SEED), False),
        ("Voting Ensemble (SMOTE)", VotingClassifier(estimators=[
            ("dt", DecisionTreeClassifier(random_state=SEED)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=SEED)),
            ("gb", GradientBoostingClassifier(random_state=SEED)),
        ]), False),
    ]

    print("\nRetraining all models on SMOTE-augmented data...\n")
    rows = []
    for name, model, scaled in models:
        Xtr, Xte = (X_aug_scaled, X_test_scaled) if scaled else (X_aug, X_test_np)
        model.fit(Xtr, y_aug)
        pred = model.predict(Xte)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test_binary, pred),
            "Precision": precision_score(y_test_binary, pred, zero_division=0),
            "Recall": recall_score(y_test_binary, pred, zero_division=0),
            "F1": f1_score(y_test_binary, pred, zero_division=0),
        })

    aug_df = pd.DataFrame(rows).set_index("Model").round(4).sort_values("F1", ascending=False)
    print("=" * 80)
    print("MODELS TRAINED ON SMOTE-AUGMENTED DATA")
    print("=" * 80)
    print(aug_df.to_string())
    save_table(aug_df, "models_smote_augmented_results.csv")


if __name__ == "__main__":
    main()
