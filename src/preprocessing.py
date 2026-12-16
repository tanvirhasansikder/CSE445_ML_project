"""Tabular preprocessing (same steps as the original Colab notebook).

1. Drop Student_ID, split off Addicted_Score as the target
2. 70 / 10 / 20 train / val / test split (random_state=42)
3. Binary-encode Gender and Affects_Academic_Performance
4. Ordinal-encode Academic_Level and Relationship_Status
5. Target-encode Country using train-set means (unseen -> global train mean)
6. One-hot encode Most_Used_Platform (columns taken from the train set)
7. Save everything as float32 arrays in data/processed/sma10_processed.npz
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

ACADEMIC_MAPPING = {"High School": 0, "Undergraduate": 1, "Graduate": 2}
RELATIONSHIP_MAPPING = {"Single": 0, "In Relationship": 1, "Complicated": 2}


def load_raw(path=config.RAW_CSV):
    return pd.read_csv(path)


def split_raw(df):
    """Return the raw (unencoded) train/val/test split used everywhere."""
    y = df[config.TARGET].copy()
    X = df.drop(columns=[config.TARGET, config.ID_COL])
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=config.VAL_SIZE, random_state=config.SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def encode_splits(X_train, X_val, X_test, y_train):
    X_train, X_val, X_test = X_train.copy(), X_val.copy(), X_test.copy()
    splits = (X_train, X_val, X_test)

    # Binary encode
    for X in splits:
        X["Gender"] = (X["Gender"] == "Male").astype(int)
        X["Affects_Academic_Performance"] = (X["Affects_Academic_Performance"] == "Yes").astype(int)

    # Ordinal encode
    for X in splits:
        X["Academic_Level"] = X["Academic_Level"].map(ACADEMIC_MAPPING)
        X["Relationship_Status"] = X["Relationship_Status"].map(RELATIONSHIP_MAPPING)

    # Target encode Country (train-only statistics)
    tmp = X_train.copy()
    tmp["target"] = y_train.values
    country_target_means = tmp.groupby("Country")["target"].mean()
    global_mean = y_train.mean()
    for X in splits:
        X["Country"] = X["Country"].map(country_target_means).fillna(global_mean)

    # One-hot encode platform, aligned to the train columns
    train_d = pd.get_dummies(X_train["Most_Used_Platform"], prefix="Platform")
    val_d = pd.get_dummies(X_val["Most_Used_Platform"], prefix="Platform")
    test_d = pd.get_dummies(X_test["Most_Used_Platform"], prefix="Platform")
    all_platform_cols = sorted(train_d.columns.tolist())
    for d in (val_d, test_d):
        for col in all_platform_cols:
            if col not in d.columns:
                d[col] = 0
    val_d, test_d = val_d[all_platform_cols], test_d[all_platform_cols]

    X_train = pd.concat([X_train.drop(columns=["Most_Used_Platform"]), train_d], axis=1)
    X_val = pd.concat([X_val.drop(columns=["Most_Used_Platform"]), val_d], axis=1)
    X_test = pd.concat([X_test.drop(columns=["Most_Used_Platform"]), test_d], axis=1)
    return X_train, X_val, X_test


def build_processed(save=True):
    """Run the full preprocessing pipeline and (optionally) save the .npz."""
    df = load_raw()
    print(f"Loaded: {df.shape}")
    X_train, X_val, X_test, y_train, y_val, y_test = split_raw(df)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    X_train, X_val, X_test = encode_splits(X_train, X_val, X_test, y_train)
    feature_names = X_train.columns.tolist()

    arrays = dict(
        X_train=X_train.values.astype(np.float32),
        X_val=X_val.values.astype(np.float32),
        X_test=X_test.values.astype(np.float32),
        y_train=y_train.values.astype(np.float32),
        y_val=y_val.values.astype(np.float32),
        y_test=y_test.values.astype(np.float32),
        feature_names=np.array(feature_names),
    )
    print(f"X_train: {arrays['X_train'].shape} | Features: {len(feature_names)}")
    print(f"{config.TARGET} range: {df[config.TARGET].min()} - {df[config.TARGET].max()}")

    if save:
        config.ensure_dirs()
        np.savez(config.PROCESSED_NPZ, **arrays)
        print(f"Saved -> {config.PROCESSED_NPZ.relative_to(config.ROOT)}")
    return arrays


def load_processed():
    """Load the processed arrays, building them first if the .npz is missing."""
    if not config.PROCESSED_NPZ.exists():
        print("Processed data not found, running preprocessing first...")
        return build_processed(save=True)
    data = np.load(config.PROCESSED_NPZ)
    return {k: data[k] for k in data.files}
