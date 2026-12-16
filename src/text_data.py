"""Turn each student row into a sentence for the NLP / LLM experiments."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

LABEL2ID = {"Low": 0, "Medium": 1, "High": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def row_to_text(row):
    return (
        f"A {row['Age']}-year-old {row['Gender'].lower()} student, "
        f"academic level {row['Academic_Level']}, from {row['Country']}, "
        f"spends {row['Avg_Daily_Usage_Hours']} hours per day on social media, "
        f"mainly using {row['Most_Used_Platform']}. "
        f"Sleep duration is {row['Sleep_Hours_Per_Night']} hours per night, "
        f"mental health score is {row['Mental_Health_Score']}/10, "
        f"and relationship status is {row['Relationship_Status']}. "
        f"They report {row['Conflicts_Over_Social_Media']} conflicts over social media use, "
        f"and their academic performance is "
        f"{'negatively affected' if row['Affects_Academic_Performance'] == 'Yes' else 'not affected'} by it."
    )


def build_text_splits(save=True):
    """Return (df_nlp, train_df, val_df, test_df) with a 70/10/20 stratified split."""
    df_nlp = pd.read_csv(config.RAW_CSV)
    df_nlp["text"] = df_nlp.apply(row_to_text, axis=1)

    # Label scheme agreed with the group: Low 1-4, Medium 5-6, High 7-9
    df_nlp["label"] = pd.cut(df_nlp[config.TARGET], bins=[0, 4, 6, 9], labels=["Low", "Medium", "High"])
    df_nlp["label_id"] = df_nlp["label"].map(LABEL2ID).astype(int)
    print(df_nlp["label"].value_counts())

    temp_df, test_df = train_test_split(df_nlp, test_size=config.TEST_SIZE,
                                        random_state=config.SEED, stratify=df_nlp["label"])
    train_df, val_df = train_test_split(temp_df, test_size=config.VAL_SIZE,
                                        random_state=config.SEED, stratify=temp_df["label"])
    print(f"\nTrain: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    if save:
        config.ensure_dirs()
        train_df.to_csv(config.TEXT_SPLIT_DIR / "sma_text_train.csv", index=False)
        val_df.to_csv(config.TEXT_SPLIT_DIR / "sma_text_val.csv", index=False)
        test_df.to_csv(config.TEXT_SPLIT_DIR / "sma_text_test.csv", index=False)
        print(f"✓ Saved text splits to {config.TEXT_SPLIT_DIR.relative_to(config.ROOT)}")
    return df_nlp, train_df, val_df, test_df
