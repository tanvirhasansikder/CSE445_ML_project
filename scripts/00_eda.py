"""Step 0: exploratory data analysis (same plots as Dataset_Plotting_Preprocessing.ipynb).

Figures are saved to outputs/figures/eda_*.png.
"""
import _bootstrap  # noqa: F401

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src import config
from src.utils import save_figure, use_non_interactive_backend


def plot(filename, title, xlabel, ylabel, draw, figsize=(8, 5), rotate=False):
    fig = plt.figure(figsize=figsize)
    draw()
    plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
    if rotate:
        plt.xticks(rotation=45)
    save_figure(fig, filename)


def main():
    use_non_interactive_backend()
    df = pd.read_csv(config.RAW_CSV)
    print(df.head())
    print("\nShape:", df.shape)
    df.info()
    print(df.describe())

    print("\nDuplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates()
    print("Missing values:\n", df.isnull().sum())

    x, y = "Avg_Daily_Usage_Hours", "Addicted_Score"
    plot("eda_scatter_usage_vs_score.png", "Average Daily Usage Hours vs Addicted Score",
         "Average Daily Usage Hours", "Addicted Score", lambda: sns.scatterplot(data=df, x=x, y=y))
    plot("eda_scatter_usage_vs_score_by_gender.png", "Average Daily Usage Hours vs Addicted Score by Gender",
         "Average Daily Usage Hours", "Addicted Score", lambda: sns.scatterplot(data=df, x=x, y=y, hue="Gender"))
    plot("eda_kde_score.png", "Distribution of Addicted Score", "Addicted Score", "Density",
         lambda: sns.kdeplot(data=df, x=y, fill=True))
    plot("eda_kde_score_by_gender.png", "Distribution of Addicted Score by Gender", "Addicted Score", "Density",
         lambda: sns.kdeplot(data=df, x=y, hue="Gender", fill=True))
    plot("eda_hist_usage.png", "Histogram of Average Daily Usage Hours", "Average Daily Usage Hours", "Frequency",
         lambda: sns.histplot(data=df, x=x, bins=15))
    plot("eda_hist_usage_by_gender.png", "Histogram of Average Daily Usage Hours by Gender",
         "Average Daily Usage Hours", "Frequency", lambda: sns.histplot(data=df, x=x, hue="Gender", bins=15))

    numeric_columns = df.select_dtypes(include=["number"]).drop(columns=[config.ID_COL])
    plot("eda_boxplot_numeric.png", "Boxplot of All Numerical Features", "Features", "Values",
         lambda: sns.boxplot(data=numeric_columns), figsize=(12, 6), rotate=True)

    print("\nOutliers (IQR rule):")
    for col in numeric_columns.columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        n = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        print(f"{col}: {n} outliers")

    plot("eda_swarm_score_by_gender.png", "Swarm Plot of Addicted Score by Gender", "Gender", "Addicted Score",
         lambda: sns.swarmplot(data=df, x="Gender", y=y))
    plot("eda_strip_score_by_gender.png", "Strip Plot of Addicted Score by Gender", "Gender", "Addicted Score",
         lambda: sns.stripplot(data=df, x="Gender", y=y, jitter=True))
    plot("eda_violin_score_by_gender.png", "Violin Plot of Addicted Score by Gender", "Gender", "Addicted Score",
         lambda: sns.violinplot(data=df, x="Gender", y=y))

    # Scaling + label-encoding demo (the models use src/preprocessing.py instead)
    scaled_df = pd.DataFrame(StandardScaler().fit_transform(numeric_columns), columns=numeric_columns.columns)
    print("\nStandardized numeric features:\n", scaled_df.head())
    encoded_df = df.copy()
    for col in encoded_df.select_dtypes(exclude="number").columns:
        encoded_df[col] = LabelEncoder().fit_transform(encoded_df[col])
    print("\nLabel-encoded data:\n", encoded_df.head())


if __name__ == "__main__":
    main()
