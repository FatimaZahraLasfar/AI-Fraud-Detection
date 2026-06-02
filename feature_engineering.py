import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_classif


def correlation_matrix(df):

    plt.figure(figsize=(14, 10))

    corr_matrix = df.corr()

    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0
    )

    plt.title("Correlation Matrix")

    plt.tight_layout()

    plt.show()

    return corr_matrix


def high_correlation_features(
        df,
        threshold=0.90
):

    corr_matrix = df.corr().abs()

    upper = corr_matrix.where(
        np.triu(
            np.ones(corr_matrix.shape),
            k=1
        ).astype(bool)
    )

    correlated_features = [
        column
        for column in upper.columns
        if any(upper[column] > threshold)
    ]

    return correlated_features


def calculate_vif(X):

    vif_df = pd.DataFrame()

    vif_df["Feature"] = X.columns

    vif_df["VIF"] = [

        variance_inflation_factor(
            X.values,
            i
        )

        for i in range(X.shape[1])

    ]

    vif_df = vif_df.sort_values(
        by="VIF",
        ascending=False
    )

    return vif_df


def remove_high_vif_features(
        X,
        threshold=10
):

    X_copy = X.copy()

    while True:

        vif_df = calculate_vif(X_copy)

        max_vif = vif_df["VIF"].max()

        if max_vif < threshold:
            break

        feature_to_remove = (
            vif_df.iloc[0]["Feature"]
        )

        print(
            f"Suppression : {feature_to_remove}"
        )

        X_copy = X_copy.drop(
            columns=[feature_to_remove]
        )

    return X_copy


def create_features(df):

    df_new = df.copy()

    if "Amount" in df_new.columns:

        df_new["Amount_Log"] = np.log1p(
            df_new["Amount"]
        )

        df_new["Amount_Squared"] = (
            df_new["Amount"] ** 2
        )

    if "Time" in df_new.columns:

        df_new["Time_Hour"] = (
            df_new["Time"] / 3600
        )

    return df_new


def select_best_features(
        X,
        y,
        k=15
):

    selector = SelectKBest(
        score_func=mutual_info_classif,
        k=k
    )

    selector.fit(X, y)

    selected_columns = (
        X.columns[
            selector.get_support()
        ]
    )

    return selected_columns


def plot_feature_scores(
        X,
        y,
        k=15
):

    selector = SelectKBest(
        mutual_info_classif,
        k=k
    )

    selector.fit(X, y)

    scores = pd.DataFrame({

        "Feature": X.columns,
        "Score": selector.scores_

    })

    scores = scores.sort_values(
        by="Score",
        ascending=False
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=scores.head(k),
        x="Score",
        y="Feature"
    )

    plt.title(
        f"Top {k} Features"
    )

    plt.tight_layout()

    plt.show()

    return scores