import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN


def check_class_distribution(y):
    """
    Affiche la distribution des classes.
    """

    counts = y.value_counts()

    print("\nDistribution des classes :")
    print(counts)
    print("\nRatio :")
    print(counts / len(y))

    return counts


# =========================
# 1. Oversampling (SMOTE)
# =========================
def apply_smote(X, y, random_state=42):

    smote = SMOTE(random_state=random_state)

    X_res, y_res = smote.fit_resample(X, y)

    print("\nSMOTE appliqué")
    print("Nouvelle distribution :")
    print(pd.Series(y_res).value_counts())

    return X_res, y_res


# =========================
# 2. ADASYN (alternative SMOTE)
# =========================
def apply_adasyn(X, y, random_state=42):

    adasyn = ADASYN(random_state=random_state)

    X_res, y_res = adasyn.fit_resample(X, y)

    print("\nADASYN appliqué")
    print("Nouvelle distribution :")
    print(pd.Series(y_res).value_counts())

    return X_res, y_res


# =========================
# 3. Undersampling
# =========================
def apply_undersampling(X, y, random_state=42):

    rus = RandomUnderSampler(random_state=random_state)

    X_res, y_res = rus.fit_resample(X, y)

    print("\nRandom Undersampling appliqué")
    print("Nouvelle distribution :")
    print(pd.Series(y_res).value_counts())

    return X_res, y_res


# =========================
# 4. Hybrid (SMOTE + Tomek/ENN)
# =========================
def apply_smote_enn(X, y, random_state=42):

    smote_enn = SMOTEENN(random_state=random_state)

    X_res, y_res = smote_enn.fit_resample(X, y)

    print("\nSMOTE + ENN appliqué")
    print("Nouvelle distribution :")
    print(pd.Series(y_res).value_counts())

    return X_res, y_res


# =========================
# 5. Class weights helper
# =========================
def compute_class_weights(y):

    classes = np.unique(y)

    weights = {}

    total = len(y)

    for c in classes:
        weights[c] = total / (len(classes) * np.sum(y == c))

    print("\nClass weights calculés :")
    print(weights)

    return weights


# =========================
# PIPELINE GLOBAL
# =========================
def imbalance_pipeline(
    X,
    y,
    method="smote"
):

    check_class_distribution(y)

    if method == "smote":
        return apply_smote(X, y)

    elif method == "adasyn":
        return apply_adasyn(X, y)

    elif method == "under":
        return apply_undersampling(X, y)

    elif method == "smoteenn":
        return apply_smote_enn(X, y)

    elif method == "none":
        print("\nAucune technique appliquée")
        return X, y

    else:
        raise ValueError("Méthode non supportée")