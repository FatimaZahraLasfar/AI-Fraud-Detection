import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from sklearn.neighbors import NearestNeighbors


# =========================
# TRAIN RANDOM FOREST
# =========================
def train_random_forest(
    X_train,
    y_train,
    n_estimators=200,
    max_depth=None,
    class_weight="balanced",
    random_state=42
):

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("\nRandom Forest entraîné")

    return model


# =========================
# EVALUATION
# =========================
def evaluate_rf(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n======================")
    print("RANDOM FOREST RESULTS")
    print("======================")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nROC-AUC:", roc_auc_score(y_test, y_proba))

    return y_proba


# =========================
# PROXIMITY FEATURES (IDEA FRAUDE)
# =========================
def compute_proximity_features(X_train, X_test, n_neighbors=5):
    """
    Ajoute des features basées sur la similarité (fraude detection trick)
    """

    nn = NearestNeighbors(n_neighbors=n_neighbors)
    nn.fit(X_train)

    distances_train, _ = nn.kneighbors(X_train)
    distances_test, _ = nn.kneighbors(X_test)

    # Features statistiques sur distances
    X_train_prox = pd.DataFrame({
        "prox_mean": distances_train.mean(axis=1),
        "prox_min": distances_train.min(axis=1),
        "prox_max": distances_train.max(axis=1)
    })

    X_test_prox = pd.DataFrame({
        "prox_mean": distances_test.mean(axis=1),
        "prox_min": distances_test.min(axis=1),
        "prox_max": distances_test.max(axis=1)
    })

    print("\nProximity features créées")

    return X_train_prox, X_test_prox


# =========================
# COMBINED MODEL INPUT
# =========================
def build_proximity_dataset(X_train, X_test):

    X_train_prox, X_test_prox = compute_proximity_features(X_train, X_test)

    X_train_final = np.hstack([X_train, X_train_prox.values])
    X_test_final = np.hstack([X_test, X_test_prox.values])

    print("\nDataset enrichi avec proximity features")

    return X_train_final, X_test_final


# =========================
# FEATURE IMPORTANCE
# =========================
def show_feature_importance(model, feature_names=None):

    importances = model.feature_importances_

    if feature_names is None:
        feature_names = [f"f{i}" for i in range(len(importances))]

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    print("\nTop Features:")
    print(df.head(10))

    return df