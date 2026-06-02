import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc
)


# =========================
# MODEL TRAINING
# =========================
def train_logistic_elasticnet(
    X_train,
    y_train,
    class_weight=None,
    cv=3
):
    """
    Logistic Regression avec régularisation ElasticNet
    """

    model = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        max_iter=1000,
        class_weight=class_weight
    )

    param_grid = {
        "C": [0.01, 1, 10],
        "l1_ratio": [0.1, 0.5, 0.8]
    }

    grid = GridSearchCV(
        model,
        param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    print("\nMeilleurs paramètres :", grid.best_params_)
    print("Best CV AUC :", grid.best_score_)

    return grid.best_estimator_


# =========================
# EVALUATION
# =========================
def evaluate_model(model, X_test, y_test):
    """
    Évaluation complète du modèle
    """

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n==============================")
    print("CLASSIFICATION REPORT")
    print("==============================")
    print(classification_report(y_test, y_pred))

    print("\n==============================")
    print("CONFUSION MATRIX")
    print("==============================")
    print(confusion_matrix(y_test, y_pred))

    roc_auc = roc_auc_score(y_test, y_proba)

    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)

    print("\nROC-AUC :", roc_auc)
    print("PR-AUC :", pr_auc)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }


# =========================
# THRESHOLD TUNING
# =========================
def find_best_threshold(y_true, y_proba):
    """
    Trouver le meilleur seuil (important en fraude)
    """

    thresholds = np.linspace(0, 1, 100)

    best_threshold = 0.5
    best_f1 = 0

    from sklearn.metrics import f1_score

    for t in thresholds:

        y_pred = (y_proba >= t).astype(int)

        f1 = f1_score(y_true, y_pred)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    print("\nBest threshold :", best_threshold)
    print("Best F1 :", best_f1)

    return best_threshold, best_f1


# =========================
# FINAL PREDICTION FUNCTION
# =========================
def predict_fraud(model, X, threshold=0.5):

    proba = model.predict_proba(X)[:, 1]

    return (proba >= threshold).astype(int)