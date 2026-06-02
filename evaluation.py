import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    auc
)


# =========================
# BASIC METRICS
# =========================
def compute_basic_metrics(y_true, y_pred):

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred)
    }

    print("\n====================")
    print("BASIC METRICS")
    print("====================")

    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    return metrics


# =========================
# PROBABILITY METRICS
# =========================
def compute_probability_metrics(y_true, y_proba):

    roc_auc = roc_auc_score(y_true, y_proba)

    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(recall, precision)

    metrics = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }

    print("\n====================")
    print("PROBABILITY METRICS")
    print("====================")

    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    return metrics


# =========================
# CONFUSION MATRIX
# =========================
def show_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    print("\n====================")
    print("CONFUSION MATRIX")
    print("====================")

    print(cm)

    return cm


# =========================
# FULL EVALUATION REPORT
# =========================
def full_evaluation(model, X_test, y_test):

    y_pred = model.predict(X_test)

    y_proba = None

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]

    print("\n############################")
    print("FULL MODEL EVALUATION")
    print("############################")

    basic = compute_basic_metrics(y_test, y_pred)

    cm = show_confusion_matrix(y_test, y_pred)

    prob = None
    if y_proba is not None:
        prob = compute_probability_metrics(y_test, y_proba)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return {
        "basic_metrics": basic,
        "confusion_matrix": cm,
        "probability_metrics": prob
    }


# =========================
# MODEL COMPARISON
# =========================
def compare_models(results_dict):

    """
    results_dict format:
    {
        "logistic": {"roc_auc": ..., "f1": ...},
        "xgboost": {"roc_auc": ..., "f1": ...}
    }
    """

    df = pd.DataFrame(results_dict).T

    df = df.sort_values(by="roc_auc", ascending=False)

    print("\n====================")
    print("MODEL COMPARISON")
    print("====================")

    print(df)

    return df


# =========================
# BEST MODEL SELECTOR
# =========================
def select_best_model(results_dict, metric="roc_auc"):

    best_model = None
    best_score = -np.inf

    for model_name, metrics in results_dict.items():

        if metrics.get(metric, -np.inf) > best_score:
            best_score = metrics[metric]
            best_model = model_name

    print("\nBest Model:", best_model)
    print("Best Score:", best_score)

    return best_model, best_score