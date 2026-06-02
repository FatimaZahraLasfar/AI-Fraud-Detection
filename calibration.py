import numpy as np

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    log_loss
)


# =========================
# TRAIN CALIBRATED MODEL
# =========================
def calibrate_model(model, X_train, y_train, method="isotonic", cv=3):
    """
    Calibrer les probabilités du modèle
    (important en détection de fraude)
    """

    calibrated_model = CalibratedClassifierCV(
        estimator=model,
        method=method,   # "isotonic" ou "sigmoid"
        cv=cv
    )

    calibrated_model.fit(X_train, y_train)

    print("\nModèle calibré avec méthode :", method)

    return calibrated_model


# =========================
# EVALUATION CALIBRATION
# =========================
def evaluate_calibration(model, X_test, y_test):

    y_proba = model.predict_proba(X_test)[:, 1]

    brier = brier_score_loss(y_test, y_proba)
    logloss = log_loss(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)

    print("\n==========================")
    print("CALIBRATION METRICS")
    print("==========================")

    print("Brier Score (lower better):", brier)
    print("Log Loss (lower better):", logloss)
    print("ROC-AUC:", roc_auc)

    return {
        "brier_score": brier,
        "log_loss": logloss,
        "roc_auc": roc_auc
    }


# =========================
# BEFORE vs AFTER CALIBRATION
# =========================
def compare_calibration(base_model, calibrated_model, X_test, y_test):

    base_proba = base_model.predict_proba(X_test)[:, 1]
    calib_proba = calibrated_model.predict_proba(X_test)[:, 1]

    results = {
        "base_brier": brier_score_loss(y_test, base_proba),
        "calibrated_brier": brier_score_loss(y_test, calib_proba),

        "base_logloss": log_loss(y_test, base_proba),
        "calibrated_logloss": log_loss(y_test, calib_proba),

        "base_auc": roc_auc_score(y_test, base_proba),
        "calib_auc": roc_auc_score(y_test, calib_proba),
    }

    print("\n==========================")
    print("BEFORE vs AFTER CALIBRATION")
    print("==========================")

    for k, v in results.items():
        print(f"{k}: {v}")

    return results


# =========================
# BEST THRESHOLD AFTER CALIBRATION
# =========================
def find_best_threshold_calibrated(y_true, y_proba):

    thresholds = np.linspace(0, 1, 100)

    best_t = 0.5
    best_f1 = 0

    from sklearn.metrics import f1_score

    for t in thresholds:

        preds = (y_proba >= t).astype(int)

        f1 = f1_score(y_true, preds)

        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    print("\nBest threshold (calibrated):", best_t)
    print("Best F1:", best_f1)

    return best_t, best_f1