import numpy as np
import xgboost as xgb

from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import optuna


# =========================
# DATA SPLIT FOR OPTUNA
# =========================
def split_data(X, y, test_size=0.2, random_state=42):

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    return X_train, X_val, y_train, y_val


# =========================
# OBJECTIVE FUNCTION (OPTUNA)
# =========================
def objective(trial, X_train, y_train, X_val, y_val):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 20)
    }

    model = xgb.XGBClassifier(
        **params,
        eval_metric="logloss",
        use_label_encoder=False,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_val)[:, 1]

    score = roc_auc_score(y_val, y_pred_proba)

    return score


# =========================
# OPTUNA OPTIMIZATION
# =========================
def optimize_xgboost(X, y, n_trials=30):

    X_train, X_val, y_train, y_val = split_data(X, y)

    study = optuna.create_study(direction="maximize")

    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_val, y_val),
        n_trials=n_trials
    )

    print("\nBest params:")
    print(study.best_params)

    print("\nBest ROC-AUC:", study.best_value)

    return study.best_params


# =========================
# TRAIN FINAL MODEL
# =========================
def train_xgboost(X_train, y_train, params):

    model = xgb.XGBClassifier(
        **params,
        eval_metric="logloss",
        use_label_encoder=False,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("\nXGBoost entraîné avec meilleurs paramètres")

    return model


# =========================
# EVALUATION
# =========================
def evaluate_xgboost(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n========================")
    print("XGBOOST RESULTS")
    print("========================")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nROC-AUC:", roc_auc_score(y_test, y_proba))

    return y_proba


# =========================
# FEATURE IMPORTANCE
# =========================
def plot_feature_importance(model, feature_names):

    import pandas as pd

    importance = model.feature_importances_

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    }).sort_values(by="importance", ascending=False)

    print("\nTop features XGBoost:")
    print(df.head(10))

    return df