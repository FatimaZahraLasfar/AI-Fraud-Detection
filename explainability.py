import numpy as np
import pandas as pd

import shap
import matplotlib.pyplot as plt


# =========================
# INIT SHAP EXPLAINER
# =========================

def init_explainer(model, X_background):

    if not isinstance(X_background, pd.DataFrame):
        X_background = pd.DataFrame(X_background)

    explainer = shap.Explainer(
        model.predict_proba,
        X_background.sample(
            min(1000, len(X_background)),
            random_state=42
        )
    )

    return explainer


# =========================
# SHAP VALUES COMPUTATION
# =========================
def compute_shap_values(
    explainer,
    X_test
):

    if not isinstance(X_test, pd.DataFrame):
        X_test = pd.DataFrame(X_test)

    shap_values = explainer(
        X_test.head(500)
    )

    return shap_values


# =========================
# GLOBAL FEATURE IMPORTANCE
# =========================
def plot_global_importance(shap_values, feature_names=None):

    """
    Importance globale des features
    """

    plt.figure()

    shap.plots.bar(shap_values, max_display=15, show=False)

    plt.title("Global Feature Importance (SHAP)")

    plt.tight_layout()
    plt.show()


# =========================
# SUMMARY PLOT
# =========================
def plot_summary(shap_values, X_test):

    """
    Résumé global (impact + direction)
    """

    shap.summary_plot(
        shap_values,
        X_test,
        show=True
    )


# =========================
# SINGLE PREDICTION EXPLANATION
# =========================
def explain_single_prediction(explainer, X_test, index=0):

    """
    Explication d'une transaction spécifique
    """

    shap_values = explainer(X_test)

    print(f"\nExplication pour observation {index}")

    shap.plots.waterfall(shap_values[index], show=True)


# =========================
# FORCE PLOT (OPTIONAL)
# =========================
def force_plot(explainer, X_test, index=0):

    """
    Visualisation interactive de décision
    """

    shap_values = explainer(X_test)

    shap.initjs()

    return shap.force_plot(
        explainer.expected_value,
        shap_values[index].values,
        X_test.iloc[index]
    )


# =========================
# FEATURE IMPACT TABLE
# =========================
def shap_feature_table(shap_values, X_test):

    """
    Tableau des contributions moyennes des features
    """

    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)

    df = pd.DataFrame({
        "feature": X_test.columns,
        "mean_abs_shap": mean_abs_shap
    }).sort_values(by="mean_abs_shap", ascending=False)

    print("\nTop features (SHAP):")
    print(df.head(10))

    return df