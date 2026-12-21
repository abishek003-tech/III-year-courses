"""
EduPredict AI — Model Evaluation Module
========================================
Provides functions to evaluate regression models, compare multiple models,
and extract feature importance information.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance


def evaluate_model(model, X_test, y_test):
    """
    Evaluate a regression model on test data.

    Computes MAE, MSE, RMSE, and R² score. All metrics are calculated from
    actual model predictions — nothing is hardcoded.

    Parameters
    ----------
    model : sklearn estimator
        Trained regression model.
    X_test : array-like
        Test feature matrix.
    y_test : array-like
        True target values.

    Returns
    -------
    dict
        Dictionary with keys: 'MAE', 'MSE', 'RMSE', 'R2', 'predictions'.
    """
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "predictions": y_pred.tolist(),
        "actuals": y_test.tolist() if isinstance(y_test, np.ndarray) else y_test.values.tolist(),
    }


def compare_models(models_dict, X_test, y_test):
    """
    Evaluate and compare multiple regression models.

    Parameters
    ----------
    models_dict : dict
        Dictionary mapping model names to trained model objects.
    X_test : array-like
        Test feature matrix.
    y_test : array-like
        True target values.

    Returns
    -------
    dict
        Dictionary mapping model names to their evaluation results.
    str
        Name of the best-performing model (highest R²).
    """
    results = {}
    best_model_name = None
    best_r2 = -float("inf")

    for name, model in models_dict.items():
        result = evaluate_model(model, X_test, y_test)
        results[name] = result

        if result["R2"] > best_r2:
            best_r2 = result["R2"]
            best_model_name = name

    return results, best_model_name


def get_feature_importance(model, feature_names, model_name=None):
    """
    Extract feature importance from a trained model.

    For tree-based models (Decision Tree, Random Forest), uses the built-in
    feature_importances_ attribute. For Linear Regression, returns the
    absolute values of coefficients — these indicate association strength
    in standardized feature space, not causal importance.

    Parameters
    ----------
    model : sklearn estimator
        Trained model.
    feature_names : list of str
        Names of the input features.
    model_name : str or None
        Name of the model (used to determine importance type).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: 'Feature', 'Importance', 'Type'.
    """
    importance_type = "Feature Importance"

    if hasattr(model, "feature_importances_"):
        # Tree-based models: use built-in impurity-based importance
        importances = model.feature_importances_
        importance_type = "Impurity-Based Importance"
    elif hasattr(model, "coef_"):
        # Linear models: use absolute coefficient values
        importances = np.abs(model.coef_)
        importance_type = "Absolute Coefficient (Standardized)"
    else:
        # Fallback: uniform placeholder
        importances = np.ones(len(feature_names)) / len(feature_names)
        importance_type = "Not Available"

    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
        "Type": importance_type,
    })

    # Sort by importance descending
    df = df.sort_values("Importance", ascending=False).reset_index(drop=True)

    return df


def compute_permutation_importance(model, X_test, y_test, feature_names, n_repeats=10, random_seed=42):
    """
    Compute permutation importance on held-out test data.

    Permutation importance measures how much the model's performance drops
    when a single feature is randomly shuffled. It is model-agnostic and
    computed on the test set to avoid overfitting bias.

    Parameters
    ----------
    model : sklearn estimator
        Trained model.
    X_test : array-like
        Test feature matrix.
    y_test : array-like
        True target values.
    feature_names : list of str
        Names of the input features.
    n_repeats : int
        Number of permutation repeats.
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: 'Feature', 'Importance_Mean', 'Importance_Std'.
    """
    result = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_seed,
        scoring="r2",
    )

    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance_Mean": result.importances_mean,
        "Importance_Std": result.importances_std,
    })

    df = df.sort_values("Importance_Mean", ascending=False).reset_index(drop=True)

    return df


def create_comparison_table(eval_results):
    """
    Create a formatted comparison table from evaluation results.

    Parameters
    ----------
    eval_results : dict
        Dictionary mapping model names to evaluation dictionaries.

    Returns
    -------
    pd.DataFrame
        Comparison table with models as rows and metrics as columns.
    """
    rows = []
    for name, metrics in eval_results.items():
        rows.append({
            "Model": name,
            "MAE": metrics["MAE"],
            "MSE": metrics["MSE"],
            "RMSE": metrics["RMSE"],
            "R² Score": metrics["R2"],
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("R² Score", ascending=False).reset_index(drop=True)

    return df
