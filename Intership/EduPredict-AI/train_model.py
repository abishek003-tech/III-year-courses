"""
EduPredict AI — Model Training Pipeline
=========================================
Generates the dataset (if needed), trains three regression models,
evaluates them, and saves the best model along with all artifacts.

Usage:
    python train_model.py

This script must be run before launching the Streamlit application.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# ── Add project root to path ────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from src.data_generator import generate_student_dataset
from src.preprocessing import (
    load_dataset, validate_dataset, prepare_features,
    split_data, create_scaler, scale_features, FEATURE_COLUMNS
)
from src.evaluation import (
    evaluate_model, compare_models, get_feature_importance,
    compute_permutation_importance, create_comparison_table
)

# ── Configuration ────────────────────────────────────────────────────────
DATA_PATH = os.path.join(PROJECT_DIR, "data", "student_performance.csv")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
ALL_MODELS_PATH = os.path.join(MODELS_DIR, "all_models.joblib")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")
EVAL_RESULTS_PATH = os.path.join(MODELS_DIR, "evaluation_results.json")

N_STUDENTS = 500
RANDOM_SEED = 42
TEST_SIZE = 0.2


def main():
    """Run the complete training pipeline."""

    print("=" * 65)
    print("  EduPredict AI — Model Training Pipeline")
    print("=" * 65)
    print()

    # ── Step 1: Generate or load dataset ─────────────────────────────────
    print("Step 1: Dataset Preparation")
    print("-" * 65)

    if not os.path.exists(DATA_PATH):
        print("  Dataset not found. Generating synthetic dataset...")
        df = generate_student_dataset(
            n_students=N_STUDENTS,
            random_seed=RANDOM_SEED,
            output_path=DATA_PATH,
        )
    else:
        print(f"  Loading existing dataset from: {DATA_PATH}")
        df = load_dataset(DATA_PATH)

    print(f"  Records loaded: {len(df)}")

    # ── Step 2: Validate dataset ─────────────────────────────────────────
    print("\nStep 2: Dataset Validation")
    print("-" * 65)

    report = validate_dataset(df)
    if report["is_valid"]:
        print("  ✓ Dataset passed all validation checks.")
    else:
        print("  ⚠ Validation issues found:")
        for issue in report["issues"]:
            print(f"    - {issue}")
        print("  Proceeding with available data...")

    print(f"  Rows: {report['stats']['n_rows']}, Features: {report['stats']['n_features']}")

    # ── Step 3: Prepare features and split data ──────────────────────────
    print("\nStep 3: Feature Extraction & Train/Test Split")
    print("-" * 65)

    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=TEST_SIZE, random_seed=RANDOM_SEED)

    print(f"  Training samples : {len(X_train)}")
    print(f"  Testing samples  : {len(X_test)}")
    print(f"  Features         : {list(X.columns)}")

    # ── Step 4: Fit scaler on training data ──────────────────────────────
    print("\nStep 4: Feature Scaling (StandardScaler)")
    print("-" * 65)

    scaler, X_train_scaled = create_scaler(X_train)
    X_test_scaled = scale_features(scaler, X_test)

    print("  ✓ Scaler fitted on training data only.")
    print(f"  Feature means (train): {np.round(scaler.mean_, 2)}")

    # ── Step 5: Train models ─────────────────────────────────────────────
    print("\nStep 5: Model Training")
    print("-" * 65)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_SEED, max_depth=10),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_SEED, max_depth=12, n_jobs=-1
        ),
    }

    trained_models = {}
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train_scaled, y_train)
        trained_models[name] = model
        print(f"    ✓ {name} trained successfully.")

    # ── Step 6: Evaluate models ──────────────────────────────────────────
    print("\nStep 6: Model Evaluation")
    print("-" * 65)

    eval_results, best_model_name = compare_models(trained_models, X_test_scaled, y_test)

    comparison_table = create_comparison_table(eval_results)
    print(comparison_table.to_string(index=False))
    print(f"\n  ★ Best model: {best_model_name} (R² = {eval_results[best_model_name]['R2']})")

    # ── Step 7: Compute feature importance ───────────────────────────────
    print("\nStep 7: Feature Importance Analysis")
    print("-" * 65)

    feature_importances = {}
    permutation_importances = {}

    for name, model in trained_models.items():
        fi = get_feature_importance(model, FEATURE_COLUMNS, model_name=name)
        feature_importances[name] = fi.to_dict(orient="records")
        print(f"  {name}: {fi['Type'].iloc[0]}")

        # Compute permutation importance for all models
        pi = compute_permutation_importance(
            model, X_test_scaled, y_test, FEATURE_COLUMNS,
            n_repeats=10, random_seed=RANDOM_SEED
        )
        permutation_importances[name] = pi.to_dict(orient="records")

    # ── Step 8: Save artifacts ───────────────────────────────────────────
    print("\nStep 8: Saving Artifacts")
    print("-" * 65)

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Save best model
    best_model = trained_models[best_model_name]
    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"  ✓ Best model saved: {BEST_MODEL_PATH}")

    # Save all models (for comparison in the app)
    joblib.dump(trained_models, ALL_MODELS_PATH)
    print(f"  ✓ All models saved: {ALL_MODELS_PATH}")

    # Save scaler
    joblib.dump(scaler, SCALER_PATH)
    print(f"  ✓ Scaler saved: {SCALER_PATH}")

    # Save evaluation results as JSON
    # Convert numpy types to Python types for JSON serialization
    eval_json = {
        "best_model": best_model_name,
        "training_date": datetime.now().isoformat(),
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "random_seed": RANDOM_SEED,
        "feature_columns": FEATURE_COLUMNS,
        "models": {},
    }

    for name, result in eval_results.items():
        eval_json["models"][name] = {
            "MAE": result["MAE"],
            "MSE": result["MSE"],
            "RMSE": result["RMSE"],
            "R2": result["R2"],
            "predictions": [round(p, 2) for p in result["predictions"]],
            "actuals": [round(a, 2) for a in result["actuals"]],
            "feature_importance": feature_importances[name],
            "permutation_importance": permutation_importances[name],
        }

    with open(EVAL_RESULTS_PATH, "w") as f:
        json.dump(eval_json, f, indent=2)
    print(f"  ✓ Evaluation results saved: {EVAL_RESULTS_PATH}")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Training Pipeline Complete!")
    print("=" * 65)
    print(f"  Best Model    : {best_model_name}")
    print(f"  R² Score      : {eval_results[best_model_name]['R2']}")
    print(f"  MAE           : {eval_results[best_model_name]['MAE']}")
    print(f"  RMSE          : {eval_results[best_model_name]['RMSE']}")
    print(f"\n  Next step: Run the application with:")
    print(f"    streamlit run app.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
