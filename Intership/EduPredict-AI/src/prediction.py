"""
EduPredict AI — Prediction Module
===================================
Handles model loading, input validation, score prediction, and result formatting.
"""

import numpy as np
import pandas as pd
import joblib
import os

from src.preprocessing import FEATURE_COLUMNS, FEATURE_RANGES


def load_trained_model(model_path):
    """
    Load a trained model from a Joblib file.

    Parameters
    ----------
    model_path : str
        Path to the saved model file (.joblib).

    Returns
    -------
    model : sklearn estimator
        Loaded trained model.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            "Please run train_model.py first to generate it."
        )
    return joblib.load(model_path)


def load_scaler(scaler_path):
    """
    Load a fitted StandardScaler from a Joblib file.

    Parameters
    ----------
    scaler_path : str
        Path to the saved scaler file (.joblib).

    Returns
    -------
    scaler : StandardScaler
        Loaded fitted scaler.
    """
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Scaler file not found: {scaler_path}. "
            "Please run train_model.py first to generate it."
        )
    return joblib.load(scaler_path)


def validate_inputs(input_dict):
    """
    Validate prediction input values against allowed ranges.

    Parameters
    ----------
    input_dict : dict
        Dictionary mapping feature names to their values.

    Returns
    -------
    dict
        Validation result with keys: 'is_valid', 'errors', 'warnings'.
    """
    errors = []
    warnings = []

    for feature in FEATURE_COLUMNS:
        if feature not in input_dict:
            errors.append(f"Missing required input: {feature}")
            continue

        value = input_dict[feature]

        # Check if value is numeric
        if not isinstance(value, (int, float, np.integer, np.floating)):
            errors.append(f"{feature}: Value must be a number, got {type(value).__name__}")
            continue

        # Check if value is NaN
        if np.isnan(value):
            errors.append(f"{feature}: Value cannot be empty (NaN)")
            continue

        # Check range
        low, high = FEATURE_RANGES[feature]
        if value < low or value > high:
            errors.append(f"{feature}: Value {value} is outside valid range [{low}, {high}]")

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }


def predict_score(model, scaler, input_dict):
    """
    Predict a student's final exam score.

    The model predicts on scaled features. If the raw prediction falls outside
    [0, 100], it is clipped to this range for display purposes. A note is
    included to clarify that clipping does not improve model accuracy.

    Parameters
    ----------
    model : sklearn estimator
        Trained regression model.
    scaler : StandardScaler
        Fitted scaler for feature preprocessing.
    input_dict : dict
        Dictionary mapping feature names to their values.

    Returns
    -------
    dict
        Prediction result with keys:
        'predicted_score', 'raw_score', 'was_clipped', 'performance_band',
        'band_color', 'band_description'.
    """
    # Build feature array in correct column order
    feature_values = [input_dict[col] for col in FEATURE_COLUMNS]
    X = np.array(feature_values).reshape(1, -1)

    # Scale features using the same scaler used during training
    X_scaled = scaler.transform(X)

    # Predict
    raw_score = float(model.predict(X_scaled)[0])

    # Clip to valid range [0, 100] for display
    was_clipped = raw_score < 0 or raw_score > 100
    predicted_score = float(np.clip(raw_score, 0, 100))

    # Determine performance band
    band_info = get_performance_band(predicted_score)

    return {
        "predicted_score": round(predicted_score, 1),
        "raw_score": round(raw_score, 1),
        "was_clipped": was_clipped,
        **band_info,
    }


def get_performance_band(score):
    """
    Map a predicted score to an illustrative performance band.

    These bands are for visualization purposes and do not represent
    official academic classifications.

    Parameters
    ----------
    score : float
        Predicted score (0–100).

    Returns
    -------
    dict
        Band information with keys: 'performance_band', 'band_color',
        'band_description', 'band_emoji'.
    """
    if score >= 85:
        return {
            "performance_band": "Excellent",
            "band_color": "#10b981",
            "band_description": "Outstanding predicted performance. The student shows strong indicators across academic and lifestyle factors.",
            "band_emoji": "🏆",
        }
    elif score >= 70:
        return {
            "performance_band": "Good",
            "band_color": "#3b82f6",
            "band_description": "Solid predicted performance. The student demonstrates good overall academic engagement.",
            "band_emoji": "📘",
        }
    elif score >= 50:
        return {
            "performance_band": "Developing",
            "band_color": "#f59e0b",
            "band_description": "Moderate predicted performance. There may be room for improvement in some areas.",
            "band_emoji": "📊",
        }
    else:
        return {
            "performance_band": "Needs Support",
            "band_color": "#ef4444",
            "band_description": "Lower predicted performance. Consider targeted support in specific areas to help improve outcomes.",
            "band_emoji": "📌",
        }


def format_prediction_report(input_dict, prediction_result):
    """
    Format a prediction result into a downloadable text report.

    Parameters
    ----------
    input_dict : dict
        Original input values.
    prediction_result : dict
        Output from predict_score().

    Returns
    -------
    str
        Formatted text report.
    """
    lines = [
        "=" * 55,
        "   EduPredict AI — Prediction Report",
        "=" * 55,
        "",
        "STUDENT INPUT SUMMARY",
        "-" * 55,
    ]

    # Feature display names
    display_names = {
        "Study_Hours_Per_Day": "Study Hours/Day",
        "Attendance_Percent": "Attendance (%)",
        "Internal_Marks": "Internal Marks",
        "Previous_Score": "Previous Score",
        "Assignment_Score": "Assignment Score",
        "Class_Participation": "Class Participation",
        "Sleep_Hours": "Sleep Hours/Day",
    }

    for feature in FEATURE_COLUMNS:
        name = display_names.get(feature, feature)
        value = input_dict.get(feature, "N/A")
        lines.append(f"  {name:<25s}: {value}")

    lines.extend([
        "",
        "PREDICTION RESULT",
        "-" * 55,
        f"  Predicted Score       : {prediction_result['predicted_score']} / 100",
        f"  Performance Band      : {prediction_result['performance_band']}",
        f"  Band Description      : {prediction_result['band_description']}",
    ])

    if prediction_result.get("was_clipped"):
        lines.extend([
            "",
            "  NOTE: The model's raw prediction was outside [0, 100]",
            f"  and was clipped to {prediction_result['predicted_score']}.",
            "  Clipping adjusts the displayed value only and does not",
            "  improve model accuracy.",
        ])

    lines.extend([
        "",
        "DISCLAIMER",
        "-" * 55,
        "  This prediction is an estimate generated by a machine",
        "  learning model trained on synthetic data. It should not",
        "  be used as the sole basis for academic decisions.",
        "  Performance bands are illustrative categories, not",
        "  official academic classifications.",
        "",
        "=" * 55,
        "  Generated by EduPredict AI",
        "  Built with Machine Learning",
        "=" * 55,
    ])

    return "\n".join(lines)


def get_sample_students():
    """
    Return a list of sample student profiles for quick testing.

    Returns
    -------
    list of dict
        Each dict contains feature values and a label.
    """
    return [
        {
            "label": "High Performer",
            "Study_Hours_Per_Day": 7.5,
            "Attendance_Percent": 92.0,
            "Internal_Marks": 88.0,
            "Previous_Score": 85.0,
            "Assignment_Score": 90.0,
            "Class_Participation": 9.0,
            "Sleep_Hours": 7.5,
        },
        {
            "label": "Average Student",
            "Study_Hours_Per_Day": 4.5,
            "Attendance_Percent": 72.0,
            "Internal_Marks": 62.0,
            "Previous_Score": 58.0,
            "Assignment_Score": 65.0,
            "Class_Participation": 5.5,
            "Sleep_Hours": 7.0,
        },
        {
            "label": "Struggling Student",
            "Study_Hours_Per_Day": 1.5,
            "Attendance_Percent": 45.0,
            "Internal_Marks": 35.0,
            "Previous_Score": 30.0,
            "Assignment_Score": 40.0,
            "Class_Participation": 2.5,
            "Sleep_Hours": 5.0,
        },
        {
            "label": "Balanced Learner",
            "Study_Hours_Per_Day": 5.0,
            "Attendance_Percent": 80.0,
            "Internal_Marks": 70.0,
            "Previous_Score": 65.0,
            "Assignment_Score": 72.0,
            "Class_Participation": 7.0,
            "Sleep_Hours": 8.0,
        },
        {
            "label": "Night Owl",
            "Study_Hours_Per_Day": 6.0,
            "Attendance_Percent": 60.0,
            "Internal_Marks": 55.0,
            "Previous_Score": 50.0,
            "Assignment_Score": 58.0,
            "Class_Participation": 4.0,
            "Sleep_Hours": 4.5,
        },
    ]
