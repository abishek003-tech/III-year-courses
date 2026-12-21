"""
EduPredict AI — Data Preprocessing Module
==========================================
Handles data loading, validation, feature extraction, and train/test splitting.
Provides a StandardScaler-based preprocessing pipeline that is fit only on
training data to prevent data leakage.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ── Column Definitions ───────────────────────────────────────────────────
FEATURE_COLUMNS = [
    "Study_Hours_Per_Day",
    "Attendance_Percent",
    "Internal_Marks",
    "Previous_Score",
    "Assignment_Score",
    "Class_Participation",
    "Sleep_Hours",
]

TARGET_COLUMN = "Final_Score"

# Valid ranges for each feature (used for input validation)
FEATURE_RANGES = {
    "Study_Hours_Per_Day": (0, 16),
    "Attendance_Percent": (0, 100),
    "Internal_Marks": (0, 100),
    "Previous_Score": (0, 100),
    "Assignment_Score": (0, 100),
    "Class_Participation": (0, 10),
    "Sleep_Hours": (0, 24),
}


def get_feature_columns():
    """Return the list of input feature column names."""
    return FEATURE_COLUMNS.copy()


def get_target_column():
    """Return the target column name."""
    return TARGET_COLUMN


def load_dataset(filepath):
    """
    Load the student performance dataset from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataset.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If required columns are missing.
    """
    df = pd.read_csv(filepath)

    # Validate required columns
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    return df


def validate_dataset(df):
    """
    Validate the dataset for common issues.

    Checks for missing values, duplicate rows, and out-of-range feature values.
    Returns a report dictionary describing any issues found.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to validate.

    Returns
    -------
    dict
        Validation report with keys: 'is_valid', 'issues', 'stats'.
    """
    issues = []

    # Check for missing values in feature and target columns
    cols_to_check = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_counts = df[cols_to_check].isnull().sum()
    if missing_counts.any():
        for col, count in missing_counts[missing_counts > 0].items():
            issues.append(f"Column '{col}' has {count} missing value(s).")

    # Check for duplicate rows (ignoring Student_ID)
    feature_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    n_duplicates = df.duplicated(subset=feature_cols).sum()
    if n_duplicates > 0:
        issues.append(f"Found {n_duplicates} duplicate row(s).")

    # Check feature ranges
    for col, (low, high) in FEATURE_RANGES.items():
        if col in df.columns:
            below = (df[col] < low).sum()
            above = (df[col] > high).sum()
            if below > 0:
                issues.append(f"Column '{col}': {below} value(s) below {low}.")
            if above > 0:
                issues.append(f"Column '{col}': {above} value(s) above {high}.")

    # Check target range
    if TARGET_COLUMN in df.columns:
        below = (df[TARGET_COLUMN] < 0).sum()
        above = (df[TARGET_COLUMN] > 100).sum()
        if below > 0:
            issues.append(f"Target '{TARGET_COLUMN}': {below} value(s) below 0.")
        if above > 0:
            issues.append(f"Target '{TARGET_COLUMN}': {above} value(s) above 100.")

    stats = {
        "n_rows": len(df),
        "n_features": len(FEATURE_COLUMNS),
        "missing_total": int(df[cols_to_check].isnull().sum().sum()),
        "duplicates": int(n_duplicates),
    }

    return {
        "is_valid": len(issues) == 0,
        "issues": issues,
        "stats": stats,
    }


def prepare_features(df):
    """
    Extract feature matrix X and target vector y from the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing feature and target columns.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    """
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Handle missing values by dropping rows with NaN in features or target
    mask = X.notnull().all(axis=1) & y.notnull()
    X = X[mask]
    y = y[mask]

    return X, y


def split_data(X, y, test_size=0.2, random_seed=42):
    """
    Split data into training and testing sets.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    test_size : float
        Proportion of data for the test set.
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test : tuple
        Split data arrays.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_seed)


def create_scaler(X_train):
    """
    Fit a StandardScaler on the training data.

    Parameters
    ----------
    X_train : pd.DataFrame or np.ndarray
        Training feature matrix.

    Returns
    -------
    scaler : StandardScaler
        Fitted scaler object.
    X_train_scaled : np.ndarray
        Scaled training features.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    return scaler, X_train_scaled


def scale_features(scaler, X):
    """
    Transform features using a pre-fitted scaler.

    Parameters
    ----------
    scaler : StandardScaler
        Previously fitted scaler.
    X : pd.DataFrame or np.ndarray
        Features to scale.

    Returns
    -------
    np.ndarray
        Scaled features.
    """
    return scaler.transform(X)
