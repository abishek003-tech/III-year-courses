"""
EduPredict AI — Synthetic Dataset Generator
============================================
Generates realistic student performance data with controlled correlations
between academic/lifestyle features and final exam scores.

All data is synthetic and does not represent real students.
The generation method uses a weighted linear combination of features
with added Gaussian noise to simulate realistic score distributions.
"""

import pandas as pd
import numpy as np
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def generate_student_dataset(n_students=500, random_seed=42, output_path=None):
    """
    Generate a synthetic student performance dataset.

    Creates student records with seven input features and a target variable
    (Final_Score). The target is computed as a weighted linear combination
    of features plus Gaussian noise, ensuring realistic correlations.

    Parameters
    ----------
    n_students : int
        Number of student records to generate (default: 500).
    random_seed : int
        Seed for NumPy's random number generator for reproducibility.
    output_path : str or None
        If provided, saves the dataset as a CSV file at this path.

    Returns
    -------
    pd.DataFrame
        Generated dataset with columns:
        Student_ID, Study_Hours_Per_Day, Attendance_Percent, Internal_Marks,
        Previous_Score, Assignment_Score, Class_Participation, Sleep_Hours,
        Final_Score
    """
    np.random.seed(random_seed)

    # ── Generate base features with realistic distributions ──────────────
    # Each feature is drawn from a normal distribution and clipped to its valid range.

    # Study Hours Per Day: most students study 2-8 hours
    study_hours = np.clip(np.random.normal(loc=5.0, scale=2.0, size=n_students), 0, 16)

    # Attendance Percentage: most students attend 55-95% of classes
    attendance = np.clip(np.random.normal(loc=75.0, scale=15.0, size=n_students), 0, 100)

    # Internal Assessment Marks (out of 100)
    internal_marks = np.clip(np.random.normal(loc=65.0, scale=15.0, size=n_students), 0, 100)

    # Previous Exam Score (out of 100)
    previous_score = np.clip(np.random.normal(loc=60.0, scale=18.0, size=n_students), 0, 100)

    # Assignment Marks (out of 100)
    assignment_score = np.clip(np.random.normal(loc=68.0, scale=14.0, size=n_students), 0, 100)

    # Class Participation Score (out of 10)
    class_participation = np.clip(np.random.normal(loc=6.0, scale=2.0, size=n_students), 0, 10)

    # Sleep Hours Per Day: most students sleep 5-9 hours
    sleep_hours = np.clip(np.random.normal(loc=7.0, scale=1.5, size=n_students), 3, 12)

    # ── Compute Final Score using weighted linear combination ────────────
    # Weights reflect assumed relative importance of each feature.
    # This is the ground truth relationship embedded in the synthetic data.
    #
    # Formula rationale:
    #   - Study hours have the largest per-unit effect (scaled 0-16)
    #   - Percentage features (attendance, internal, previous, assignment) are
    #     weighted smaller because their range is 0-100
    #   - Participation (0-10) gets a moderate per-unit weight
    #   - Sleep has a small positive linear effect (simplification)
    #   - A base offset centers the distribution

    final_score = (
        2.8 * study_hours
        + 0.10 * attendance
        + 0.15 * internal_marks
        + 0.12 * previous_score
        + 0.10 * assignment_score
        + 1.0 * class_participation
        + 0.5 * sleep_hours
        + 10.0  # base offset
    )

    # Add Gaussian noise to simulate unpredictable factors
    noise = np.random.normal(loc=0, scale=3.5, size=n_students)
    final_score = final_score + noise

    # Clip final scores to valid range [0, 100]
    final_score = np.clip(final_score, 0, 100)

    # ── Create Student IDs ───────────────────────────────────────────────
    student_ids = [f"STU{str(i + 1).zfill(3)}" for i in range(n_students)]

    # ── Build DataFrame ──────────────────────────────────────────────────
    df = pd.DataFrame({
        "Student_ID": student_ids,
        "Study_Hours_Per_Day": np.round(study_hours, 1),
        "Attendance_Percent": np.round(attendance, 1),
        "Internal_Marks": np.round(internal_marks, 1),
        "Previous_Score": np.round(previous_score, 1),
        "Assignment_Score": np.round(assignment_score, 1),
        "Class_Participation": np.round(class_participation, 1),
        "Sleep_Hours": np.round(sleep_hours, 1),
        "Final_Score": np.round(final_score, 1),
    })

    # ── Validate: remove any accidental duplicates ───────────────────────
    df.drop_duplicates(subset=df.columns.difference(["Student_ID"]), inplace=True)
    # Re-index IDs after dedup
    df["Student_ID"] = [f"STU{str(i + 1).zfill(3)}" for i in range(len(df))]
    df.reset_index(drop=True, inplace=True)

    # ── Save to CSV ──────────────────────────────────────────────────────
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"✓ Dataset saved to: {output_path}")
        print(f"  Records : {len(df)}")
        print(f"  Features: {len(df.columns) - 2} input + 1 target")

    return df


# ── Run directly to generate the dataset ─────────────────────────────────
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    output = os.path.join(project_dir, "data", "student_performance.csv")

    print("=" * 60)
    print("EduPredict AI — Synthetic Dataset Generator")
    print("=" * 60)

    df = generate_student_dataset(n_students=500, output_path=output)

    print("\nDataset Statistics:")
    print("-" * 60)
    print(df.describe().round(2).to_string())
    print("\nDone.")
