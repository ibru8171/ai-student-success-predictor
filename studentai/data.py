"""Synthetic student records for training and demos (no real student data)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "attendance_pct",
    "assignment_avg",
    "midterm_score",
    "study_hours_per_week",
    "late_submissions",
    "lms_logins_per_week",
    "part_time_hours_per_week",
    "previous_gpa",
]

FEATURE_LABELS = {
    "attendance_pct": "Attendance (%)",
    "assignment_avg": "Assignment average (%)",
    "midterm_score": "Midterm score (%)",
    "study_hours_per_week": "Self-study hours / week",
    "late_submissions": "Late submissions",
    "lms_logins_per_week": "LMS logins / week",
    "part_time_hours_per_week": "Part-time work hours / week",
    "previous_gpa": "Previous GPA (0-4)",
}

# For these features a LOWER value is worse; for the rest a HIGHER value is worse.
HIGHER_IS_BETTER = {
    "attendance_pct", "assignment_avg", "midterm_score",
    "study_hours_per_week", "lms_logins_per_week", "previous_gpa",
}

TARGET = "at_risk"


def generate_students(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Return ``n`` synthetic students with an ``at_risk`` (likely to fail) label."""
    rng = np.random.default_rng(seed)
    gpa = rng.normal(2.9, 0.6, n).clip(0, 4)
    ability = (gpa - 2.9) / 0.6 + rng.normal(0, 0.5, n)
    attendance = (85 + 8 * ability + rng.normal(0, 8, n)).clip(30, 100)
    study = (8 + 3 * ability + rng.normal(0, 3, n)).clip(0, 40)
    part_time = np.where(rng.random(n) < 0.6, 0, rng.uniform(5, 30, n))
    lms = (5 + 2 * ability + rng.normal(0, 2, n)).clip(0, 30)
    late = rng.poisson(np.maximum(0.2, 2 - 0.8 * ability + part_time / 15))
    assignment = (70 + 10 * ability + 0.5 * (study - 8) - 3 * late + rng.normal(0, 8, n)).clip(0, 100)
    midterm = (65 + 12 * ability + 0.8 * (study - 8) + 0.3 * (attendance - 85)
               + rng.normal(0, 10, n)).clip(0, 100)
    final = (0.45 * midterm + 0.3 * assignment + 0.25 * attendance - 0.3 * part_time
             + rng.normal(0, 7, n))

    return pd.DataFrame(
        {
            "student_id": [f"S{i:05d}" for i in range(1, n + 1)],
            "attendance_pct": attendance.round(0),
            "assignment_avg": assignment.round(0),
            "midterm_score": midterm.round(0),
            "study_hours_per_week": study.round(1),
            "late_submissions": late,
            "lms_logins_per_week": lms.round(0),
            "part_time_hours_per_week": part_time.round(0),
            "previous_gpa": gpa.round(2),
            TARGET: (final < 55).astype(int),
        }
    )
