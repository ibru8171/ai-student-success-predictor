import os

os.environ["AI_OFFLINE"] = "1"

from studentai import generate_students, risk_level, train_model
from studentai.intervention import build_plan

STRUGGLING = {"student_id": "T1", "attendance_pct": 55, "assignment_avg": 40, "midterm_score": 35,
              "study_hours_per_week": 2, "late_submissions": 6, "lms_logins_per_week": 1,
              "part_time_hours_per_week": 25, "previous_gpa": 1.9}
STRONG = {"student_id": "T2", "attendance_pct": 97, "assignment_avg": 90, "midterm_score": 88,
          "study_hours_per_week": 14, "late_submissions": 0, "lms_logins_per_week": 9,
          "part_time_hours_per_week": 0, "previous_gpa": 3.8}

MODEL = train_model()


def test_dataset_has_reasonable_balance():
    rate = generate_students()["at_risk"].mean()
    assert 0.05 < rate < 0.4


def test_model_quality():
    assert MODEL.metrics["roc_auc"] > 0.85


def test_risk_ordering():
    assert risk_level(MODEL.predict_risk(STRUGGLING)) == "High"
    assert risk_level(MODEL.predict_risk(STRONG)) == "Low"


def test_weak_areas():
    weak = MODEL.weak_areas(STRUGGLING)
    assert len(weak) == 3
    assert MODEL.weak_areas(STRONG) == [] or all(w["severity"] < 0.5 for w in MODEL.weak_areas(STRONG))


def test_offline_plan():
    p = MODEL.predict_risk(STRUGGLING)
    plan, source = build_plan(STRUGGLING, p, risk_level(p), MODEL.weak_areas(STRUGGLING))
    assert source == "Rule-based"
    assert "What to monitor" in plan
