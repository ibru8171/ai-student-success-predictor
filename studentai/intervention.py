"""Builds a support plan for a flagged student (Claude, or rule-based fallback)."""
from __future__ import annotations

from .data import FEATURE_LABELS
from .llm import generate_text

SYSTEM_PROMPT = """You are an experienced academic advisor helping teachers support students.
Given a student's indicators, an at-risk probability and their weakest areas compared with
successful peers, write a supportive, practical intervention plan in Markdown with:
1. "Summary" - one or two sentences, non-judgmental.
2. "Actions for the teacher/mentor" - 3-4 specific steps for the next 2 weeks.
3. "Actions for the student" - 3-4 concrete, achievable habits.
4. "What to monitor" - which indicators to re-check and a target for each.
Never label the student negatively; focus on support. Keep it under 250 words."""

_RULES = {
    "attendance_pct": ("Contact the student about missed classes and check for barriers "
                       "(health, transport, timetable).", "Attend every class for the next 2 weeks."),
    "assignment_avg": ("Offer feedback on the last two assignments and a resubmission chance.",
                       "Start each assignment at least 3 days before the deadline."),
    "midterm_score": ("Arrange a remedial session on the weakest midterm topics.",
                      "Review midterm mistakes and redo the questions that were wrong."),
    "study_hours_per_week": ("Share a weekly study timetable template.",
                             "Schedule at least 1 hour of focused self-study per day."),
    "late_submissions": ("Set up deadline reminders and agree on check-in dates.",
                         "Use a planner and submit drafts a day early."),
    "lms_logins_per_week": ("Point the student to key LMS materials and recorded lectures.",
                            "Log in to the LMS at least 4 times a week to follow materials."),
    "part_time_hours_per_week": ("Refer the student to counselling/financial aid about workload.",
                                 "Discuss a work schedule that protects study time."),
    "previous_gpa": ("Pair the student with a peer mentor.",
                     "Join a study group for the course."),
}


def _rule_based(student_id: str, probability: float, level: str, weak: list[dict]) -> str:
    lines = [
        "### Summary",
        f"Student {student_id} has a **{level.lower()} risk ({probability:.0%})** of not passing. "
        "Early, supportive follow-up can change this.",
        "",
        "### Actions for the teacher/mentor",
    ]
    lines += [f"- {_RULES[w['feature']][0]}" for w in weak] or ["- Keep regular check-ins."]
    lines += ["", "### Actions for the student"]
    lines += [f"- {_RULES[w['feature']][1]}" for w in weak] or ["- Keep up the current routine."]
    lines += ["", "### What to monitor"]
    lines += [f"- {w['label']}: now {w['value']:g}, target {w['benchmark']:g}" for w in weak]
    lines.append("- Re-run the risk check in 2 weeks.")
    return "\n".join(lines)


def build_plan(student: dict, probability: float, level: str, weak: list[dict]) -> tuple[str, str]:
    """Return (markdown_plan, source) where source is 'Claude' or 'Rule-based'."""
    student_id = str(student.get("student_id", "this student"))
    indicators = "\n".join(f"- {label}: {student[f]}" for f, label in FEATURE_LABELS.items())
    gaps = "\n".join(
        f"- {w['label']}: {w['value']:g} (successful peers' median {w['benchmark']:g})" for w in weak
    ) or "- none"
    prompt = (
        f"Indicators:\n{indicators}\n\n"
        f"At-risk probability: {probability:.0%} ({level})\n\n"
        f"Weakest areas vs successful peers:\n{gaps}"
    )
    text = generate_text(SYSTEM_PROMPT, prompt, max_tokens=4000)
    if text:
        return text, "Claude"
    return _rule_based(student_id, probability, level, weak), "Rule-based"
