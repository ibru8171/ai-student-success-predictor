"""Early-warning model: random forest that flags students likely to fail."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from .data import FEATURE_LABELS, FEATURES, HIGHER_IS_BETTER, TARGET, generate_students


@dataclass
class SuccessModel:
    forest: RandomForestClassifier
    benchmarks: dict[str, float]  # median of students who were NOT at risk
    spread: dict[str, float]      # interquartile range, used to scale gaps
    metrics: dict = field(default_factory=dict)

    def _frame(self, students: pd.DataFrame | dict) -> pd.DataFrame:
        frame = pd.DataFrame([students]) if isinstance(students, dict) else students
        missing = [f for f in FEATURES if f not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        return frame[FEATURES].astype(float)

    def predict_risk(self, students: pd.DataFrame | dict) -> np.ndarray | float:
        proba = self.forest.predict_proba(self._frame(students))[:, 1]
        return float(proba[0]) if isinstance(students, dict) else proba

    def feature_importance(self) -> list[tuple[str, float]]:
        pairs = zip(FEATURES, self.forest.feature_importances_)
        return sorted(((FEATURE_LABELS[f], float(v)) for f, v in pairs), key=lambda x: -x[1])

    def weak_areas(self, student: dict, top: int = 3) -> list[dict]:
        """Features where the student is furthest behind successful peers."""
        gaps = []
        for f in FEATURES:
            value, benchmark = float(student[f]), self.benchmarks[f]
            shortfall = benchmark - value if f in HIGHER_IS_BETTER else value - benchmark
            if shortfall > 0:
                gaps.append({
                    "feature": f,
                    "label": FEATURE_LABELS[f],
                    "value": value,
                    "benchmark": benchmark,
                    "severity": shortfall / (self.spread[f] or 1.0),
                })
        return sorted(gaps, key=lambda g: -g["severity"])[:top]


def train_model(data: Optional[pd.DataFrame] = None, seed: int = 42) -> SuccessModel:
    data = generate_students(seed=seed) if data is None else data
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=seed, stratify=data[TARGET]
    )
    forest = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1
    )
    forest.fit(x_train, y_train)
    proba = forest.predict_proba(x_test)[:, 1]
    passing = data[data[TARGET] == 0][FEATURES]
    return SuccessModel(
        forest=forest,
        benchmarks=passing.median().round(1).to_dict(),
        spread=(passing.quantile(0.75) - passing.quantile(0.25)).to_dict(),
        metrics={
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
            "recall_at_risk": round(float(recall_score(y_test, proba >= 0.5)), 3),
            "f1": round(float(f1_score(y_test, proba >= 0.5)), 3),
            "at_risk_rate": round(float(data[TARGET].mean()), 3),
        },
    )


def risk_level(probability: float) -> str:
    if probability >= 0.6:
        return "High"
    if probability >= 0.3:
        return "Medium"
    return "Low"
