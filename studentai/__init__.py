"""AI Student Success Predictor - early warning for at-risk students."""
from .data import FEATURES, FEATURE_LABELS, generate_students
from .model import SuccessModel, risk_level, train_model

__all__ = ["FEATURES", "FEATURE_LABELS", "generate_students", "SuccessModel", "risk_level", "train_model"]
