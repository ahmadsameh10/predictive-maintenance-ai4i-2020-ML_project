"""
platt.py
Platt-scaling calibrator shared by the training script and the inference pipeline.

Keeping the class in its own importable module means the saved .joblib can be
loaded from any script that has `src/` on its path (python src/xxx.py does).
The calibrator is fitted on the LOGIT of the raw probability, exactly like
member1_treeshap.py and member6_mlp_calibration_cost.py.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float).ravel(), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


class PlattCalibrator:
    def fit(self, p_raw, y):
        self.lr_ = LogisticRegression(C=1e6).fit(logit(p_raw), y)
        return self

    def predict_proba(self, p_raw):
        """Accepts shape (n,) or (n, 1) raw probabilities; returns (n, 2)."""
        return self.lr_.predict_proba(logit(p_raw))

    def predict(self, p_raw):
        return self.predict_proba(p_raw)[:, 1]
