"""
verify_final_numbers.py
Recompute every headline number from the SAVED artifacts, so the paper, README,
slides and JSON can all be fixed to one source of truth.

Run from the repo root (the folder that contains src/, data/, artifacts/):
    python verify_final_numbers.py
Output: printed tables + artifacts/verified_numbers.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

sys.path.insert(0, "src")
from unified_cascade_pipeline import engineer_features  # noqa: E402

C_FN, C_FP = 5000.0, 500.0
D, A = Path("data/processed"), Path("artifacts")

X = pd.read_csv(D / "X_test.csv")
y = pd.read_csv(D / "y_test.csv").squeeze().values
flags = pd.read_csv(D / "failure_flags_test.csv")
s1 = joblib.load(A / "stage1_rf_calibrated.joblib")
s2 = joblib.load(A / "stage2_fault_diagnosis.joblib")
print("stage1 keys:", list(s1.keys()))
print("calibrator type:", type(s1["calibrator"]).__name__, "| saved threshold:", s1["threshold"])

F = engineer_features(X)
raw = s1["model"].predict_proba(F)[:, 1]
cal_obj = s1["calibrator"]


def clip_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


# Variant A: exactly what unified_cascade_pipeline.py does (calibrator applied to raw p)
if hasattr(cal_obj, "lr_"):  # PlattCalibrator from src/platt.py already applies the logit
    cal_A = cal_B = cal_obj.predict(raw)
elif hasattr(cal_obj, "predict_proba"):
    cal_A = cal_obj.predict_proba(raw.reshape(-1, 1))[:, 1]
    # Variant B: Platt on the LOGIT of p (what member1/member6 scripts do)
    cal_B = cal_obj.predict_proba(clip_logit(raw))[:, 1]
else:
    cal_A = cal_B = cal_obj.predict(raw)


def ops(p, t, extra_alarm=None):
    alarm = p >= t
    if extra_alarm is not None:
        alarm = alarm | extra_alarm
    tn, fp, fn, tp = confusion_matrix(y, alarm.astype(int)).ravel()
    return dict(t=t, TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn),
                recall=round(tp / (tp + fn), 4), cost=int(C_FN * fn + C_FP * fp))


out = {"n_test": int(len(y)), "n_fail": int(y.sum()),
       "pr_auc_raw": round(average_precision_score(y, raw), 5),
       "roc_auc_raw": round(roc_auc_score(y, raw), 5),
       "no_model_cost": int(C_FN * y.sum())}
print("\nPR-AUC / ROC-AUC (raw):", out["pr_auc_raw"], out["roc_auc_raw"])

wear = X["Tool wear [min]"].values >= 200
for name, cal in [("A: calibrator on raw p (pipeline.py)", cal_A), ("B: calibrator on logit(p) (member1/6)", cal_B)]:
    print(f"\n=== Calibration variant {name} ===")
    for t in (0.23, 0.50):
        o, h = ops(cal, t), ops(cal, t, wear)
        print(f"t={t}: Stage1 {o}")
        print(f"t={t}: Hybrid(+wear>=200) {h}")
        out[f"{name[0]}_stage1_t{t}"] = o
        out[f"{name[0]}_hybrid_t{t}"] = h

print("\n=== Missed failures at t=0.23 (variant B): which flags? ===")
miss = (y == 1) & (cal_B < 0.23)
print("count:", int(miss.sum()), "| flag totals:", flags[miss].sum().to_dict(),
      "| all-zero-flag rows:", int((flags[miss].sum(axis=1) == 0).sum()))

print("\n=== Stage-2 test PR-AUC per mode ===")
P2 = s2["model"].predict_proba(F)
out["stage2"] = {}
for j, m in enumerate(s2["modes"]):
    ap = average_precision_score(flags[m], P2[:, j])
    out["stage2"][m] = round(ap, 4)
    print(m, "support", int(flags[m].sum()), "PR-AUC", round(ap, 4))

Path(A / "verified_numbers.json").write_text(json.dumps(out, indent=2))
print("\nSaved artifacts/verified_numbers.json -> paste its numbers into every file.")
