"""
train_unified_cascade.py
Rebuilds the deployable artifacts of the two-stage system from the frozen split:

  artifacts/stage1_rf_calibrated.joblib   (RF + OOF Platt calibrator + t*)
  artifacts/stage2_fault_diagnosis.joblib (One-vs-Rest RF per failure mode)
  artifacts/complete_system_metrics.json  (every headline number, recomputed)

Stage 1 follows the exact protocol of Member 5 / Member 6:
  RF(250 trees, max_depth=10, max_features=0.5, no resampling), 5-fold OOF
  probabilities on TRAIN only -> Platt on logit(p) -> t* by minimising OOF cost
  (C_FN = $5,000, C_FP = $500). The test set is touched once, for evaluation.

Stage 2: if artifacts/stage2_fault_diagnosis.joblib already exists and loads, it
is kept (so the published Stage-2 numbers stay valid). Otherwise it is trained
here. Force a retrain with:  python src/train_unified_cascade.py --retrain-stage2

Run from the repo root:  python src/train_unified_cascade.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from platt import PlattCalibrator  # noqa: E402
from unified_cascade_pipeline import engineer_features  # noqa: E402

SEED, C_FN, C_FP, WEAR_LIMIT = 42, 5000.0, 500.0, 200.0
MODES = ["HDF", "PWF", "OSF", "TWF", "RNF"]
NATURE = {"HDF": "Deterministic", "PWF": "Deterministic", "OSF": "Deterministic",
          "TWF": "Stochastic Boundary", "RNF": "Pure Random Noise"}
D, A = Path("data/processed"), Path("artifacts")
A.mkdir(exist_ok=True)
RETRAIN_S2 = "--retrain-stage2" in sys.argv

Xtr_raw, Xte_raw = pd.read_csv(D / "X_train.csv"), pd.read_csv(D / "X_test.csv")
ytr = pd.read_csv(D / "y_train.csv").squeeze().values
yte = pd.read_csv(D / "y_test.csv").squeeze().values
ftr, fte = pd.read_csv(D / "failure_flags_train.csv"), pd.read_csv(D / "failure_flags_test.csv")
Ftr, Fte = engineer_features(Xtr_raw), engineer_features(Xte_raw)


def cost(y, pred):
    return float(C_FN * np.sum((y == 1) & ~pred) + C_FP * np.sum((y == 0) & pred))


def confusion(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred.astype(int)).ravel()
    return int(tp), int(fp), int(fn), int(tn)


# ------------------------------------------------------------------ Stage 1
def make_rf():
    return RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=1,
                                  max_features=0.5, random_state=SEED, n_jobs=-1)


oof = np.zeros(len(ytr))
for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Ftr, ytr):
    oof[b] = make_rf().fit(Ftr.iloc[a], ytr[a]).predict_proba(Ftr.iloc[b])[:, 1]

calibrator = PlattCalibrator().fit(oof, ytr)
oof_cal = calibrator.predict(oof)
grid = np.linspace(0.01, 0.99, 197)
t_star = float(grid[np.argmin([cost(ytr, oof_cal >= t) for t in grid])])
print(f"t* (OOF cost-optimal) = {t_star:.3f}   (paper value: 0.23)")

rf = make_rf().fit(Ftr, ytr)
raw = rf.predict_proba(Fte)[:, 1]
cal = calibrator.predict(raw)
alarm = cal >= t_star
tp, fp, fn, tn = confusion(yte, alarm)
base_cost = float(C_FN * yte.sum())
s1_cost = float(C_FN * fn + C_FP * fp)
joblib.dump({"model": rf, "calibrator": calibrator, "threshold": t_star,
             "version": "RF-Physics-Platt-v1.0"}, A / "stage1_rf_calibrated.joblib")

# ------------------------------------------------------- Hybrid preventive guardrail
wear = Xte_raw["Tool wear [min]"].values >= WEAR_LIMIT
hyb = alarm | wear
htp, hfp, hfn, htn = confusion(yte, hyb)
twf_caught = int(((fte["TWF"].values == 1) & hyb).sum())

# ------------------------------------------------------------------ Stage 2
prev_metrics = {}
if (A / "complete_system_metrics.json").exists():
    old = json.loads((A / "complete_system_metrics.json").read_text())
    prev_metrics = {r["Failure_Mode"]: r for r in old.get("stage2_fault_diagnosis", [])}

s2, cv_pr = None, {}
s2_path = A / "stage2_fault_diagnosis.joblib"
if s2_path.exists() and not RETRAIN_S2:
    try:
        s2 = joblib.load(s2_path)
        print("Stage 2: kept existing artifact.")
    except Exception as e:  # sklearn version mismatch etc.
        print("Stage 2: existing artifact could not be loaded ->", type(e).__name__, "-> retraining")

if s2 is None:
    def make_s2():
        return OneVsRestClassifier(RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1))
    Y2 = ftr[MODES].values
    oof2 = np.zeros(Y2.shape)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Ftr, ytr):
        oof2[b] = make_s2().fit(Ftr.iloc[a], Y2[a]).predict_proba(Ftr.iloc[b])
    ths = {}
    for j, m in enumerate(MODES):
        best = (0.0, 0.5)
        for t in np.arange(0.05, 0.96, 0.01):
            p = oof2[:, j] >= t
            tp_, fp_, fn_ = (int(((Y2[:, j] == 1) & p).sum()), int(((Y2[:, j] == 0) & p).sum()),
                             int(((Y2[:, j] == 1) & ~p).sum()))
            f1 = 2 * tp_ / max(2 * tp_ + fp_ + fn_, 1)
            if f1 > best[0]:
                best = (f1, float(round(t, 2)))
        ths[m] = best[1]
        cv_pr[m] = round(float(average_precision_score(Y2[:, j], oof2[:, j])), 4)
    s2 = {"model": make_s2().fit(Ftr, Y2), "modes": MODES, "thresholds": ths}
    joblib.dump(s2, s2_path)
    print("Stage 2: trained and saved.")

P2 = s2["model"].predict_proba(Fte)
rows = []
for j, m in enumerate(s2["modes"]):
    t, yt = s2["thresholds"][m], fte[m].values
    p = P2[:, j] >= t
    tp_, fp_, fn_ = int(((yt == 1) & p).sum()), int(((yt == 0) & p).sum()), int(((yt == 1) & ~p).sum())
    prec, rec = tp_ / max(tp_ + fp_, 1), tp_ / max(tp_ + fn_, 1)
    rows.append({
        "Failure_Mode": m, "Physical_Nature": NATURE[m],
        "Train_Support": int(ftr[m].sum()), "Test_Support": int(yt.sum()),
        "OOF_Threshold": t,
        "CV_PR_AUC": cv_pr.get(m, prev_metrics.get(m, {}).get("CV_PR_AUC")),
        "Test_PR_AUC": round(float(average_precision_score(yt, P2[:, j])), 4),
        "Test_ROC_AUC": round(float(roc_auc_score(yt, P2[:, j])), 4),
        "Test_Precision": round(prec, 4), "Test_Recall": round(rec, 4),
        "Test_F1": round(2 * prec * rec / max(prec + rec, 1e-12), 4)})

# ------------------------------------------------------------- Cascade routing
tp_idx = np.where(alarm & (yte == 1))[0]
top1_ok = exact_ok = n_eval = 0
for i in tp_idx:
    true_modes = {m for m in s2["modes"] if fte[m].values[i] == 1}
    if not true_modes:
        continue
    n_eval += 1
    pred = {m for j, m in enumerate(s2["modes"]) if P2[i, j] >= s2["thresholds"][m]}
    if not pred:
        pred = {s2["modes"][int(np.argmax(P2[i]))]}
    top1_ok += s2["modes"][int(np.argmax(P2[i]))] in true_modes
    exact_ok += pred == true_modes

metrics = {
    "stage1_binary": {
        "model": "RF-Physics-Platt-v1.0", "t_star": t_star,
        "pr_auc": round(float(average_precision_score(yte, raw)), 5),
        "roc_auc": round(float(roc_auc_score(yte, raw)), 5),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "maintenance_cost_usd": s1_cost, "baseline_no_model_cost_usd": base_cost,
        "net_savings_usd": base_cost - s1_cost},
    "hybrid_preventive_guardrail": {
        "rule": f"Stage1_Alarm (p >= {t_star}) OR Preventive_Tool_Check (Tool_wear >= {int(WEAR_LIMIT)} min)",
        "TP": htp, "FP": hfp, "FN": hfn, "TN": htn,
        "overall_failure_recall": round(htp / (htp + hfn), 4), "twf_caught_total": twf_caught},
    "stage2_fault_diagnosis": rows,
    "two_stage_cascade_routing": {
        "stage1_true_positives": int(len(tp_idx)), "evaluated_with_known_mode": int(n_eval),
        "primary_root_cause_accuracy_pct": round(100 * top1_ok / max(n_eval, 1), 2),
        "exact_multilabel_match_pct": round(100 * exact_ok / max(n_eval, 1), 2)}}
(A / "complete_system_metrics.json").write_text(json.dumps(metrics, indent=2))

print("\nStage 1 @ t*: TP/FP/FN/TN =", tp, fp, fn, tn, "| cost $%d | saving vs no model %.2f%%"
      % (s1_cost, 100 * (base_cost - s1_cost) / base_cost))
print("Hybrid: TP/FP/FN/TN =", htp, hfp, hfn, htn, "| recall %.1f%% (%d/%d) | TWF caught %d"
      % (100 * htp / (htp + hfn), htp, htp + hfn, twf_caught))
print("Cascade:", metrics["two_stage_cascade_routing"])
print("\nPaste into README / paper:")
print(f"  Stage-1 capture {tp}/{tp+fn} ({100*tp/(tp+fn):.1f}%) -> hybrid {htp}/{htp+hfn} ({100*htp/(htp+hfn):.1f}%)")
print("Saved artifacts/complete_system_metrics.json")
