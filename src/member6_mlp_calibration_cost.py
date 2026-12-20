"""
Member 6 (Adel Mahmoud Mohamed Soliman) -- MLP vs. tree ensemble, probability calibration, and cost-optimal alarm threshold (t*).
Dataset: AI4I 2020 (cleaned_data.csv, Member 2 — Ali Hisham Amera). Split: stratified 80:20, random_state=42.
Features: Member 4's (Ahmed Osama Mahmoud El-Sherbiny) physics features. Tree model: Member 5's (Islam Mahmoud Abdelrafe) CV-selected best (Random Forest, no resampling,
hyper-parameters from Table III). Test set is used ONLY for final evaluation.

Usage:  python src/member6_mlp_calibration_cost.py [output_dir]
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix, f1_score, recall_score, precision_recall_curve)
warnings.filterwarnings("ignore")

SEED = 42
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts")
OUT.mkdir(exist_ok=True)
FIGDIR = Path("figures")
FIGDIR.mkdir(exist_ok=True)
N_MLP_SEEDS = 5

# ---- Business cost assumptions (10:1 asymmetric cost ratio: $5,000 FN vs. $500 FP) ----
COST_FN = 5000.0   # missed failure: unplanned downtime + repair   [$]
COST_FP = 500.0    # false alarm: unnecessary inspection            [$]
# ---------------------------------------------------------------------------------------

# ============================== DATA (Member 2 split + Member 4 features) ===============
from physics_features import PhysicsFeatureEngineer

X_tr_df = pd.read_csv("data/processed/X_train.csv") if Path("data/processed/X_train.csv").exists() else pd.read_csv("X_train.csv")
X_te_df = pd.read_csv("data/processed/X_test.csv") if Path("data/processed/X_test.csv").exists() else pd.read_csv("X_test.csv")
y_tr = (pd.read_csv("data/processed/y_train.csv") if Path("data/processed/y_train.csv").exists() else pd.read_csv("y_train.csv")).squeeze().values
y_te = (pd.read_csv("data/processed/y_test.csv") if Path("data/processed/y_test.csv").exists() else pd.read_csv("y_test.csv")).squeeze().values

fe = PhysicsFeatureEngineer(drop_redundant_temp=False)
F_tr, F_te = fe.transform(X_tr_df), fe.transform(X_te_df)
for d in (F_tr, F_te):
    d["Type_L"] = (d["Type"] == "L").astype(float)
    d["Type_M"] = (d["Type"] == "M").astype(float)
    d.drop(columns=["Type"], inplace=True)
NUM8 = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]",
        "Tool wear [min]", "Thermal_Diff_K", "Mechanical_Power_W", "Overstrain_Index"]
FEATSETS = {  # same inputs as Member 5 (8 numeric + type) vs Member 4's VIF-pruned set
    "full (Member 5 inputs)": NUM8 + ["Type_L", "Type_M"],
    "VIF-pruned (Member 4)": [c for c in NUM8 if c != "Process temperature [K]"] + ["Type_L", "Type_M"]}
print(f"train {F_tr.shape}, failures {y_tr.sum()} ({y_tr.mean():.2%}) | test {F_te.shape}, failures {y_te.sum()} ({y_te.mean():.2%})")

# ============================== MODELS ===================================================
def mlp_factory(Xa, ya, Xb, seed):
    """Average of N_MLP_SEEDS MLPs (64-32). No early stopping: only ~270 failures in train."""
    sc = StandardScaler().fit(Xa); out = 0
    for s in range(N_MLP_SEEDS):
        m = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed * 100 + s).fit(sc.transform(Xa), ya)
        out = out + m.predict_proba(sc.transform(Xb))[:, 1]
    return out / N_MLP_SEEDS

def rf_factory(Xa, ya, Xb, seed):
    """Member 5's CV-selected best config (Table III): RF, no resampling."""
    rf = RandomForestClassifier(n_estimators=250, max_depth=10, min_samples_leaf=1, max_features=0.5,
                                random_state=SEED, n_jobs=-1).fit(Xa, ya)
    return rf.predict_proba(Xb)[:, 1]

SKF = StratifiedKFold(5, shuffle=True, random_state=SEED)
def oof_probs(factory, X, y):
    o = np.zeros(len(y))
    for k, (a, b) in enumerate(SKF.split(X, y)):
        o[b] = factory(X[a], y[a], X[b], SEED + k)
    return o

# ---- choose MLP feature set by OOF PR-AUC on TRAIN only
mlp_oof = {}
for name, cols in FEATSETS.items():
    mlp_oof[name] = oof_probs(mlp_factory, F_tr[cols].values, y_tr)
mlp_ap = {n: average_precision_score(y_tr, p) for n, p in mlp_oof.items()}
MLP_SET = max(mlp_ap, key=mlp_ap.get)
print("MLP feature set OOF PR-AUC (train):", {k: round(v, 4) for k, v in mlp_ap.items()}, "-> chosen:", MLP_SET)
RF_COLS = FEATSETS["full (Member 5 inputs)"]

models = {
    "MLP": dict(cols=FEATSETS[MLP_SET], factory=mlp_factory, oof=mlp_oof[MLP_SET]),
    "Random Forest (Member 5)": dict(cols=RF_COLS, factory=rf_factory, oof=oof_probs(rf_factory, F_tr[RF_COLS].values, y_tr)),
}

# ============================== CALIBRATION =============================================
def _logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).reshape(-1, 1)
class Platt:
    def fit(self, p, y): self.m = LogisticRegression(C=1e6).fit(_logit(p), y); return self
    def predict(self, p): return self.m.predict_proba(_logit(p))[:, 1]
class Iso:
    def fit(self, p, y): self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y); return self
    def predict(self, p): return self.m.predict(p)
class Ident:
    def fit(self, p, y): return self
    def predict(self, p): return p
CALS = {"none": Ident, "platt": Platt, "isotonic": Iso}

def pick_calibrator(oof, y):
    """Calibration is always applied. Platt (smooth, monotone, stable with ~270 positives) is the default;
    isotonic is used only if its cross-fitted Brier score (train OOF only) is >5% better. 'none' is reported as reference."""
    score = {}
    for n, C in CALS.items():
        pred = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(oof.reshape(-1, 1), y):
            pred[b] = C().fit(oof[a], y[a]).predict(oof[b])
        score[n] = brier_score_loss(y, pred)
    return ("isotonic" if score["isotonic"] < 0.95 * score["platt"] else "platt"), score

# ============================== COST / THRESHOLD ========================================
GRID = np.linspace(0.01, 0.99, 197)
def cost(y, p, t, cfn=COST_FN, cfp=COST_FP):
    pred = p >= t; return cfn * np.sum((y == 1) & ~pred) + cfp * np.sum((y == 0) & pred)
def best_t(y, p, cfn=COST_FN, cfp=COST_FP):
    c = np.array([cost(y, p, t, cfn, cfp) for t in GRID]); return float(GRID[np.argmin(c)]), c
def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); tot = 0
    for lo, hi in zip(e[:-1], e[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any(): tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return tot
rng = np.random.default_rng(SEED)
BOOT = [rng.integers(0, len(y_te), len(y_te)) for _ in range(1000)]

rows, metrics, sens_rows, curves = [], {}, [], {}
for name, M in models.items():
    Xa, Xb = F_tr[M["cols"]].values, F_te[M["cols"]].values
    cal_name, cal_scores = pick_calibrator(M["oof"], y_tr)
    cal = CALS[cal_name]().fit(M["oof"], y_tr)
    t_star, cost_oof = best_t(y_tr, cal.predict(M["oof"]))         # threshold chosen on TRAIN OOF only
    p_raw = M["factory"](Xa, y_tr, Xb, SEED); p_cal = cal.predict(p_raw)
    curves[name] = dict(raw=p_raw, cal=p_cal, t=t_star, cost_oof=cost_oof, cal_name=cal_name)

    c50, cst = cost(y_te, p_cal, 0.5), cost(y_te, p_cal, t_star)
    sav = [cost(y_te[i], p_cal[i], 0.5) - cost(y_te[i], p_cal[i], t_star) for i in BOOT]
    ap_boot = [average_precision_score(y_te[i], p_raw[i]) for i in BOOT]
    for label, t in [("0.50", 0.5), ("t*", t_star)]:
        pred = (p_cal >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        rows.append(dict(model=name, threshold_setting=label, threshold=round(t, 3), TP=tp, FP=fp, FN=fn, TN=tn,
                         recall=round(recall_score(y_te, pred), 3), precision=round(tp / max(tp + fp, 1), 3),
                         f1=round(f1_score(y_te, pred), 3), total_cost=cost(y_te, p_cal, t)))
    metrics[name] = dict(calibrator=cal_name, calibrator_cv_brier={k: round(v, 5) for k, v in cal_scores.items()},
        t_star=t_star, pr_auc=average_precision_score(y_te, p_raw),
        pr_auc_ci95=[float(np.percentile(ap_boot, 2.5)), float(np.percentile(ap_boot, 97.5))],
        roc_auc=roc_auc_score(y_te, p_raw), brier_raw=brier_score_loss(y_te, p_raw), brier_cal=brier_score_loss(y_te, p_cal),
        ece_raw=ece(y_te, p_raw), ece_cal=ece(y_te, p_cal), cost_at_0_50=c50, cost_at_t_star=cst,
        saving=c50 - cst, saving_pct=100 * (c50 - cst) / c50, saving_ci95=[float(np.percentile(sav, 2.5)), float(np.percentile(sav, 97.5))],
        saving_per_10000_machines=(c50 - cst) * 10000 / len(y_te))
    for ratio in [5, 10, 20, 50]:  # sensitivity to the (assumed) cost ratio, t* re-optimised on train OOF each time
        cfn = COST_FP * ratio; t_r, _ = best_t(y_tr, cal.predict(M["oof"]), cfn, COST_FP)
        a, b = cost(y_te, p_cal, 0.5, cfn, COST_FP), cost(y_te, p_cal, t_r, cfn, COST_FP)
        sens_rows.append(dict(model=name, cost_ratio_FN_to_FP=ratio, t_star=round(t_r, 3), cost_at_0_50=a,
                              cost_at_t_star=b, saving=a - b, saving_pct=round(100 * (a - b) / a, 1)))

metrics["_setup"] = dict(n_test=len(y_te), n_test_failures=int(y_te.sum()), cost_fn=COST_FN, cost_fp=COST_FP,
    theoretical_t=COST_FP / (COST_FP + COST_FN), cost_if_no_model=COST_FN * int(y_te.sum()), mlp_feature_set=MLP_SET,
    mlp_oof_pr_auc=mlp_ap, n_mlp_seeds=N_MLP_SEEDS)
pd.DataFrame(rows).to_csv(OUT / "cost_comparison.csv", index=False)
pd.DataFrame(sens_rows).to_csv(OUT / "cost_sensitivity.csv", index=False)
json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2, default=float)
print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(sens_rows).to_string(index=False))
print(json.dumps(metrics, indent=2, default=float))

# ============================== FIGURES (team palette) ===================================
C1, C2, C3 = "#2B7A9B", "#CC4452", "#444444"; COL = {"MLP": C2, "Random Forest (Member 5)": C1}
def style(ax):
    for s in ax.spines.values(): s.set_color("#CCCCCC")
    ax.grid(True, color="#E0E0E0"); ax.set_axisbelow(True); ax.tick_params(length=0)

fig, ax = plt.subplots(figsize=(6.4, 4.9))
for n, c in curves.items():
    pr, rc, _ = precision_recall_curve(y_te, c["raw"]); m = metrics[n]
    ax.plot(rc, pr, color=COL[n], lw=2, label=f"{n}  AP={m['pr_auc']:.3f} [{m['pr_auc_ci95'][0]:.2f}, {m['pr_auc_ci95'][1]:.2f}]")
ax.axhline(y_te.mean(), color=C3, ls="--", lw=1, label=f"No-skill ({y_te.mean():.3f})")
ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve (test set)", xlim=(0, 1), ylim=(0, 1.03))
ax.legend(frameon=False, fontsize=8, loc="lower left"); style(ax); fig.tight_layout(); fig.savefig(FIGDIR / "fig6_pr_curve.png", dpi=300); plt.close(fig)

def cal_pts(y, p, minn=8):
    e = np.linspace(0, 1, 11); xs, ys = [], []
    for lo, hi in zip(e[:-1], e[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.sum() >= minn: xs.append(p[m].mean()); ys.append(y[m].mean())
    return xs, ys
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, (n, c) in zip(axes, curves.items()):
    ax.plot([0, 1], [0, 1], color=C3, ls="--", lw=1, label="Perfect calibration")
    for key, lab, col in [("raw", f"raw (ECE={metrics[n]['ece_raw']:.3f})", C1), ("cal", f"{c['cal_name']} (ECE={metrics[n]['ece_cal']:.3f})", C2)]:
        xs, ys = cal_pts(y_te, c[key]); ax.plot(xs, ys, "o-", color=col, lw=2, label=lab)
    ax.set(xlabel="Mean predicted probability", title=n, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.legend(frameon=False, fontsize=8, loc="upper left"); style(ax)
axes[0].set_ylabel("Observed failure fraction"); fig.suptitle("Calibration curves (test set; bins with >= 8 machines)", y=1.0)
fig.tight_layout(); fig.savefig(FIGDIR / "fig7_calibration_curve.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.6, 4.9))
for n, c in curves.items():
    ct = np.array([cost(y_te, c["cal"], t) for t in GRID]) / 1000
    ax.plot(GRID, ct, color=COL[n], lw=2, label=f"{n}")
    ax.plot(c["t"], cost(y_te, c["cal"], c["t"]) / 1000, "o", color=COL[n], ms=8, mec="black")
    ax.plot(0.5, cost(y_te, c["cal"], 0.5) / 1000, "s", color=COL[n], ms=7, mec="black")
ax.axvline(0.5, color=C3, ls="--", lw=1, label="default 0.50 (squares)")
ax.set(xlabel="Alarm threshold", ylabel="Total maintenance cost on test ($ thousands)", title="Cost vs. alarm threshold (circles = t*)", ylim=(0, 260))
ax.legend(frameon=False, fontsize=8); style(ax); fig.tight_layout(); fig.savefig(FIGDIR / "fig8_cost_vs_threshold.png", dpi=300); plt.close(fig)
