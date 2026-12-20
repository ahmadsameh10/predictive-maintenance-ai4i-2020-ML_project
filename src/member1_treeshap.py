"""
member1_treeshap.py
Member 1 (Ahmad Sameh Talaat Abdelhadi): Explainable AI (TreeSHAP), Multicollinearity-Aware Attribution,
and Production Audit Log for AI4I 2020 Predictive Maintenance.

Integrates:
  - Member 2 (Ali Hisham Amera): Leakage-free stratified 80:20 split (X_train.csv, X_test.csv)
  - Member 4 (Ahmed Osama Mahmoud El-Sherbiny): Physics-informed features (Thermal_Diff_K, Mechanical_Power_W, Overstrain_Index)
  - Member 5 (Islam Mahmoud Abdelrafe): CV-selected Random Forest (250 trees, max_depth=10, max_features=0.5, no resampling)
  - Member 6 (Adel Mahmoud Mohamed Soliman): Out-of-fold Platt probability calibration & cost-optimal threshold (t* = 0.23)
"""

import json
import time
from datetime import datetime, timezone
from math import factorial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from physics_features import PhysicsFeatureEngineer

SEED = 42
T_STAR = 0.23
COST_FN = 5000.0
COST_FP = 500.0
MODEL_VERSION = "RF-Physics-Platt-v1.0"

FEAT_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Thermal_Diff_K",
    "Mechanical_Power_W",
    "Overstrain_Index",
    "Type_L",
    "Type_M",
]

SHORT_NAMES = {
    "Air temperature [K]": "Air Temp [K]",
    "Process temperature [K]": "Process Temp [K]",
    "Rotational speed [rpm]": "Rotational Speed [rpm]",
    "Torque [Nm]": "Torque [Nm]",
    "Tool wear [min]": "Tool Wear [min]",
    "Thermal_Diff_K": "Thermal Diff (ΔT) [K]",
    "Mechanical_Power_W": "Mechanical Power (P) [W]",
    "Overstrain_Index": "Overstrain Index (OS)",
    "Type_L": "Quality Grade: L",
    "Type_M": "Quality Grade: M",
}


def prepare_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    fe = PhysicsFeatureEngineer(drop_redundant_temp=False)
    df = fe.transform(df_raw)
    df["Type_L"] = (df["Type"] == "L").astype(float)
    df["Type_M"] = (df["Type"] == "M").astype(float)
    df.drop(columns=["Type"], inplace=True)
    return df[FEAT_COLS]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


class PlattCalibrator:
    def fit(self, p_raw: np.ndarray, y: np.ndarray):
        self.lr = LogisticRegression(C=1e6).fit(_logit(p_raw), y)
        return self

    def predict(self, p_raw: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(_logit(p_raw))[:, 1]


# ==============================================================================
# Exact Path-Dependent TreeSHAP Engine (Lundberg et al., 2020, Algorithm 2)
# Uses `shap.TreeExplainer` if installed; otherwise runs exact NumPy engine
# verified to < 1e-15 additivity error against RandomForest predict_proba.
# ==============================================================================
class ExactTreeSHAPExplainer:
    def __init__(self, rf_model: RandomForestClassifier):
        self.rf = rf_model
        max_d = max(est.tree_.max_depth for est in rf_model.estimators_) + 3
        self.W = np.zeros((max_d, max_d), dtype=np.float64)
        for d in range(1, max_d):
            for k in range(d):
                self.W[d, k] = (factorial(k) * factorial(d - k - 1)) / factorial(d)

    @staticmethod
    def _extend(path_feats, path_pz, path_po, path_w, pz, po, fi):
        d = len(path_feats)
        new_feats = path_feats + [fi]
        new_pz = path_pz + [pz]
        new_po = path_po + [po]
        new_w = np.zeros(d + 2, dtype=np.float64)
        new_w[0] = path_w[0] * pz
        for i in range(1, d + 1):
            new_w[i] = path_w[i] * pz + path_w[i - 1] * po
        new_w[d + 1] = path_w[d] * po
        return new_feats, new_pz, new_po, new_w

    @staticmethod
    def _unwind(path_feats, path_pz, path_po, path_w, idx):
        d = len(path_feats) - 1
        pz = path_pz[idx]
        po = path_po[idx]
        rem_feats = path_feats[:idx] + path_feats[idx + 1:]
        rem_pz = path_pz[:idx] + path_pz[idx + 1:]
        rem_po = path_po[:idx] + path_po[idx + 1:]
        rem_w = np.zeros(d + 1, dtype=np.float64)
        if po != 0.0:
            rem_w[d] = path_w[d + 1] / po
            for i in range(d - 1, -1, -1):
                rem_w[i] = (path_w[i + 1] - rem_w[i + 1] * pz) / po
        else:
            rem_w[0] = path_w[0] / pz
            for i in range(1, d + 1):
                rem_w[i] = (path_w[i] - rem_w[i - 1] * po) / pz
        return rem_feats, rem_pz, rem_po, rem_w

    def _unwound_sum(self, path_feats, path_pz, path_po, path_w, idx) -> float:
        _, _, _, rem_w = self._unwind(path_feats, path_pz, path_po, path_w, idx)
        d_full = len(path_feats)
        return float(np.dot(rem_w, self.W[d_full, :d_full]))

    def shap_values(self, X: np.ndarray):
        try:
            import shap
            explainer = shap.TreeExplainer(self.rf)
            sv = explainer.shap_values(X)
            if isinstance(sv, list):
                return float(explainer.expected_value[1]), np.asarray(sv[1], dtype=np.float64)
            if sv.ndim == 3:
                return float(explainer.expected_value[1]), np.asarray(sv[:, :, 1], dtype=np.float64)
            return float(explainer.expected_value), np.asarray(sv, dtype=np.float64)
        except ImportError:
            pass

        N, M = X.shape
        phi_total = np.zeros((N, M), dtype=np.float64)
        base_total = 0.0
        n_trees = len(self.rf.estimators_)

        for est in self.rf.estimators_:
            tree = est.tree_
            children_left = tree.children_left
            children_right = tree.children_right
            feature = tree.feature
            threshold = tree.threshold
            values = tree.value[:, 0, 1] / tree.value[:, 0].sum(axis=1)
            n_samples = tree.weighted_n_node_samples
            base_total += float(values[0])

            def recurse(node, rows, path_feats, path_pz, path_po, path_w, pz, po, fi):
                if len(rows) == 0:
                    return
                if fi >= 0:
                    path_feats, path_pz, path_po, path_w = self._extend(
                        path_feats, path_pz, path_po, path_w, pz, po, fi
                    )
                left = children_left[node]
                right = children_right[node]
                if left == -1:
                    d = len(path_feats)
                    v = values[node]
                    for i in range(d):
                        s = self._unwound_sum(path_feats, path_pz, path_po, path_w, i)
                        phi_total[rows, path_feats[i]] += v * (path_po[i] - path_pz[i]) * s
                    return

                f_split = feature[node]
                t_split = threshold[node]
                go_left = X[rows, f_split] <= t_split
                rows_left = rows[go_left]
                rows_right = rows[~go_left]

                iz, io = 1.0, 1.0
                if f_split in path_feats:
                    prev_idx = path_feats.index(f_split)
                    iz = path_pz[prev_idx]
                    io = path_po[prev_idx]
                    path_feats, path_pz, path_po, path_w = self._unwind(
                        path_feats, path_pz, path_po, path_w, prev_idx
                    )

                n_node = n_samples[node]
                n_l = n_samples[left]
                n_r = n_samples[right]

                recurse(left, rows_left, path_feats, path_pz, path_po, path_w, iz * (n_l / n_node), io * 1.0, f_split)
                recurse(right, rows_left, path_feats, path_pz, path_po, path_w, iz * (n_r / n_node), io * 0.0, f_split)
                recurse(right, rows_right, path_feats, path_pz, path_po, path_w, iz * (n_r / n_node), io * 1.0, f_split)
                recurse(left, rows_right, path_feats, path_pz, path_po, path_w, iz * (n_l / n_node), io * 0.0, f_split)

            recurse(0, np.arange(N), [], [], [], np.array([1.0]), 1.0, 1.0, -1)

        return base_total / n_trees, phi_total / n_trees


# ==============================================================================
# Production Inference + Audit Log Function
# ==============================================================================
def predict_and_audit(
    row_dict: dict,
    rf_model: RandomForestClassifier,
    calibrator: PlattCalibrator,
    explainer: ExactTreeSHAPExplainer,
    threshold: float = T_STAR,
    machine_id: str = "M-UNKNOWN",
) -> dict:
    df_in = pd.DataFrame([row_dict])
    X_row_df = prepare_features(df_in)
    X_row = X_row_df.values

    p_raw = float(rf_model.predict_proba(X_row)[0, 1])
    p_cal = float(calibrator.predict(np.array([p_raw]))[0])
    alarm = bool(p_cal >= threshold)

    base_val, phi = explainer.shap_values(X_row)
    phi_row = phi[0]

    ranked_idx = np.argsort(np.abs(phi_row))[::-1]
    top_drivers = []
    for idx in ranked_idx[:3]:
        fname = FEAT_COLS[idx]
        top_drivers.append({
            "feature": fname,
            "label": SHORT_NAMES[fname],
            "value": round(float(X_row_df.iloc[0, idx]), 3),
            "shap_contribution": round(float(phi_row[idx]), 5),
            "direction": "increases_risk" if phi_row[idx] >= 0 else "reduces_risk",
        })

    pos_drivers = [d for d in top_drivers if d["shap_contribution"] > 0]
    if not alarm:
        action = "NORMAL_OPERATION: Continue routine telemetry monitoring."
    elif pos_drivers:
        lead = pos_drivers[0]["feature"]
        if lead in ("Thermal_Diff_K", "Air temperature [K]", "Process temperature [K]"):
            action = "MAINTENANCE_ALERT [HDF-Check]: Inspect cooling system & convective heat dissipation."
        elif lead in ("Mechanical_Power_W", "Rotational speed [rpm]"):
            action = "MAINTENANCE_ALERT [PWF-Check]: Inspect spindle power draw, drive load & torque-speed envelope."
        elif lead in ("Overstrain_Index", "Torque [Nm]", "Tool wear [min]"):
            action = "MAINTENANCE_ALERT [OSF/TWF-Check]: Inspect cutting tool wear & reduce mechanical torque load."
        else:
            action = "MAINTENANCE_ALERT: General mechanical & thermal inspection required."
    else:
        action = "MAINTENANCE_ALERT: Threshold exceeded; perform comprehensive inspection."

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "machine_id": machine_id,
        "raw_probability": round(p_raw, 5),
        "calibrated_probability": round(p_cal, 5),
        "decision_threshold_t_star": threshold,
        "alarm_triggered": alarm,
        "recommended_action": action,
        "shap_base_value": round(float(base_val), 5),
        "top_3_physical_drivers": top_drivers,
    }


def main():
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)
    X_tr_raw = pd.read_csv("data/processed/X_train.csv")
    X_te_raw = pd.read_csv("data/processed/X_test.csv")
    y_tr = pd.read_csv("data/processed/y_train.csv").squeeze().values
    y_te = pd.read_csv("data/processed/y_test.csv").squeeze().values
    flags_te = pd.read_csv("data/processed/failure_flags_test.csv")

    X_tr_df = prepare_features(X_tr_raw)
    X_te_df = prepare_features(X_te_raw)
    X_tr = X_tr_df.values
    X_te = X_te_df.values

    # 1. Fit OOF Platt Calibrator (Member 6 protocol) + Final Random Forest (Member 5 winning config)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof_rf = np.zeros(len(y_tr))
    for tr_idx, va_idx in skf.split(X_tr, y_tr):
        m_fold = RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=1, max_features=0.5,
            random_state=SEED, n_jobs=-1
        ).fit(X_tr[tr_idx], y_tr[tr_idx])
        oof_rf[va_idx] = m_fold.predict_proba(X_tr[va_idx])[:, 1]

    calibrator = PlattCalibrator().fit(oof_rf, y_tr)

    rf_final = RandomForestClassifier(
        n_estimators=250, max_depth=10, min_samples_leaf=1, max_features=0.5,
        random_state=SEED, n_jobs=-1
    ).fit(X_tr, y_tr)

    p_raw_te = rf_final.predict_proba(X_te)[:, 1]
    p_cal_te = calibrator.predict(p_raw_te)
    y_pred_te = (p_cal_te >= T_STAR).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, y_pred_te).ravel()

    # 2. Compute exact TreeSHAP on X_test
    t0 = time.time()
    explainer = ExactTreeSHAPExplainer(rf_final)
    base_val, shap_te = explainer.shap_values(X_te)
    elapsed = time.time() - t0
    max_additivity_err = float(np.max(np.abs((base_val + shap_te.sum(axis=1)) - p_raw_te)))

    # 3. Compare Global Importances: TreeSHAP vs Permutation Importance (PR-AUC) vs Gini Impurity
    perm_res = permutation_importance(
        rf_final, X_te, y_te, scoring="average_precision", n_repeats=30, random_state=SEED, n_jobs=-1
    )
    mean_abs_shap = np.mean(np.abs(shap_te), axis=0)
    mean_signed_shap = np.mean(shap_te, axis=0)
    gini_imp = rf_final.feature_importances_

    imp_df = pd.DataFrame({
        "feature": FEAT_COLS,
        "label": [SHORT_NAMES[c] for c in FEAT_COLS],
        "mean_abs_shap": mean_abs_shap,
        "shap_share_pct": 100.0 * mean_abs_shap / mean_abs_shap.sum(),
        "mean_signed_shap": mean_signed_shap,
        "perm_importance_prauc": perm_res.importances_mean,
        "perm_importance_std": perm_res.importances_std,
        "gini_importance": gini_imp,
    }).sort_values("mean_abs_shap", ascending=False)
    imp_df.to_csv(out_dir / "member1_feature_importance.csv", index=False)

    # 4. Multicollinearity-Aware Grouped TreeSHAP (Additivity across coupled physical channels)
    groups = {
        "Mechanical Load & Power\n(Torque + P + OS)": ["Torque [Nm]", "Mechanical_Power_W", "Overstrain_Index"],
        "Thermal Dissipation\n(ΔT + Air Temp + Process Temp)": ["Thermal_Diff_K", "Air temperature [K]", "Process temperature [K]"],
        "Spindle Kinematics\n(Rotational Speed)": ["Rotational speed [rpm]"],
        "Cumulative Tool Wear\n(Tool Wear)": ["Tool wear [min]"],
        "Product Quality Grade\n(Type L + Type M)": ["Type_L", "Type_M"],
    }
    group_rows = []
    for gname, cols in groups.items():
        idxs = [FEAT_COLS.index(c) for c in cols]
        g_shap = shap_te[:, idxs].sum(axis=1)
        g_mean_abs = float(np.mean(np.abs(g_shap)))
        group_rows.append({
            "group": gname.replace("\n", " "),
            "group_plot": gname,
            "n_features": len(cols),
            "grouped_mean_abs_shap": g_mean_abs,
            "sum_individual_mean_abs_shap": float(mean_abs_shap[idxs].sum()),
        })
    group_df = pd.DataFrame(group_rows).sort_values("grouped_mean_abs_shap", ascending=False)
    group_df["grouped_share_pct"] = 100.0 * group_df["grouped_mean_abs_shap"] / group_df["grouped_mean_abs_shap"].sum()
    group_df.to_csv(out_dir / "member1_grouped_shap.csv", index=False)

    # 5. Select representative True Positive (TP) and False Negative (FN - TWF) case studies
    tp_indices = np.where((y_te == 1) & (y_pred_te == 1))[0]
    tp_idx = int(tp_indices[np.argmax(p_cal_te[tp_indices])])

    fn_twf_indices = np.where(
        (y_te == 1) & (y_pred_te == 0) & (flags_te["TWF"].values == 1)
    )[0]
    fn_idx = int(fn_twf_indices[0])

    # 6. Generate Audit Log for all 2,000 test observations & export sample JSON records
    audit_records = []
    for i in range(len(X_te)):
        phi_i = shap_te[i]
        top3 = np.argsort(np.abs(phi_i))[::-1][:3]
        drivers_str = "; ".join(
            f"{SHORT_NAMES[FEAT_COLS[j]]}={X_te_df.iloc[i, j]:.2f} (SHAP={phi_i[j]:+.4f})"
            for j in top3
        )
        audit_records.append({
            "test_row_idx": i,
            "model_version": MODEL_VERSION,
            "true_failure": int(y_te[i]),
            "raw_prob": round(float(p_raw_te[i]), 5),
            "calibrated_prob": round(float(p_cal_te[i]), 5),
            "threshold_t_star": T_STAR,
            "alarm_triggered": int(y_pred_te[i]),
            "outcome": (
                "TP" if (y_te[i] == 1 and y_pred_te[i] == 1)
                else "FP" if (y_te[i] == 0 and y_pred_te[i] == 1)
                else "FN" if (y_te[i] == 1 and y_pred_te[i] == 0)
                else "TN"
            ),
            "top_3_shap_drivers": drivers_str,
        })
    audit_df = pd.DataFrame(audit_records)
    audit_df.to_csv(out_dir / "audit_log_test.csv", index=False)

    sample_audits = [
        predict_and_audit(X_te_raw.iloc[tp_idx].to_dict(), rf_final, calibrator, explainer, T_STAR, f"TEST-{tp_idx:04d}"),
        predict_and_audit(X_te_raw.iloc[fn_idx].to_dict(), rf_final, calibrator, explainer, T_STAR, f"TEST-{fn_idx:04d}"),
        predict_and_audit(X_te_raw.iloc[0].to_dict(), rf_final, calibrator, explainer, T_STAR, "TEST-0000"),
    ]
    with open(out_dir / "audit_log_sample.json", "w", encoding="utf-8") as f:
        json.dump(sample_audits, f, indent=2)

    m1_summary = {
        "model_version": MODEL_VERSION,
        "n_test": int(len(y_te)),
        "n_test_failures": int(y_te.sum()),
        "pr_auc": round(float(average_precision_score(y_te, p_raw_te)), 5),
        "roc_auc": round(float(roc_auc_score(y_te, p_raw_te)), 5),
        "threshold_t_star": T_STAR,
        "confusion_matrix": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)},
        "total_cost_usd": float(fn * COST_FN + fp * COST_FP),
        "shap_base_value": round(float(base_val), 6),
        "shap_max_additivity_error": max_additivity_err,
        "shap_compute_seconds": round(elapsed, 2),
        "tp_case": {
            "test_idx": tp_idx,
            "raw_inputs": X_te_raw.iloc[tp_idx].to_dict(),
            "physics_features": {
                "Thermal_Diff_K": round(float(X_te_df.loc[tp_idx, "Thermal_Diff_K"]), 3),
                "Mechanical_Power_W": round(float(X_te_df.loc[tp_idx, "Mechanical_Power_W"]), 2),
                "Overstrain_Index": round(float(X_te_df.loc[tp_idx, "Overstrain_Index"]), 2),
            },
            "flags": {k: int(v) for k, v in flags_te.iloc[tp_idx].to_dict().items()},
            "raw_prob": round(float(p_raw_te[tp_idx]), 4),
            "cal_prob": round(float(p_cal_te[tp_idx]), 4),
            "shap_values": {FEAT_COLS[j]: round(float(shap_te[tp_idx, j]), 5) for j in range(len(FEAT_COLS))},
        },
        "fn_twf_case": {
            "test_idx": fn_idx,
            "raw_inputs": X_te_raw.iloc[fn_idx].to_dict(),
            "physics_features": {
                "Thermal_Diff_K": round(float(X_te_df.loc[fn_idx, "Thermal_Diff_K"]), 3),
                "Mechanical_Power_W": round(float(X_te_df.loc[fn_idx, "Mechanical_Power_W"]), 2),
                "Overstrain_Index": round(float(X_te_df.loc[fn_idx, "Overstrain_Index"]), 2),
            },
            "flags": {k: int(v) for k, v in flags_te.iloc[fn_idx].to_dict().items()},
            "raw_prob": round(float(p_raw_te[fn_idx]), 4),
            "cal_prob": round(float(p_cal_te[fn_idx]), 4),
            "shap_values": {FEAT_COLS[j]: round(float(shap_te[fn_idx, j]), 5) for j in range(len(FEAT_COLS))},
        },
    }
    with open(out_dir / "member1_shap_metrics.json", "w", encoding="utf-8") as f:
        json.dump(m1_summary, f, indent=2)

    # ==========================================================================
    # Publication-Grade Figures (Team Color Palette: #2B7A9B, #CC4452, #444444)
    # ==========================================================================
    C_BLUE = "#2B7A9B"
    C_RED = "#CC4452"
    C_DARK = "#333333"

    def clean_ax(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CCCCCC")
        ax.spines["bottom"].set_color("#CCCCCC")
        ax.grid(True, axis="x", color="#E5E5E5", linestyle="-", linewidth=0.7)
        ax.set_axisbelow(True)

    # --- Figure 9: Global TreeSHAP Beeswarm + Permutation Importance Comparison ---
    order = np.argsort(mean_abs_shap)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    rng = np.random.default_rng(SEED)
    cmap = plt.cm.coolwarm
    for pos, feat_idx in enumerate(order):
        vals = shap_te[:, feat_idx]
        fvals = X_te[:, feat_idx]
        lo, hi = np.percentile(fvals, 5), np.percentile(fvals, 95)
        norm_f = np.clip((fvals - lo) / (hi - lo + 1e-9), 0, 1)
        jitter = rng.normal(0, 0.11, size=len(vals))
        idx_sort = np.argsort(np.abs(vals))
        ax1.scatter(
            vals[idx_sort],
            np.full(len(vals), pos) + jitter[idx_sort],
            c=norm_f[idx_sort],
            cmap=cmap,
            s=9,
            alpha=0.65,
            edgecolors="none",
        )
    ax1.axvline(0.0, color=C_DARK, lw=1.0, ls="--")
    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels([SHORT_NAMES[FEAT_COLS[i]] for i in order], fontsize=9)
    ax1.set_xlabel("TreeSHAP value (impact on failure probability)", fontsize=9.5)
    ax1.set_title("(a) Global TreeSHAP Distribution (n = 2,000 test)", fontsize=10.5, fontweight="bold")
    clean_ax(ax1)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, pad=0.02, aspect=28)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value", fontsize=8.5)

    y_pos = np.arange(len(order))
    shap_norm = mean_abs_shap[order] / mean_abs_shap.sum() * 100.0
    perm_vals = np.maximum(perm_res.importances_mean[order], 0.0)
    perm_norm = perm_vals / (perm_vals.sum() + 1e-12) * 100.0

    h = 0.36
    ax2.barh(y_pos + h / 2, shap_norm, height=h, color=C_BLUE, label="Mean |TreeSHAP| (% share)")
    ax2.barh(y_pos - h / 2, perm_norm, height=h, color=C_RED, alpha=0.88, label="Permutation PR-AUC drop (% share)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([SHORT_NAMES[FEAT_COLS[i]] for i in order], fontsize=9)
    ax2.set_xlabel("Relative Importance Share (%)", fontsize=9.5)
    ax2.set_title("(b) TreeSHAP vs. Permutation Importance", fontsize=10.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    clean_ax(ax2)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig9_shap_summary.png", dpi=300)
    plt.close(fig)

    # --- Figure 10: Local Waterfall Diagnostics (True Positive vs False Negative TWF) ---
    def plot_waterfall(ax, idx_sample, title_str, legend_loc="lower right"):
        sv = shap_te[idx_sample]
        top_k = 7
        ord_abs = np.argsort(np.abs(sv))[::-1]
        sel = ord_abs[:top_k][::-1]
        other_sum = float(sv[ord_abs[top_k:]].sum())

        labels = [f"Other ({len(FEAT_COLS) - top_k} features)"] + [
            f"{SHORT_NAMES[FEAT_COLS[j]]} = {X_te_df.iloc[idx_sample, j]:.1f}" for j in sel
        ]
        contribs = np.array([other_sum] + [sv[j] for j in sel])

        cum = base_val + np.cumsum(contribs)
        starts = np.concatenate([[base_val], cum[:-1]])
        colors = [C_RED if c >= 0 else C_BLUE for c in contribs]

        for k_i, (st, c, col) in enumerate(zip(starts, contribs, colors)):
            ax.barh(k_i, c, left=st, height=0.58, color=col, edgecolor="none")
            txt_x = max(st, st + c) + 0.015 if c >= 0 else min(st, st + c) - 0.015
            ha = "left" if c >= 0 else "right"
            ax.text(txt_x, k_i, f"{c:+.3f}", va="center", ha=ha, fontsize=8, color=C_DARK, fontweight="bold")

        ax.axvline(base_val, color="#666666", ls=":", lw=1.1, label=f"Baseline E[f(x)] = {base_val:.3f}")
        final_raw = p_raw_te[idx_sample]
        final_cal = p_cal_te[idx_sample]
        ax.axvline(final_raw, color=C_DARK, ls="--", lw=1.2, label=f"Raw f(x) = {final_raw:.3f} (Cal p = {final_cal:.3f})")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Predicted Failure Probability Contribution", fontsize=9)
        ax.set_title(title_str, fontsize=10, fontweight="bold")
        x_min = min(0.0, float(np.min(starts + np.minimum(contribs, 0))) - 0.12)
        x_max = max(0.35, float(np.max(starts + np.maximum(contribs, 0))) + 0.16)
        ax.set_xlim(x_min, x_max)
        ax.legend(frameon=False, fontsize=8, loc=legend_loc)
        clean_ax(ax)

    active_tp_flags = "+".join([k for k, v in flags_te.iloc[tp_idx].items() if v == 1]) or "Failure"
    fig, (ax_tp, ax_fn) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    plot_waterfall(ax_tp, tp_idx, f"(a) Detected Failure (TP, Test #{tp_idx}, {active_tp_flags})")
    plot_waterfall(ax_fn, fn_idx, f"(b) Missed Random Wear Failure (FN, Test #{fn_idx}, TWF)", legend_loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_shap_waterfall_tp_fn.png", dpi=300)
    plt.close(fig)

    # --- Figure 11: Multicollinearity-Aware Grouped TreeSHAP Attribution ---
    g_ord = group_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    y_g = np.arange(len(g_ord))
    bars = ax.barh(y_g, g_ord["grouped_share_pct"], height=0.55, color=C_BLUE)
    for bar, val, raw_s in zip(bars, g_ord["grouped_share_pct"], g_ord["grouped_mean_abs_shap"]):
        ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%  (mean |Σφ| = {raw_s:.4f})",
                va="center", ha="left", fontsize=8.5, color=C_DARK, fontweight="bold")
    ax.set_yticks(y_g)
    ax.set_yticklabels(g_ord["group_plot"], fontsize=9)
    ax.set_xlabel("Grouped TreeSHAP Attribution Share (%)", fontsize=9.5)
    ax.set_title("Collinearity-Aware Grouped Physical Attribution (Test Set)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, max(g_ord["grouped_share_pct"]) * 1.48)
    clean_ax(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig11_collinearity_grouped_shap.png", dpi=300)
    plt.close(fig)

    print("=== MEMBER 1 TREESHAP & AUDIT PIPELINE COMPLETED ===")
    print(f"Additivity max error: {max_additivity_err:.3e} | Runtime: {elapsed:.2f}s")
    print("\n--- Global Importance Table ---")
    print(imp_df[["label", "mean_abs_shap", "shap_share_pct", "perm_importance_prauc", "gini_importance"]].to_string(index=False))
    print("\n--- Collinearity-Grouped Physical Attribution ---")
    print(group_df[["group", "grouped_mean_abs_shap", "grouped_share_pct"]].to_string(index=False))
    print("\n--- TP Case Details ---")
    print(json.dumps(m1_summary["tp_case"], indent=2))
    print("\n--- FN (TWF) Case Details ---")
    print(json.dumps(m1_summary["fn_twf_case"], indent=2))
    print("\n--- Sample Production Audit Log Entry (TP) ---")
    print(json.dumps(sample_audits[0], indent=2))


if __name__ == "__main__":
    main()
