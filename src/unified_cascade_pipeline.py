"""
unified_cascade_pipeline.py
End-to-End Two-Stage Predictive Maintenance Pipeline (Stage 1 Binary Calibrated Detection
+ Stage 2 Multi-Label Root-Cause Fault Diagnosis + Preventive Tool-Wear Guardrail + Audit Logger).
"""

import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def engineer_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df["Thermal_Diff_K"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    omega = 2.0 * np.pi * df["Rotational speed [rpm]"] / 60.0
    df["Mechanical_Power_W"] = df["Torque [Nm]"] * omega
    df["Overstrain_Index"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    df["Type_L"] = (df["Type"] == "L").astype(float)
    df["Type_M"] = (df["Type"] == "M").astype(float)
    feat_cols = [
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
    return df[feat_cols]


def run_batch_inference(df_raw: pd.DataFrame, artifacts_dir: str = "artifacts") -> pd.DataFrame:
    s1 = joblib.load(Path(artifacts_dir) / "stage1_rf_calibrated.joblib")
    s2 = joblib.load(Path(artifacts_dir) / "stage2_fault_diagnosis.joblib")

    X = engineer_features(df_raw)
    raw_prob = s1["model"].predict_proba(X)[:, 1]
    cal_prob = s1["calibrator"].predict_proba(raw_prob.reshape(-1, 1))[:, 1]
    ml_alarm = cal_prob >= s1["threshold"]
    preventive_wear_advisory = df_raw["Tool wear [min]"].values >= 200.0

    s2_probs = s2["model"].predict_proba(X)
    modes = s2["modes"]
    ths = np.array([s2["thresholds"][m] for m in modes])

    records = []
    ts = datetime.now(timezone.utc).isoformat()
    for i in range(len(df_raw)):
        active_modes = [modes[j] for j in range(len(modes)) if s2_probs[i, j] >= ths[j]]
        if not active_modes and ml_alarm[i]:
            active_modes = [modes[int(np.argmax(s2_probs[i, :len(modes)]))]]

        if ml_alarm[i]:
            status = "CRITICAL_ML_ALARM"
            action = f"Immediate inspection required — Suspected fault mode(s): {', '.join(active_modes)}"
        elif preventive_wear_advisory[i]:
            status = "PREVENTIVE_WEAR_ADVISORY"
            action = "Schedule cutting-tool inspection/replacement (Tool wear >= 200 min threshold)"
        else:
            status = "NORMAL"
            action = "Continue routine telemetry monitoring"

        records.append({
            "timestamp_utc": ts,
            "row_index": i,
            "calibrated_failure_prob": round(float(cal_prob[i]), 5),
            "threshold_t_star": s1["threshold"],
            "ml_alarm": bool(ml_alarm[i]),
            "preventive_wear_advisory": bool(preventive_wear_advisory[i]),
            "operational_status": status,
            "diagnosed_fault_modes": "|".join(active_modes) if active_modes else "NONE",
            "recommended_action": action,
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    X_test = pd.read_csv("data/processed/X_test.csv")
    audit_df = run_batch_inference(X_test)
    audit_df.to_csv("artifacts/unified_test_audit_predictions.csv", index=False)
    print(audit_df["operational_status"].value_counts())
