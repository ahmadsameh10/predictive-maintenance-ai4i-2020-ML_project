"""
physics_features.py
Task 4: Physics-Informed Feature Engineering & VIF Diagnostics Module
Dataset: AI4I 2020 Predictive Maintenance Dataset
"""

import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from statsmodels.stats.outliers_influence import variance_inflation_factor


class PhysicsFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that derives domain-specific physical
    features strictly row-by-row (zero data leakage across train/test splits).
    """

    def __init__(self, drop_redundant_temp: bool = False):
        self.drop_redundant_temp = drop_redundant_temp

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Thermal Differential (Delta T) [K] - Governs HDF
        df["Thermal_Diff_K"] = df["Process temperature [K]"] - df["Air temperature [K]"]

        # 2. Mechanical Power [W] - Governs PWF
        omega = 2.0 * np.pi * df["Rotational speed [rpm]"] / 60.0
        df["Mechanical_Power_W"] = df["Torque [Nm]"] * omega

        # 3. Overstrain Index [Nm * min] - Governs OSF
        df["Overstrain_Index"] = df["Tool wear [min]"] * df["Torque [Nm]"]

        if self.drop_redundant_temp and "Process temperature [K]" in df.columns:
            df = df.drop(columns=["Process temperature [K]"])

        return df


def compute_vif_table(X_numeric: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Variance Inflation Factor (VIF) on numeric features.
    Should be called strictly on X_train to prevent data leakage.
    """
    X_const = X_numeric.copy().astype(float)
    X_const["const"] = 1.0
    records = []
    for idx, col in enumerate(X_numeric.columns):
        vif_val = variance_inflation_factor(X_const.values, idx)
        records.append({
            "Feature": col,
            "VIF": round(float(vif_val), 3) if np.isfinite(vif_val) else np.inf
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    os.makedirs("processed_data", exist_ok=True)
    X_train = pd.read_csv("processed_data/X_train.csv") if os.path.exists("processed_data/X_train.csv") else pd.read_csv("X_train.csv")
    X_test = pd.read_csv("processed_data/X_test.csv") if os.path.exists("processed_data/X_test.csv") else pd.read_csv("X_test.csv")

    fe_full = PhysicsFeatureEngineer(drop_redundant_temp=False)
    fe_full.transform(X_train).to_csv("processed_data/X_train_fe.csv", index=False)
    fe_full.transform(X_test).to_csv("processed_data/X_test_fe.csv", index=False)

    fe_vif = PhysicsFeatureEngineer(drop_redundant_temp=True)
    fe_vif.transform(X_train).to_csv("processed_data/X_train_vif.csv", index=False)
    fe_vif.transform(X_test).to_csv("processed_data/X_test_vif.csv", index=False)
    print("Exported X_train_fe.csv, X_test_fe.csv, X_train_vif.csv, X_test_vif.csv successfully.")