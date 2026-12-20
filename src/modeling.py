import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC
from physics_features import PhysicsFeatureEngineer

SEED = 42


def load():
    X_tr = pd.read_csv("processed_data/X_train.csv") if os.path.exists("processed_data/X_train.csv") else pd.read_csv("X_train.csv")
    X_te = pd.read_csv("processed_data/X_test.csv") if os.path.exists("processed_data/X_test.csv") else pd.read_csv("X_test.csv")
    y_tr = (pd.read_csv("processed_data/y_train.csv") if os.path.exists("processed_data/y_train.csv") else pd.read_csv("y_train.csv")).squeeze().values
    y_te = (pd.read_csv("processed_data/y_test.csv") if os.path.exists("processed_data/y_test.csv") else pd.read_csv("y_test.csv")).squeeze().values
    fe = PhysicsFeatureEngineer(drop_redundant_temp=False)
    return fe.transform(X_tr), fe.transform(X_te), y_tr, y_te


def main(configs):
    os.makedirs("results", exist_ok=True)
    Xtr, Xte, ytr, yte = load()
    num_cols = [c for c in Xtr.columns if c != "Type"]
    cat_cols = ["Type"]
    spw = float((ytr == 0).sum() / (ytr == 1).sum())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for m, s in configs:
        t0 = time.time()
        scale = StandardScaler() if m == "lr" else "passthrough"
        pre = ColumnTransformer([
            ("num", scale, num_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols)
        ])
        steps = [("pre", pre)]
        if s == "smote":
            steps.append(("smote", SMOTENC(categorical_features=[len(num_cols), len(num_cols) + 1], random_state=SEED)))

        if m == "lr":
            clf = LogisticRegression(max_iter=1000, class_weight="balanced" if s == "cw" else None, random_state=SEED)
            dist = {"clf__C": np.logspace(-2, 2, 20)}
            n_iter = 8
        elif m == "rf":
            clf = RandomForestClassifier(class_weight="balanced" if s == "cw" else None, random_state=SEED, n_jobs=-1)
            dist = {"clf__n_estimators": [150, 200, 250, 300], "clf__max_depth": [6, 8, 10, 12, None],
                    "clf__min_samples_leaf": [1, 2, 4], "clf__max_features": ["sqrt", 0.5, 0.7]}
            n_iter = 10
        elif m == "xgb":
            clf = XGBClassifier(scale_pos_weight=spw if s == "cw" else 1.0, eval_metric="logloss", random_state=SEED, n_jobs=-1)
            dist = {"clf__n_estimators": [200, 300, 355], "clf__max_depth": [4, 6, 7],
                    "clf__learning_rate": [0.03, 0.05, 0.1], "clf__subsample": [0.8, 0.9],
                    "clf__colsample_bytree": [0.75, 0.85], "clf__min_child_weight": [1, 3, 5]}
            n_iter = 10
        elif m == "lgbm":
            clf = LGBMClassifier(class_weight="balanced" if s == "cw" else None, verbose=-1, random_state=SEED, n_jobs=-1)
            dist = {"clf__n_estimators": [200, 284, 350], "clf__num_leaves": [15, 31, 35],
                    "clf__learning_rate": [0.03, 0.05, 0.1], "clf__min_child_samples": [15, 28, 40],
                    "clf__subsample": [0.8, 0.9], "clf__colsample_bytree": [0.8, 0.9]}
            n_iter = 10
        elif m == "cat":
            clf = CatBoostClassifier(auto_class_weights="Balanced" if s == "cw" else None, verbose=0, random_seed=SEED)
            dist = {"clf__iterations": [250, 350, 450], "clf__depth": [4, 6, 8],
                    "clf__learning_rate": [0.03, 0.06, 0.094], "clf__l2_leaf_reg": [3, 5, 9]}
            n_iter = 10

        pipe = ImbPipeline(steps + [("clf", clf)])
        search = RandomizedSearchCV(pipe, dist, n_iter=n_iter, scoring="average_precision", cv=cv, random_state=SEED, n_jobs=-1)
        search.fit(Xtr, ytr)
        proba = search.predict_proba(Xte)[:, 1]
        best_idx = search.best_index_
        res = {
            "cv_pr_auc_mean": float(search.cv_results_["mean_test_score"][best_idx]),
            "cv_pr_auc_std": float(search.cv_results_["std_test_score"][best_idx]),
            "best_params": {k.replace("clf__", ""): (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
                            for k, v in search.best_params_.items()},
            "seconds": round(time.time() - t0, 1)
        }
        with open(f"results/{m}_{s}.json", "w") as f:
            json.dump(res, f, indent=2)
        np.save(f"results/{m}_{s}_proba.npy", proba)
        print(f"Finished {m}_{s}: CV PR-AUC={res['cv_pr_auc_mean']:.4f} ({res['seconds']}s)")


if __name__ == "__main__":
    all_configs = [(m, s) for m in ["lr", "rf", "xgb", "lgbm", "cat"] for s in ["none", "cw", "smote"]]
    main(all_configs)