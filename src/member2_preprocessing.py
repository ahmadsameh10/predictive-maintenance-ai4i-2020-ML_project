import os
import zipfile
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score


def load_dataset(path=None):
    candidates = [path, 'ai4i2020.csv', 'data/raw/ai4i2020.csv', 'ai4i+2020+predictive+maintenance+dataset.zip']
    for p in candidates:
        if p and os.path.exists(p):
            if p.endswith('.zip'):
                with zipfile.ZipFile(p, 'r') as z:
                    csv_name = [f for f in z.namelist() if f.endswith('.csv')][0]
                    with z.open(csv_name) as f:
                        return pd.read_csv(f)
            return pd.read_csv(p)
    raise FileNotFoundError("Dataset file not found. Place ai4i2020.csv in the working directory.")



def audit_data_quality(df, num_cols):
    missing = df.isnull().sum()
    duplicates = {
        'full_rows': int(df.duplicated().sum()),
        'UDI': int(df['UDI'].duplicated().sum()),
        'Product ID': int(df['Product ID'].duplicated().sum())
    }
    outlier_rows = []
    for col in num_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_mask = (df[col] < lower) | (df[col] > upper)
        z_mask = np.abs((df[col] - df[col].mean()) / df[col].std()) > 3
        outlier_rows.append({
            'Feature': col,
            'Lower_IQR': round(lower, 2),
            'Upper_IQR': round(upper, 2),
            'IQR_Count': int(iqr_mask.sum()),
            'IQR_Pct': round(iqr_mask.mean() * 100, 2),
            'IQR_Failure_Rate_Pct': round(df.loc[iqr_mask, 'Machine failure'].mean() * 100, 2) if iqr_mask.sum() > 0 else 0.0,
            'Z3_Count': int(z_mask.sum()),
            'Z3_Failure_Rate_Pct': round(df.loc[z_mask, 'Machine failure'].mean() * 100, 2) if z_mask.sum() > 0 else 0.0
        })
    return missing, duplicates, pd.DataFrame(outlier_rows)


def prevent_leakage_and_split(df, test_size=0.20, random_state=42):
    id_cols = ['UDI', 'Product ID']
    failure_flags = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    target_col = 'Machine failure'

    df_clean = df.drop(columns=id_cols).copy()
    y = df_clean[target_col].copy()
    y_flags = df_clean[failure_flags].copy()
    X = df_clean.drop(columns=[target_col] + failure_flags).copy()

    assert set(id_cols).isdisjoint(X.columns)
    assert set(failure_flags).isdisjoint(X.columns)
    assert target_col not in X.columns

    X_train, X_test, y_train, y_test, flags_train, flags_test = train_test_split(
        X,
        y,
        y_flags,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    assert len(set(X_train.index).intersection(set(X_test.index))) == 0

    return X_train, X_test, y_train, y_test, flags_train, flags_test


def verify_leakage_impact(df, X_train, X_test, y_train, y_test, num_cols, cat_cols, failure_flags, random_state=42):
    X_leaked = df[cat_cols + num_cols + failure_flags].copy()
    y_all = df['Machine failure'].copy()
    Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(
        X_leaked, y_all, test_size=0.20, stratify=y_all, random_state=random_state
    )

    results = []
    configs = [
        ('LogisticRegression', 'Leaked (With 5 Flags)', Xl_tr, Xl_te, yl_tr, yl_te, num_cols + failure_flags),
        ('LogisticRegression', 'Clean (Leakage-Free)', X_train, X_test, y_train, y_test, num_cols),
        ('RandomForest', 'Leaked (With 5 Flags)', Xl_tr, Xl_te, yl_tr, yl_te, num_cols + failure_flags),
        ('RandomForest', 'Clean (Leakage-Free)', X_train, X_test, y_train, y_test, num_cols)
    ]

    for model_name, setup, xtr, xte, ytr, yte, n_cols in configs:
        if model_name == 'LogisticRegression':
            pre = ColumnTransformer([
                ('num', StandardScaler(), n_cols),
                ('cat', OneHotEncoder(drop='first'), cat_cols)
            ])
            clf = LogisticRegression(max_iter=1000, random_state=random_state)
        else:
            pre = ColumnTransformer([
                ('num', 'passthrough', n_cols),
                ('cat', OneHotEncoder(drop='first'), cat_cols)
            ])
            clf = RandomForestClassifier(n_estimators=100, random_state=random_state)

        pipe = Pipeline([('pre', pre), ('clf', clf)])
        pipe.fit(xtr, ytr)
        y_pred = pipe.predict(xte)
        y_prob = pipe.predict_proba(xte)[:, 1]
        results.append({
            'Model': model_name,
            'Setup': setup,
            'Precision': round(precision_score(yte, y_pred), 4),
            'Recall': round(recall_score(yte, y_pred), 4),
            'F1_Score': round(f1_score(yte, y_pred), 4),
            'PR_AUC': round(average_precision_score(yte, y_prob), 4),
            'ROC_AUC': round(roc_auc_score(yte, y_prob), 4)
        })
    return pd.DataFrame(results)


def export_splits(output_dir, X_train, X_test, y_train, y_test, flags_train, flags_test):
    os.makedirs(output_dir, exist_ok=True)
    X_train.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    y_train.to_frame(name='Machine failure').to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    y_test.to_frame(name='Machine failure').to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
    flags_train.to_csv(os.path.join(output_dir, 'failure_flags_train.csv'), index=False)
    flags_test.to_csv(os.path.join(output_dir, 'failure_flags_test.csv'), index=False)

    train_clean = pd.concat([X_train, y_train.rename('Machine failure')], axis=1)
    test_clean = pd.concat([X_test, y_test.rename('Machine failure')], axis=1)
    train_clean.to_csv(os.path.join(output_dir, 'train_clean.csv'), index=False)
    test_clean.to_csv(os.path.join(output_dir, 'test_clean.csv'), index=False)


if __name__ == '__main__':
    data_path = 'ai4i+2020+predictive+maintenance+dataset.zip'
    num_cols = [
        'Air temperature [K]',
        'Process temperature [K]',
        'Rotational speed [rpm]',
        'Torque [Nm]',
        'Tool wear [min]'
    ]
    cat_cols = ['Type']
    failure_flags = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']

    df = load_dataset(data_path)
    missing, duplicates, outlier_df = audit_data_quality(df, num_cols)
    X_train, X_test, y_train, y_test, flags_train, flags_test = prevent_leakage_and_split(df)
    leakage_df = verify_leakage_impact(df, X_train, X_test, y_train, y_test, num_cols, cat_cols, failure_flags)
    export_splits('data/processed', X_train, X_test, y_train, y_test, flags_train, flags_test)

    print('Dataset Shape:', df.shape)
    print('Total Missing Values:', int(missing.sum()))
    print('Duplicates:', duplicates)
    print('\nOutlier Audit:')
    print(outlier_df.to_string(index=False))
    print('\nSplit Shapes:')
    print(f'X_train: {X_train.shape}, Failure Rate: {y_train.mean()*100:.4f}% ({int(y_train.sum())}/{len(y_train)})')
    print(f'X_test:  {X_test.shape}, Failure Rate: {y_test.mean()*100:.4f}% ({int(y_test.sum())}/{len(y_test)})')
    print('\nEmpirical Data Leakage Verification:')
    print(leakage_df.to_string(index=False))
