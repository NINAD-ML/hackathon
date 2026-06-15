import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    recall_score,
    precision_score,
    f1_score,
)

from catboost import CatBoostClassifier


DATA_PATH = "/Users/ninad/hackathon/DataSet.csv"
TARGET = "F3924"

DROP_COLS = ["Unnamed: 0", "F2230", "F3912"]  # proven leakage
RANDOM_STATE = 42
N_SPLITS = 5


def load_data(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)

print("Loading data...")
df = load_data(DATA_PATH).copy()

# Drop proven leakage columns if present
df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

# Drop high missing columns (> 80%)
print("Dropping high missing cols (>80%)...")
high_missing_cols = [c for c in df.columns if df[c].isnull().mean() > 0.80]
df = df.drop(columns=high_missing_cols, errors="ignore")

# Drop constant columns
print("Dropping constant cols...")
constant_cols = [
    c for c in df.columns
    if c != TARGET and df[c].nunique(dropna=False) <= 1
]
df = df.drop(columns=constant_cols)

# Safe date-like parsing:
# If a string column looks mostly like dates, split into year/month/day/dow.
print("Parsing dates...")
for c in list(df.columns):
    if c == TARGET:
        continue
    if df[c].dtype == "object":
        parsed = pd.to_datetime(df[c], errors="coerce")
        valid_ratio = parsed.notna().mean()

        if valid_ratio >= 0.70 and parsed.nunique(dropna=True) > 20:
            df[c + "_year"] = parsed.dt.year
            df[c + "_month"] = parsed.dt.month
            df[c + "_day"] = parsed.dt.day
            df[c + "_dow"] = parsed.dt.dayofweek
            df = df.drop(columns=[c])

# Fill string columns with a missing token
obj_cols = [c for c in df.columns if c != TARGET and df[c].dtype == "object"]
for c in obj_cols:
    df[c] = df[c].astype(str).replace("nan", "Missing").fillna("Missing")

# Split features / target
y = df[TARGET].astype(int)
X = df.drop(columns=[TARGET])

# Identify categorical columns for CatBoost
cat_cols = [
    c for c in X.columns
    if X[c].dtype == "object" or str(X[c].dtype).startswith("string") or str(X[c].dtype) == "category"
]
cat_idx = [X.columns.get_loc(c) for c in cat_cols]

# 5-fold OOF
print("Starting 5-fold OOF CatBoost training...")
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
oof_prob = np.zeros(len(X), dtype=float)

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    X_tr, X_va = X.iloc[tr_idx].copy(), X.iloc[va_idx].copy()
    y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

    # Make sure categorical cols are strings with a missing token
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str).replace("nan", "Missing").fillna("Missing")
        X_va[c] = X_va[c].astype(str).replace("nan", "Missing").fillna("Missing")

    model = CatBoostClassifier(
        iterations=1200,
        depth=8,
        learning_rate=0.03,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        verbose=200,
        early_stopping_rounds=100,
        allow_writing_files=False,
    )

    model.fit(
        X_tr, y_tr,
        cat_features=cat_idx,
        eval_set=(X_va, y_va),
        use_best_model=True
    )

    oof_prob[va_idx] = model.predict_proba(X_va)[:, 1]
    fold_auc = roc_auc_score(y_va, oof_prob[va_idx])
    fold_prauc = average_precision_score(y_va, oof_prob[va_idx])
    print(f"Fold {fold}: ROC-AUC={fold_auc:.4f} PR-AUC={fold_prauc:.4f}")

# Overall OOF metrics
roc_auc = roc_auc_score(y, oof_prob)
prauc = average_precision_score(y, oof_prob)

pred_05 = (oof_prob >= 0.5).astype(int)
rec = recall_score(y, pred_05, zero_division=0)
prec = precision_score(y, pred_05, zero_division=0)
f1 = f1_score(y, pred_05, zero_division=0)

print("\nOOF Metrics")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {prauc:.4f}")
print(f"Recall@0.5: {rec:.4f}")
print(f"Precision@0.5: {prec:.4f}")
print(f"F1@0.5: {f1:.4f}")

# Top-K capture table
out = pd.DataFrame({
    "y_true": y.values,
    "oof_prob": oof_prob
})
out = out.sort_values("oof_prob", ascending=False).reset_index(drop=True)

total_mules = int(y.sum())

print("\nTop-K Capture")
print("K\tMulesFound\tRecall\tPrecision")
for k in [50, 100, 150, 200]:
    topk = out.head(k)
    mules_found = int(topk["y_true"].sum())
    recall_k = mules_found / total_mules if total_mules else 0.0
    precision_k = mules_found / k
    print(f"{k}\t{mules_found}\t\t{recall_k:.4f}\t{precision_k:.4f}")

out.to_csv("catboost_oof_scores.csv", index=False)
print("\nSaved: catboost_oof_scores.csv")
